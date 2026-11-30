"""Temporal snapshots, inverse edges, static entity-word graphs and deduplicated history windows."""
from dataclasses import dataclass
from pathlib import Path
from collections import OrderedDict

import dgl
import numpy as np
import torch


@dataclass(frozen=True)
class Snapshot:
    time: int
    triples: np.ndarray


def read_split(path, num_entities, num_relations):

    rows = np.loadtxt(path, dtype=np.int64, ndmin=2, usecols=(0, 1, 2, 3))
    if not len(rows):
        raise ValueError(f"Empty split: {path}")
    if (
        (rows[:, :3] < 0).any()
        or rows[:, [0, 2]].max() >= num_entities
        or rows[:, 1].max() >= num_relations
    ):
        raise ValueError(f"Entity/relation IDs outside stat.txt vocabulary: {path}")
    rows = rows[np.argsort(rows[:, 3], kind="stable")]
    times, starts = np.unique(rows[:, 3], return_index=True)
    return [
        Snapshot(int(t), block[:, :3].copy())
        for t, block in zip(times, np.split(rows, starts[1:]))
    ]


def load_dataset(root, name):
    path = Path(root) / name
    stats = [int(x) for x in (path / "stat.txt").read_text().split()]
    ne, nr = stats[:2]
    splits = {
        s: read_split(path / f"{s}.txt", ne, nr) for s in ("train", "valid", "test")
    }
    if not (
        splits["train"][-1].time < splits["valid"][0].time
        and splits["valid"][-1].time < splits["test"][0].time
    ):
        raise ValueError(
            "Split timestamps overlap: chronological extrapolation requires train < valid < test"
        )
    return ne, nr, splits


def augment_inverse(triples, num_relations):
    inverse = triples[:, [2, 1, 0]].clone()
    inverse[:, 1] += num_relations
    return torch.cat((triples, inverse))


@dataclass
class HistoryInputs:
    long_graph: object
    short_graphs: list
    events: np.ndarray

    def __iter__(self):
        yield self.long_graph
        yield self.short_graphs


def build_graph(triples, num_entities, num_relations):
    triples = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
    s, r, o = triples.T
    graph = dgl.graph((np.concatenate((s, o)), np.concatenate((o, s))),
                      num_nodes=num_entities)
    types = np.concatenate((r, r + num_relations))
    graph.edata["type"] = torch.from_numpy(types)

    destinations = np.concatenate((o, s))
    _, groups, counts = np.unique(
        destinations * (2 * num_relations) + types,
        return_inverse=True, return_counts=True,
    )
    graph.edata["norm"] = torch.from_numpy(
        (1.0 / counts[groups]).astype(np.float32)
    ).unsqueeze(1)
    return graph


def load_static_graph(path, num_entities, device):
    triples = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if triples.shape[1] != 3 or not len(triples) or (triples < 0).any():
        raise ValueError(f"Invalid entity-word triples: {path}")
    if triples[:, 0].max() >= num_entities:
        raise ValueError(f"Static entity ID outside dataset vocabulary: {path}")
    triples = np.unique(triples, axis=0)
    num_words = int(triples[:, 2].max()) + 1
    num_relations = int(triples[:, 1].max()) + 1
    triples[:, 2] += num_entities
    graph = build_graph(triples, num_entities + num_words, num_relations)
    _, dst = graph.edges()
    graph.edata["norm"] = graph.in_degrees()[dst].float().reciprocal().unsqueeze(1)
    return graph.to(device), num_words, 2 * num_relations


def relation_pool_index(triples, num_entities):
    s, r, o = triples.T
    keys, groups = np.unique(
        np.concatenate((r * num_entities + s, r * num_entities + o)),
        return_inverse=True,
    )
    return torch.from_numpy(keys), torch.from_numpy(groups)


class HistoryGraphBuilder:

    def __init__(self, num_entities, num_relations, long_window, short_window,
                 cache_size=64, deduplicate_long=False, evolve_relations=False):
        if min(long_window, short_window) < 0 or max(long_window, short_window) < 1:
            raise ValueError("At least one positive history window is required")
        self.ne, self.nr = num_entities, num_relations
        self.long_window, self.short_window = long_window, short_window
        self.cache_size = cache_size
        self.deduplicate_long = deduplicate_long
        self.evolve_relations = evolve_relations
        self.cache = OrderedDict()

    def __call__(self, history, device, query_time=None):
        if not history:
            raise ValueError("LSGAT requires observed historical snapshots")
        if any(a.time >= b.time for a, b in zip(history, history[1:])):
            raise ValueError("History must be strictly chronological")
        if query_time is not None and history[-1].time >= query_time:
            raise ValueError("Future/current facts cannot enter the history")
        history = history[-max(self.long_window, self.short_window):]
        events = np.concatenate([
            np.column_stack((s.triples, np.full(len(s.triples), s.time)))
            for s in history
        ])
        offsets = np.cumsum([0] + [len(s.triples) for s in history])
        long_graph = None
        if self.long_window:
            offset = int(offsets[max(0, len(history) - self.long_window)])
            triples = events[offset:, :3]
            ids = torch.arange(offset, len(events))
            if self.deduplicate_long:
                # Deduplicate global triples while retaining edge-to-event mappings for explanation.
                s, r, o = triples.T
                _, representatives, groups = np.unique(
                    (s * self.nr + r) * self.ne + o, return_index=True, return_inverse=True,
                )
                triples = triples[representatives]
                ids = torch.from_numpy(representatives + offset)
            long_graph = build_graph(triples, self.ne, self.nr)
            long_graph.edata["event_id"] = ids.repeat(2)
            long_graph = long_graph.to(device)
            if self.deduplicate_long:
                long_graph.event_groups = (offset, torch.from_numpy(groups).to(device))
            if self.evolve_relations:
                long_graph.relation_pool = tuple(
                    t.to(device) for t in relation_pool_index(triples, self.ne)
                )
        short_graphs = []
        if self.short_window:
            for i in range(max(0, len(history) - self.short_window), len(history)):
                snapshot = history[i]
                key = (snapshot.time, id(snapshot), torch.device(device))
                if key not in self.cache:
                    graph = build_graph(snapshot.triples, self.ne, self.nr).to(device)
                    pool = (
                        tuple(t.to(device) for t in relation_pool_index(snapshot.triples, self.ne))
                        if self.evolve_relations else None
                    )
                    self.cache[key] = (graph, pool)
                self.cache.move_to_end(key)

                cached_graph, pool = self.cache[key]
                graph = cached_graph.local_var()
                graph.edata["event_id"] = torch.arange(
                    int(offsets[i]), int(offsets[i + 1]), device=device,
                ).repeat(2)
                if pool is not None:
                    graph.relation_pool = pool
                short_graphs.append(graph)
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return HistoryInputs(long_graph, short_graphs, events)


def read_names(path):
    names = {}
    if path.exists():
        for line in path.read_text().splitlines():
            fields = line.rsplit(None, 1)
            if len(fields) == 2:
                try:
                    names[int(fields[1])] = fields[0]
                except ValueError:
                    continue
    return names
