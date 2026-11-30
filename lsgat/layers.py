"""Relation GRU, static block R-GCN, HRGAT and long-term R-GCN aggregation."""
import dgl.function as fn
from dgl.nn.functional import edge_softmax
from dgl.nn.pytorch import RelGraphConv
import torch
from torch import nn
from torch.nn import functional as F


def edge_mask(graph, event_weights):
    if event_weights is None:
        return None
    if hasattr(graph, "event_groups"):
        offset, groups = graph.event_groups

        unique = event_weights.new_zeros(graph.num_edges() // 2)
        unique = unique.scatter_reduce(0, groups, event_weights[offset:offset + len(groups)],
                                       reduce="amax", include_self=False)
        return unique.repeat(2).unsqueeze(1)
    return event_weights[graph.edata["event_id"]].unsqueeze(1)


class RelationEvolution(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.cell = nn.GRUCell(2 * dim, dim)

    def forward(self, graph, entities, initial, previous, event_weights=None):
        keys, groups = graph.relation_pool
        n = len(entities)
        relation_ids, entity_ids = keys // n, keys % n
        weights = entities.new_ones(len(keys))
        if event_weights is not None:
            edges = edge_mask(graph, event_weights).flatten()
            weights = weights.scatter_reduce(0, groups, edges, reduce="amax", include_self=False)
        num_relations = len(initial) // 2
        # Mean-pool distinct endpoints per relation and concatenate the result with its initial embedding for the GRU.
        pooled = entities.new_zeros(num_relations, entities.shape[1])
        pooled.index_add_(0, relation_ids, entities[entity_ids] * weights[:, None])

        counts = entities.new_zeros(num_relations)
        counts.index_add_(0, relation_ids, torch.ones_like(weights))
        pooled = pooled / counts.clamp_min(1)[:, None]
        return self.cell(torch.cat((initial, pooled.repeat(2, 1)), dim=-1), previous)


class StaticGraphEncoder(nn.Module):
    # Encode entity and word nodes with one block-diagonal R-GCN layer and retain the entity states.

    def __init__(self, dim, num_words, num_relations, block_size, dropout):
        super().__init__()
        if dim % block_size:
            raise ValueError("Embedding dimension must be divisible by static block size")
        self.words = nn.Parameter(torch.empty(num_words, dim))
        nn.init.xavier_normal_(self.words)
        self.layer = RelGraphConv(
            dim, dim, num_relations, regularizer="bdd", num_bases=dim // block_size,
            activation=nn.RReLU(), bias=False, self_loop=False, dropout=dropout,
        )
        nn.init.xavier_uniform_(self.layer.linear_r.W, gain=nn.init.calculate_gain("relu"))

    def forward(self, graph, entities):
        nodes = torch.cat((entities, self.words), dim=0)
        features = self.layer(graph, nodes, graph.edata["type"], norm=graph.edata["norm"])
        return features[:len(entities)]


class HRGATLayer(nn.Module):

    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.projection = nn.Linear(3 * dim, dim, bias=False)
        self.attention = nn.Linear(dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attention.weight)

    def forward(self, graph, entities, relations, event_weights=None):
        if not graph.num_edges():
            return torch.zeros_like(entities)
        with graph.local_scope():
            graph.ndata["h"] = entities

            ws, wo, wr = self.projection.weight.chunk(3, dim=1)
            graph.ndata["src_proj"] = F.linear(entities, ws)
            graph.ndata["dst_proj"] = F.linear(entities, wo)
            projected_relations = F.linear(relations, wr)

            def attention(edges):
                # Eq. (1): a^T LeakyReLU(W[h_s || h_o || r]).
                z = (edges.src["src_proj"] + edges.dst["dst_proj"]
                     + projected_relations[edges.data["type"]])
                return {"logit": self.attention(F.leaky_relu(z, negative_slope=0.2))}

            graph.apply_edges(attention)
            # Normalize attention over incoming edges of each destination node.
            weights = edge_softmax(graph, graph.edata["logit"])
            mask = edge_mask(graph, event_weights)
            graph.edata["alpha"] = weights if mask is None else weights * mask

            def message(edges):
                # Weight each relation-aware message h_s + r by its neighbor attention.
                return {"message": edges.data["alpha"] *
                        (edges.src["h"] + relations[edges.data["type"]])}

            graph.update_all(message, fn.sum("message", "aggregate"))
            return self.dropout(graph.ndata["aggregate"])


class LongRGCN(nn.Module):
    # Aggregate global neighbors with R-GCN layers whose relation matrices use 2x2 diagonal blocks.
    def __init__(self, dim, num_relations, layers=2, dropout=0.2, block_size=2):
        super().__init__()
        if dim % block_size:
            raise ValueError("Embedding dimension must be divisible by R-GCN block size")
        self.layers = nn.ModuleList([
            RelGraphConv(dim, dim, num_relations, regularizer="bdd",
                         num_bases=dim // block_size, activation=F.relu,
                         self_loop=True, dropout=dropout)
            for _ in range(layers)
        ])

    def forward(self, graph, entities, event_weights=None):
        norm = graph.edata["norm"]
        mask = edge_mask(graph, event_weights)
        if mask is not None:
            norm = norm * mask
        for layer in self.layers:
            entities = layer(graph, entities, graph.edata["type"], norm=norm)
        return entities
