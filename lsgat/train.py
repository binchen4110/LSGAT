"""Entity prediction training and validation with the long-branch history prior."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import dgl
import numpy as np
import torch

from .config import ROOT, ModelConfig, parse_args
from .data import HistoryGraphBuilder, augment_inverse, load_dataset, load_static_graph
from .metrics import RankingMetrics, answers_for_timestamp, raw_and_filtered
from .model import LSGAT, LastOccurrence, long_branch_settings


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def source_hashes():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "lsgat").glob("*.py"))
    }


def recorded_args(args):
    result = vars(args).copy()
    for key in ("config", "data_root", "output", "resume", "checkpoint"):
        if result[key] is not None:
            result[key] = os.path.relpath(Path(result[key]).resolve())
    return result


def audit_dataset(root, name, splits, ne, nr):
    result = {"dataset": name, "num_entities": ne, "num_relations": nr, "splits": {}}
    for name_split, snapshots in splits.items():
        path = Path(root) / name / f"{name_split}.txt"
        result["splits"][name_split] = {
            "path": os.path.relpath(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "facts": sum(len(s.triples) for s in snapshots),
            "snapshots": len(snapshots),
            "first_time": snapshots[0].time,
            "last_time": snapshots[-1].time,
        }
    return result


def prepare_static(root, name, num_entities, device, audit, checkpoint=None):
    path = Path(root) / name / "e-w-graph.txt"
    graph, num_words, num_relations = load_static_graph(path, num_entities, device)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if checkpoint is not None and digest != checkpoint["dataset_audit"]["static_graph"]["sha256"]:
        raise ValueError("Static graph differs from checkpoint")
    audit["static_graph"] = {
        "path": os.path.relpath(path.resolve()), "sha256": digest,
        "words": num_words, "directed_relation_types": num_relations,
        "directed_edges": graph.num_edges(),
    }
    return graph, num_words, num_relations


@torch.no_grad()
def evaluate(
    model, builder, observed, targets, device, batch_size, max_snapshots=None,
    *, prior_strength=0.0, prior_half_life=None,
):
    model.eval()
    raw, filtered = RankingMetrics(), RankingMetrics()
    history = list(observed)
    prior_index = LastOccurrence(model.num_relations, history) if prior_strength else None
    selected = targets[:max_snapshots] if max_snapshots else targets
    for snapshot in selected:
        # Predict each snapshot before revealing its facts to subsequent history.
        state = model.encode(*builder(history, device, query_time=snapshot.time))
        triples = augment_inverse(
            torch.as_tensor(snapshot.triples, device=device), model.num_relations
        )

        answers = answers_for_timestamp(triples.cpu())
        for batch in triples.split(batch_size):
            long_prior = None
            if prior_index is not None:
                rows, cols, ages = prior_index.recent_targets(
                    batch.cpu(), builder.long_window, device,
                )
                long_prior = dict(rows=rows, columns=cols, ages=ages,
                                  strength=prior_strength, half_life=prior_half_life)
            scores = model.scores(state, batch, long_prior=long_prior)
            rr, fr = raw_and_filtered(scores, batch, answers)
            raw.add(rr)
            filtered.add(fr)
        history.append(snapshot)
        if prior_index is not None:
            prior_index.reveal(snapshot)
    return {
        "raw": raw.compute(),
        "time_filtered": filtered.compute(),
        "snapshots": len(selected),
        "protocol": "rolling_one_step_ground_truth_history",
    }


def train_epoch(
    model,
    optimizer,
    builder,
    snapshots,
    device,
    batch_size,
    grad_clip,
    max_snapshots=None,
    shuffle=True,
    log_every=100,
):
    model.train()
    indices = list(range(1, len(snapshots)))
    if max_snapshots:

        indices = indices[:max_snapshots]
    if shuffle:
        random.shuffle(indices)
    total_loss = 0.0
    nqueries = 0
    started = time.monotonic()
    for step, index in enumerate(indices, 1):
        snapshot = snapshots[index]
        optimizer.zero_grad(set_to_none=True)
        state = model.encode(*builder(snapshots[:index], device, query_time=snapshot.time))


        leaves = {k: v.detach().requires_grad_(True) for k, v in state.items()}
        # Accumulate decoder gradients across batches, then backpropagate through the shared temporal encoder once.
        triples = augment_inverse(
            torch.as_tensor(snapshot.triples, device=device), model.num_relations
        )
        permutation = torch.randperm(len(triples), device=device)
        batches = triples[permutation].split(batch_size)
        for batch in batches:
            loss = model.loss(leaves, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at timestamp {snapshot.time}")
            (loss * (len(batch) / len(triples))).backward()
            total_loss += loss.item() * len(batch)
        connected = [(state[k], v.grad) for k, v in leaves.items() if v.grad is not None]
        torch.autograd.backward([x for x, _ in connected], [g for _, g in connected])
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        nqueries += len(triples)
        if log_every and step % log_every == 0:
            print(json.dumps({"progress": "train", "snapshots_done": step,
                              "snapshots_total": len(indices), "mean_loss": total_loss / nqueries,
                              "seconds": time.monotonic() - started}), flush=True)
    if not nqueries:
        raise ValueError("Training requires at least two snapshots")
    return dict(
        loss=total_loss / nqueries,
        queries=nqueries,
        snapshots=len(indices),
        last_grad_norm=float(norm),
    )


def save_checkpoint(path, model, optimizer, epoch, best_mrr, args, audit, stale=0):
    state = {
        "architecture": "lsgat-v1",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": asdict(model.config),
        "num_entities": len(model.dynamic_emb),
        "num_relations": model.num_relations,
        "epoch": epoch,
        "best_valid_raw_mrr": best_mrr,
        "args": recorded_args(args),
        "dataset_audit": audit,
        "source_sha256": source_hashes(),
        "stale_evaluations": stale,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
    }
    temporary = Path(str(path) + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("architecture") != "lsgat-v1":
        raise ValueError("Unsupported LSGAT checkpoint")
    config = dict(checkpoint["model_config"])
    if config.pop("variant", "full") != "full":
        raise ValueError("Expected a complete LSGAT model checkpoint")
    checkpoint["model_config"] = config
    return checkpoint


def main(argv=None):
    args = parse_args(argv)
    args.history_prior_strength, args.history_prior_half_life = long_branch_settings(args.dataset)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    if device.type == "cuda":

        torch.cuda.set_device(device)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    if args.data_name is None:
        args.data_name = args.dataset
    ne, nr, splits = load_dataset(args.data_root, args.data_name)
    audit = audit_dataset(args.data_root, args.data_name, splits, ne, nr)
    c = ModelConfig(
        args.dim,
        args.long_layers,
        args.short_layers,
        args.dropout,
        args.channels,
        args.kernel_size,
        not args.no_normalize,
        args.alpha,
        args.block_size,
        args.evolve_relations,
        args.deduplicate_long,
        args.static_init,
    )
    checkpoint_path = args.checkpoint or args.output / "best.pt"
    restored = None
    if args.test or args.resume:
        restored = load_checkpoint(
            checkpoint_path if args.test else args.resume, device
        )
        if (ne, nr) != (
            restored["num_entities"],
            restored["num_relations"],
        ) or args.dataset != restored["args"]["dataset"]:
            raise ValueError("Checkpoint belongs to a different dataset")
        for split in splits:
            if (
                audit["splits"][split]["sha256"]
                != restored["dataset_audit"]["splits"][split]["sha256"]
            ):
                raise ValueError(f"{split} data differs from checkpoint")
        if args.test:
            c = ModelConfig(**restored["model_config"])
            args.long_window = restored["args"]["long_window"]
            args.short_window = restored["args"]["short_window"]
            args.history_prior_strength, args.history_prior_half_life = long_branch_settings(
                args.dataset,
            )
        else:
            if c != ModelConfig(**restored["model_config"]):
                raise ValueError("Resume model configuration differs from checkpoint")
            for name in (
                "data_name",
                "seed",
                "long_window",
                "short_window",
                "alpha",
                "lr",
                "batch_size",
                "grad_clip",
                "ordered_training",
                "max_train_snapshots",
                "max_eval_snapshots",
                "history_prior_strength",
                "history_prior_half_life",
            ):
                if getattr(args, name) != restored["args"].get(name):
                    raise ValueError(f"Resume configuration differs: {name}")
    builder = HistoryGraphBuilder(
        ne, nr, args.long_window, args.short_window, args.graph_cache_size,
        deduplicate_long=c.deduplicate_long, evolve_relations=c.evolve_relations,
    )
    static = (
        prepare_static(args.data_root, args.data_name, ne, device, audit, restored)
        if c.static_init else None
    )
    model = LSGAT(ne, nr, c, static=static).to(device)
    if restored:
        model.load_state_dict(restored["model"])
    args.output.mkdir(parents=True, exist_ok=True)

    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, str(value.resolve()))
    output = Path(args.output)
    if args.test:
        result = evaluate(
            model,
            builder,
            splits["train"] + splits["valid"],
            splits["test"],
            device,
            args.eval_batch_size,
            args.max_eval_snapshots,
            prior_strength=args.history_prior_strength,
            prior_half_life=args.history_prior_half_life,
        )
        if args.history_prior_strength:
            result["history_prior"] = {
                "placement": "long_branch_before_softmax_fusion",
                "strength": args.history_prior_strength,
                "half_life_snapshots": args.history_prior_half_life,
                "window_snapshots": args.long_window,
            }
        result.update(
            checkpoint=os.path.relpath(Path(checkpoint_path).resolve()),
            checkpoint_epoch=restored["epoch"],
            limited_evaluation=bool(args.max_eval_snapshots),
            checkpoint_limited_training=bool(restored["args"]["max_train_snapshots"]),
            checkpoint_limited_validation=bool(restored["args"]["max_eval_snapshots"]),
            dataset=args.dataset,
        )
        write_json(output / "test_metrics.json", result)
        print(json.dumps(result), flush=True)
        return result
    if not args.resume and (output / "last.pt").exists():
        raise FileExistsError(
            f"Run already exists: {output}. Choose a new output or use --resume."
        )
    metadata = {
        "args": recorded_args(args),
        "model_config": asdict(c),
        "dataset": audit,
        "versions": {
            "torch": torch.__version__,
            "dgl": dgl.__version__,
            "python": sys.version,
        },
        "source_sha256": source_hashes(),
        "selection_metric": "valid.raw.mrr",
        "training_loss": "entity_nll_without_inference_prior",
        "inference_prior": {
            "strength": args.history_prior_strength,
            "half_life_snapshots": args.history_prior_half_life,
            "placement": "long_branch_before_probability_fusion",
        },
        "limited_run": bool(args.max_train_snapshots or args.max_eval_snapshots),
        "command": sys.argv,
        "pid": os.getpid(),
    }
    write_json(output / ("resume_run.json" if args.resume else "run.json"), metadata)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start, best, stale = 1, -1.0, 0
    if args.resume:
        optimizer.load_state_dict(restored["optimizer"])
        start, best = restored["epoch"] + 1, restored["best_valid_raw_mrr"]
        stale = restored.get("stale_evaluations", 0)
        rng = restored["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all([x.cpu() for x in rng["cuda"]])
        if not (output / "best.pt").exists():
            raise ValueError(
                "Resume in the original output directory so best.pt remains available"
            )
    print(
        json.dumps(
            {
                "output": str(output),
                "dataset": audit,
                "model": asdict(c),
                "windows": [args.long_window, args.short_window],
            }
        ),
        flush=True,
    )
    for epoch in range(start, args.epochs + 1):
        then = time.monotonic()
        training = train_epoch(
            model,
            optimizer,
            builder,
            splits["train"],
            device,
            args.batch_size,
            args.grad_clip,
            args.max_train_snapshots,
            not args.ordered_training,
            args.log_every_snapshots,
        )
        record = {"epoch": epoch, "train": training}
        if epoch % args.evaluate_every == 0 or epoch == args.epochs:
            validation = evaluate(
                model,
                builder,
                splits["train"],
                splits["valid"],
                device,
                args.eval_batch_size,
                args.max_eval_snapshots,
                prior_strength=args.history_prior_strength,
                prior_half_life=args.history_prior_half_life,
            )
            record["valid"] = validation
            mrr = validation["raw"]["mrr"]
            if mrr > best:
                best, stale = mrr, 0
                save_checkpoint(
                    output / "best.pt", model, optimizer, epoch, best, args, audit
                )
            else:
                stale += 1
        record.update(seconds=time.monotonic() - then, best_valid_raw_mrr=best)
        save_checkpoint(
            output / "last.pt", model, optimizer, epoch, best, args, audit, stale
        )
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if args.patience > 0 and stale >= args.patience:
            break
    result = {"best_valid_raw_mrr": best, "limited_run": metadata["limited_run"],
              "inference_prior": metadata["inference_prior"]}
    if not args.skip_test:
        selected = load_checkpoint(output / "best.pt", device)
        model.load_state_dict(selected["model"])
        result["test"] = evaluate(
            model,
            builder,
            splits["train"] + splits["valid"],
            splits["test"],
            device,
            args.eval_batch_size,
            args.max_eval_snapshots,
            prior_strength=args.history_prior_strength,
            prior_half_life=args.history_prior_half_life,
        )
        result["checkpoint_epoch"] = selected["epoch"]
    write_json(output / "result.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
