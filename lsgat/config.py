"""Model dimensions and dataset-specific training configuration."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {"ICEWS18": (304, 10), "ICEWS05-15": (500, 15)}


@dataclass
class ModelConfig:
    dim: int = 200
    long_layers: int = 2
    short_layers: int = 2
    dropout: float = 0.2
    channels: int = 50
    kernel_size: int = 3
    normalize: bool = True
    alpha: float = 0.3
    block_size: int = 2
    evolve_relations: bool = False
    deduplicate_long: bool = False
    static_init: bool = False


def parser():
    p = argparse.ArgumentParser(
        description="Train and evaluate LSGAT."
    )
    p.add_argument("--config", type=Path)
    p.add_argument("--dataset", "-d", choices=PRESETS, default="ICEWS18")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument(
        "--data-name",
        help="Actual dataset subdirectory",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--evaluate-every", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--block-size", type=int, default=2)
    p.add_argument("--evolve-relations", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--deduplicate-long", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--static-init", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--long-window", type=int)
    p.add_argument("--short-window", type=int)
    p.add_argument("--dim", type=int, default=200)
    p.add_argument("--long-layers", type=int, default=2)
    p.add_argument("--short-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--channels", type=int, default=50)
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--graph-cache-size", type=int, default=64)
    p.add_argument("--log-every-snapshots", type=int, default=100)
    p.add_argument("--max-train-snapshots", type=int)
    p.add_argument("--max-eval-snapshots", type=int)
    p.add_argument("--ordered-training", action="store_true")
    p.add_argument(
        "--resume", type=Path, help="Resume last.pt, preserving optimizer and RNG state"
    )
    p.add_argument("--test", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--skip-test", action="store_true")
    return p


def parse_args(argv=None):
    p = parser()
    preliminary, _ = p.parse_known_args(argv)
    config_path = preliminary.config or ROOT / "configs" / f"{preliminary.dataset}.json"
    defaults = json.loads(config_path.read_text())
    unknown = set(defaults) - {action.dest for action in p._actions}
    if unknown:
        p.error(f"Unknown config options: {sorted(unknown)}")
    p.set_defaults(**defaults)
    args = p.parse_args(argv)
    args.config = Path(config_path)
    args.data_root = Path(args.data_root)
    args.output = Path(args.output or ROOT / "runs" / f"{args.dataset}_seed{args.seed}")
    args.long_window = (
        PRESETS[args.dataset][0] if args.long_window is None else args.long_window
    )
    args.short_window = (
        PRESETS[args.dataset][1] if args.short_window is None else args.short_window
    )
    if min(args.long_window, args.short_window) < 1:
        p.error("Both history windows must be positive")
    for name in (
        "batch_size",
        "eval_batch_size",
        "epochs",
        "evaluate_every",
        "num_threads",
        "graph_cache_size",
    ):
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if args.lr <= 0 or args.grad_clip <= 0 or not 0 < args.alpha < 1:
        p.error("Invalid learning rate, gradient clip, or alpha")
    for name in ("max_train_snapshots", "max_eval_snapshots"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if args.test and args.resume:
        p.error("--test and --resume cannot be combined")
    return args

