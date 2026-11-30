"""Learn historical event masks and verify their effects on correct predictions."""
import argparse
from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lsgat.data import HistoryGraphBuilder, load_dataset
from lsgat.data import read_names
from lsgat.metrics import ranks
from lsgat.model import LSGAT, ModelConfig, long_branch_settings
from lsgat.train import audit_dataset, load_checkpoint, prepare_static, seed_everything, write_json


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--mask-steps", type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(4)
    seed_everything(2023)
    checkpoint = load_checkpoint(args.checkpoint, "cpu")
    saved = checkpoint["args"]
    dataset = saved["data_name"]
    ne, nr, splits = load_dataset(args.data_root, dataset)
    audit = audit_dataset(args.data_root, dataset, splits, ne, nr)
    for split in splits:
        if audit["splits"][split]["sha256"] != checkpoint["dataset_audit"]["splits"][split]["sha256"]:
            raise ValueError("Dataset differs from checkpoint")
    cfg = ModelConfig(**checkpoint["model_config"])
    static = prepare_static(args.data_root, dataset, ne, args.device, audit, checkpoint)
    model = LSGAT(ne, nr, cfg, static=static).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    builder = HistoryGraphBuilder(ne, nr, saved["long_window"], saved["short_window"],
                                  deduplicate_long=cfg.deduplicate_long,
                                  evolve_relations=cfg.evolve_relations)
    observed = splits["train"] + splits["valid"]
    snapshot = splits["test"][0]
    inputs = builder(observed, args.device, query_time=snapshot.time)
    entities = read_names(args.data_root / dataset / "entity2id.txt")
    relations = read_names(args.data_root / dataset / "relation2id.txt")
    events = inputs.events
    times = np.array([s.time for s in observed])
    ages = len(observed) - np.searchsorted(times, events[:, 3])
    beta, half = long_branch_settings(dataset)

    def make_prior(subject, relation, removed=None):
        selected = (events[:, 0] == subject) & (events[:, 1] == relation)
        selected &= ages <= saved["long_window"]
        if removed is not None:
            selected[removed] = False
        columns = events[selected, 2]
        unique, inverse = np.unique(columns, return_inverse=True)
        last_age = np.full(len(unique), len(observed) + 1)
        np.minimum.at(last_age, inverse, ages[selected])
        return dict(rows=torch.zeros(len(unique), dtype=torch.long, device=args.device),
                    columns=torch.as_tensor(unique, device=args.device),
                    ages=torch.as_tensor(last_age, dtype=torch.float32, device=args.device),
                    strength=beta, half_life=half)

    state = model.encode(*inputs)
    triples = torch.as_tensor(snapshot.triples, device=args.device)
    correct = []

    for index, row in enumerate(snapshot.triples):
        # Select correctly predicted rank-one queries from the fixed trained model.
        subject, relation, target = map(int, row)
        if subject == target:
            continue
        query = triples[index:index+1]
        score = model.scores(state, query, long_prior=make_prior(subject, relation))
        if int(score.argmax(1)) == target and float(ranks(score, query[:, 2])[0]) == 1:
            correct.append(index)
    if not correct:
        raise ValueError("No correct queries in initial test snapshot")
    preferences = ["Accuse", "Make an appeal or request"] if dataset == "ICEWS18" else ["Use_unconventional_violence"]
    chosen = []
    for preference in preferences:
        index = next((i for i in correct if i not in chosen
                      and relations[int(snapshot.triples[i, 1])] == preference),
                     next(i for i in correct if i not in chosen))
        chosen.append(index)
    del state, triples

    args.output.mkdir(parents=True, exist_ok=True)
    origin, scale = (date(2018, 1, 1), 24) if dataset == "ICEWS18" else (date(2005, 1, 1), 1)
    def calendar(timestamp):
        return str(origin + timedelta(days=int(timestamp) // scale))

    for case_no, query_index in enumerate(chosen, 1):
        subject, relation, target = map(int, snapshot.triples[query_index])
        query = torch.tensor([[subject, relation, target]], device=args.device)
        weights = torch.ones(len(events), device=args.device)

        def measure(removed=None):
            if removed is not None:
                weights[removed] = 0
            state = model.encode(*inputs, event_weights=weights if removed is not None else None)


            prior = make_prior(subject, relation, removed)
            score = model.scores(state, query, long_prior=prior)
            if removed is not None:
                weights[removed] = 1
            return dict(probability=float(score[0, target].exp()),
                        rank=float(ranks(score, query[:, 2])[0]),
                        predicted_entity=int(score.argmax(1)))

        baseline = measure()
        if baseline["rank"] != 1 or baseline["predicted_entity"] != target:
            raise ValueError("Case is not a correct prediction")
        explanation = model.explain(
            inputs, query, dataset, saved["long_window"], steps=args.mask_steps,
        )
        if abs(explanation["original"]["probability"] - baseline["probability"]) > 1e-5:
            raise ValueError("Mask explainer baseline differs from ordinary inference")
        for event in explanation["top_events"]:
            h, r, t, time = event["fact"]
            event.update(labels=[entities[h], relations[r], entities[t]], date=calendar(time))
        mask_result = dict(
            dataset=dataset, checkpoint=str(args.checkpoint.resolve()),
            query=[subject,relation,target],
            labels=[entities[subject],relations[relation],entities[target]],
            date=calendar(snapshot.time), explanation=explanation,
        )
        write_json(args.output / f"mask_{case_no}.json", mask_result)
        def occlude(indices):
            # Occlude the same facts in both graph messages and historical scores.
            row = measure(indices)
            row.update(masked_events=len(indices),
                       probability_drop=baseline["probability"] - row["probability"])
            return row
        same_s, same_o = events[:, 0] == subject, events[:, 2] == target
        groups = {key: occlude(np.flatnonzero(mask)) for key, mask in {
            "same_subject": same_s, "same_object": same_o,
            "both": same_s & same_o, "either": same_s | same_o}.items()}
        indices = np.flatnonzero(same_s | same_o)
        facts, inverse = np.unique(events[indices, :3], axis=0, return_inverse=True)
        ordered = np.argsort(inverse, kind="stable")
        blocks = np.split(indices[ordered], np.cumsum(np.bincount(inverse))[:-1])
        measurements = []
        for number, (fact, block) in enumerate(zip(facts, blocks), 1):
            h, r, t = map(int, fact)
            row = occlude(block)
            row.update(fact=[h,r,t], labels=[entities[h], relations[r], entities[t]],
                       dates=sorted(set(calendar(v) for v in events[block, 3])),
                       matches_subject=h == subject, matches_object=t == target)
            measurements.append(row)
            if number % 200 == 0:
                print(dataset, case_no, number, "/", len(facts), flush=True)
        measurements.sort(key=lambda row: row["probability_drop"], reverse=True)
        rng = np.random.default_rng(2023)
        for group in groups.values():
            group["random_controls_same_size"] = [
                occlude(rng.choice(len(events), size=group["masked_events"], replace=False))
                for _ in range(4)]
        result = dict(dataset=dataset, query=[subject,relation,target],
                      labels=[entities[subject],relations[relation],entities[target]],
                      date=calendar(snapshot.time), query_index=query_index,
                      checkpoint=str(args.checkpoint.resolve()), checkpoint_epoch=checkpoint["epoch"],
                      seed=2023, beta=beta, half_life=half, baseline=baseline,
                      groups=groups, tested_facts=len(facts), top_facts=measurements[:4],
                      learned_explanation=explanation,
                      all_facts=measurements,
                      selection="first correct nonself query in file order for the selected relation",
                      occlusion="Remove all occurrences of each triple from both event messages and recency prior; fixed graph normalization and static initialization")
        write_json(args.output / f"case_{case_no}.json", result)
        print("Saved case", dataset, case_no, result["labels"], flush=True)


if __name__ == "__main__":
    main()
