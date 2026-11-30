"""Long and short encoders, weighted probability fusion and learnable historical explanation masks."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .config import ModelConfig
from .decoder import ConvTransDecoder
from .layers import HRGATLayer, LongRGCN, RelationEvolution, StaticGraphEncoder


def long_branch_settings(dataset):
    # Use a fixed score adjustment strength and a dataset-specific temporal decay scale.
    return 4.0, {"ICEWS18": 7, "ICEWS05-15": 30}[dataset]


class LastOccurrence:
    def __init__(self, num_relations, observed):
        self.num_relations = num_relations
        self.index = {}
        self.step = 0
        for snapshot in observed:
            self.reveal(snapshot)

    def reveal(self, snapshot):
        for subject, relation, obj in snapshot.triples.tolist():
            self.index.setdefault((subject, relation), {})[obj] = self.step
            self.index.setdefault((obj, relation + self.num_relations), {})[subject] = self.step
        self.step += 1

    def recent_targets(self, queries, window, device):
        rows, columns, ages = [], [], []
        for row, (subject, relation, _) in enumerate(queries.tolist()):
            for obj, last in self.index.get((subject, relation), {}).items():
                age = self.step - last
                if 1 <= age <= window:
                    rows.append(row)
                    columns.append(obj)
                    ages.append(age)
        return (
            torch.as_tensor(rows, dtype=torch.long, device=device),
            torch.as_tensor(columns, dtype=torch.long, device=device),
            torch.as_tensor(ages, dtype=torch.float32, device=device),
        )


def recency_log_bonus(ages, half_life):
    return torch.log1p(torch.exp2(-ages / half_life))


def apply_long_prior(log_probs, rows, columns, ages, strength, half_life, log_bonus=None):
    # Renormalize adjusted long-term scores before fusing the two probability distributions.
    adjusted = log_probs.clone()
    bonus = recency_log_bonus(ages, half_life) if log_bonus is None else log_bonus
    adjusted[rows, columns] += strength * bonus
    return F.log_softmax(adjusted, dim=-1)


class InterpretingModule:
    """Post-hoc GNNExplainer-style masks over query-related historical facts."""

    def __init__(self, predictor):
        self.predictor = predictor

    def explain(self, inputs, query, dataset, long_window, steps=100, lr=0.05, top_k=4):
        if steps < 1 or lr <= 0 or top_k < 1:
            raise ValueError("Invalid explanation settings")
        model = self.predictor
        device = model.dynamic_emb.device
        query = torch.as_tensor(query, dtype=torch.long, device=device).reshape(1, 3)
        subject, relation, target = query[0].tolist()
        events = inputs.events
        # Restrict explanation candidates to historical events with the same subject or object.
        eligible = np.flatnonzero((events[:, 0] == subject) | (events[:, 2] == target))
        if not len(eligible):
            raise ValueError("The query has no matching historical endpoints")
        _, time_groups = np.unique(events[:, 3], return_inverse=True)
        ages = len(np.unique(events[:, 3])) - time_groups
        prior_ids = np.flatnonzero(
            (events[:, 0] == subject) & (events[:, 1] == relation) & (ages <= long_window)
        )
        candidates, groups = np.unique(events[prior_ids, 2], return_inverse=True)
        prior_ids = torch.as_tensor(prior_ids, device=device)
        groups = torch.as_tensor(groups, device=device)
        candidates = torch.as_tensor(candidates, device=device)
        beta, half = long_branch_settings(dataset)
        decay = recency_log_bonus(torch.as_tensor(ages, dtype=torch.float32, device=device), half)
        eligible_ids = torch.as_tensor(eligible, device=device)

        def prior(weights):
            # Gate the temporal contributions of repeated occurrences supporting each candidate.
            bonus = weights.new_zeros(len(candidates))
            bonus = bonus.scatter_reduce(
                0, groups, weights[prior_ids] * decay[prior_ids],
                reduce="amax", include_self=False,
            )
            return dict(rows=torch.zeros_like(candidates), columns=candidates, ages=None,
                        strength=beta, half_life=half, log_bonus=bonus)

        def score(weights=None):
            values = torch.ones(len(events), device=device) if weights is None else weights
            context = prior(values)
            state = model.encode(*inputs, event_weights=weights)
            return model.scores(state, query, long_prior=context)

        def metrics(scores):
            target_score = scores[0, target]
            rank = 1 + (scores[0] > target_score).sum().float()
            rank += ((scores[0] == target_score).sum().float() - 1) / 2
            return dict(probability=float(target_score.exp()), rank=float(rank),
                        predicted_entity=int(scores.argmax(1)))

        flags = [p.requires_grad for p in model.parameters()]
        was_training = model.training
        model.eval()
        # Freeze the predictor and optimize only historical event masks for this query.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        try:
            with torch.no_grad():
                original_scores = score()
                baseline = metrics(original_scores)
                ones = torch.ones(len(events), device=device)
                full_mask_error = float((score(ones).exp() - original_scores.exp()).abs().max())
                if baseline["predicted_entity"] != target or baseline["rank"] != 1:
                    raise ValueError("Explanation requires a correct rank-one prediction")
            with torch.enable_grad():
                logits = nn.Parameter(torch.full((len(eligible),), 3.0, device=device))
                optimizer = torch.optim.Adam([logits], lr=lr)
                trace = []
                for step in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    weights = torch.ones(len(events), device=device).scatter(
                        0, eligible_ids, logits.sigmoid(),
                    )
                    # Eq. (4): minimize the negative log probability of the original prediction on the masked graph.
                    loss = -score(weights)[0, target]
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite mask objective")
                    loss.backward()
                    if logits.grad is None or not torch.isfinite(logits.grad).all():
                        raise FloatingPointError("Invalid mask gradients")
                    grad_norm = float(logits.grad.norm())
                    optimizer.step()
                    trace.append(dict(step=step+1, nll=float(loss.detach()), gradient_norm=grad_norm))
            with torch.no_grad():
                learned = logits.sigmoid()
                weights = torch.ones(len(events), device=device).scatter(0, eligible_ids, learned)
                order = torch.argsort(learned, descending=True, stable=True)[:top_k]
                chosen = eligible_ids[order]
                keep = torch.ones_like(weights)
                keep[eligible_ids] = 0
                keep[chosen] = 1
                delete = torch.ones_like(weights)
                delete[chosen] = 0
                result = dict(
                    objective="Negative log probability of the original correct prediction",
                    mask="One sigmoid parameter per matching historical event, shared across branches and inverse edges",
                    scope="same subject or same object; events outside the selected scope remain active",
                    prior_mask="Maximum of masked recency contributions over occurrences of each candidate",
                    regularization="none", steps=steps, learning_rate=lr, top_k=top_k,
                    candidate_events=len(eligible), query=[subject, relation, target],
                    original=baseline, soft_mask=metrics(score(weights)),
                    keep_top_k=metrics(score(keep)), delete_top_k=metrics(score(delete)),
                    full_mask_max_probability_error=full_mask_error,
                    weights=learned.cpu().tolist(), event_indices=eligible.tolist(), trace=trace,
                    top_events=[dict(event_index=int(i), fact=events[i].tolist(),
                                     weight=float(learned[j]))
                                for i,j in zip(chosen.tolist(),order.tolist())],
                )
            return result
        finally:
            for parameter, flag in zip(model.parameters(), flags):
                parameter.requires_grad_(flag)
            model.train(was_training)


class LSGAT(nn.Module):
    def __init__(self, num_entities, num_relations, config=None, static=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        if c.dim < 1 or min(c.long_layers, c.short_layers, c.block_size) < 1:
            raise ValueError("Invalid model dimensions or layer count")
        if not 0 < c.alpha < 1:
            raise ValueError("Mixture weight must be between zero and one")
        if not 0 <= c.dropout < 1:
            raise ValueError("Dropout must be in [0,1)")
        self.num_relations = num_relations
        self.dynamic_emb = nn.Parameter(torch.empty(num_entities, c.dim))
        self.emb_rel = nn.Parameter(torch.empty(2 * num_relations, c.dim))
        nn.init.normal_(self.dynamic_emb)
        nn.init.xavier_normal_(self.emb_rel)
        if c.static_init:
            if static is None:
                raise ValueError("Static initialization requires an entity-word graph")
            self.static_graph, num_words, num_static_relations = static
            self.static_encoder = StaticGraphEncoder(
                c.dim, num_words, num_static_relations, c.block_size, c.dropout,
            )
        self.long_encoder = LongRGCN(c.dim, 2 * num_relations, c.long_layers,
                                    c.dropout, c.block_size)
        self.long_decoder = ConvTransDecoder(c.dim, c.channels, c.kernel_size, c.dropout)
        if c.evolve_relations:
            self.long_relation = RelationEvolution(c.dim)
        self.short_layers = nn.ModuleList([
            HRGATLayer(c.dim, c.dropout) for _ in range(c.short_layers)
        ])
        self.entity_cell = nn.GRUCell(c.dim, c.dim)
        self.short_decoder = ConvTransDecoder(c.dim, c.channels, c.kernel_size, c.dropout)
        if c.evolve_relations:
            self.short_relation = RelationEvolution(c.dim)

    def norm(self, value):
        return F.normalize(value, dim=-1) if self.config.normalize else value

    def encode(self, long_graph, short_graphs, event_weights=None):
        base = self.dynamic_emb
        if self.config.static_init:
            if self.static_graph.device != base.device:
                self.static_graph = self.static_graph.to(base.device)
            # Initialize both temporal encoders with entity representations from the static entity-word graph.
            base = self.static_encoder(self.static_graph, base)
        base = self.norm(base)
        state = {} if self.config.evolve_relations else {"relations": self.emb_rel}
        if long_graph is None:
            raise ValueError("Long branch needs a nonempty history window")
        # Long-term module: apply block-diagonal R-GCN to the deduplicated global history graph.
        state["long"] = self.norm(self.long_encoder(long_graph, base, event_weights))
        if self.config.evolve_relations:
            state["long_relations"] = self.norm(self.long_relation(
                long_graph, base, self.emb_rel, self.emb_rel, event_weights,
            ))
        if not short_graphs:
            raise ValueError("Short branch needs a nonempty history window")
        short = base
        relations = self.emb_rel
        for graph in short_graphs:
            # Short-term module: update relations per snapshot, aggregate with HRGAT, and evolve entities with a GRU.
            if self.config.evolve_relations:
                relations = self.norm(self.short_relation(
                    graph, short, self.emb_rel, relations, event_weights,
                ))
            convolved = short
            for layer in self.short_layers:
                convolved = layer(graph, convolved, relations, event_weights)
            short = self.norm(self.entity_cell(self.norm(convolved), short))
        state["short"] = short
        if self.config.evolve_relations:
            state["short_relations"] = relations
        return state

    def branch_log_probs(self, state, triples, branch):
        entities = torch.tanh(state[branch])
        relations = state[branch + "_relations"] if self.config.evolve_relations else state["relations"]
        decoder = getattr(self, branch + "_decoder")
        logits = decoder(entities[triples[:, 0]], relations[triples[:, 1]], entities)
        return F.log_softmax(logits, dim=-1)

    def scores(self, state, triples, long_prior=None):
        long = self.branch_log_probs(state, triples, "long")
        if long_prior is not None:
            long = apply_long_prior(long, **long_prior)
        # Eq. (3): mix the branch probabilities with weights alpha and 1-alpha.
        return torch.logaddexp(
            long + math.log(self.config.alpha),
            self.branch_log_probs(state, triples, "short") + math.log1p(-self.config.alpha),
        )

    def loss(self, state, triples):
        return F.nll_loss(self.scores(state, triples), triples[:, 2])

    def explain(self, inputs, query, dataset, long_window, steps=100, lr=0.05, top_k=4):
        return InterpretingModule(self).explain(
            inputs, query, dataset, long_window, steps=steps, lr=lr, top_k=top_k,
        )
