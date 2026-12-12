"""Discrete student updates with one masked marginal cross-entropy term.

The two main objectives follow the pinned sb3_distill SD / PPD training loops.
Explicit transition indices keep shuffled auxiliary labels aligned even when two
observations are identical or an episode spans two rollouts.
"""
import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Categorical, kl_divergence

from .observations import ACTIONS
from .policies import action
from .targets import CachedDistillation


class ExitLabels:
    def __init__(self, variant, seed):
        if variant not in ("accel", "lane", "shuffle"):
            raise ValueError(variant)
        if ACTIONS != tuple((a, d) for a in (-2, 0, 2) for d in (-1, 0, 1)):
            raise ValueError("Unexpected joint action order")
        self.variant = variant
        self.rng = np.random.default_rng(seed)
        self.entered = False
        self.stats = dict(exit_steps=0, rule_queries=0, reentry_excluded=0, changed=0,
                          classes=[0, 0, 0], label_reads=0, shuffle_seed=seed)

    def build(self, states, starts):
        labels = np.full(len(states), -1, dtype=np.int64)
        for i, x in enumerate(states):
            if starts[i]:
                self.entered = False
            if x[5] >= 0:
                continue
            self.stats["exit_steps"] += 1
            self.entered = self.entered or bool(x[6])
            if self.entered:
                self.stats["reentry_excluded"] += int(not x[6])
                continue
            a = action("gap", x)
            labels[i] = a % 3 if self.variant == "lane" else a // 3
            self.stats["rule_queries"] += 1
            self.stats["classes"][labels[i]] += 1
        if self.variant == "shuffle":
            idx = np.flatnonzero(labels >= 0)
            permuted = self.rng.permutation(labels[idx])
            self.stats["changed"] += int(np.count_nonzero(labels[idx] != permuted))
            labels[idx] = permuted
        return torch.from_numpy(labels)


def marginal_loss(log_probs, labels, variant):
    """Sum joint probabilities over the other command, normalize by the entire batch."""
    matrix = log_probs.reshape(-1, 3, 3)
    logs = torch.logsumexp(matrix, dim=1 if variant == "lane" else 2)
    return F.nll_loss(logs, labels, ignore_index=-1, reduction="sum") / len(labels)


class AuxiliaryStudent(CachedDistillation):
    def configure(self, method, options, progress):
        super().configure(method, options, progress)
        self.labels = ExitLabels(options["variant"], self.seed + options["shuffle_seed_offset"])
        self.aux_weight = options["weight"]

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        cache = self._targets()
        buffer = self.rollout_buffer
        states = buffer.observations[:, 0]
        labels = self.labels.build(states, buffer.episode_starts[:, 0])
        ppd = self.method == "ppd"
        if ppd and (self.kl_mode != "forward" or self.clip_range_vf is not None or
                    self.target_kl is not None or not self.normalize_advantage):
            raise ValueError("Unsupported PPD objective")
        epochs = self.n_epochs if ppd else self.repeats
        size = self.batch_size if ppd else len(states)
        self.labels.stats["label_reads"] += int((labels >= 0).sum()) * epochs
        for _ in range(epochs):
            order = np.random.permutation(len(states))
            for start in range(0, len(states), size):
                idx = order[start:start + size]
                obs = torch.as_tensor(states[idx])
                acts = torch.as_tensor(buffer.actions[idx, 0]).long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(obs, acts)
                dist = self.policy.get_distribution(obs).distribution
                kl = kl_divergence(Categorical(logits=cache.logits[idx]), dist)
                self.target_reads += len(idx)
                if ppd:
                    adv = torch.as_tensor(buffer.advantages[idx, 0])
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    ratio = torch.exp(log_prob - torch.as_tensor(buffer.log_probs[idx, 0]))
                    eps = self.clip_range(self._current_progress_remaining)
                    surrogate = -torch.min(adv * ratio, adv * ratio.clamp(1 - eps, 1 + eps)).mean()
                    vf = F.mse_loss(torch.as_tensor(buffer.returns[idx, 0]), values.flatten())
                    main = (surrogate + self.ent_coef * -entropy.mean() + self.vf_coef * vf
                            + self.distill_lambda * (ratio.clamp(min=1 - eps) * kl).mean())
                else:
                    vf = F.mse_loss(cache.values[idx].flatten(), values.flatten())
                    main = kl.mean() + self.vf_coef * vf + self.ent_coef * -entropy.mean()
                aux = marginal_loss(dist.logits, labels[idx], self.labels.variant)
                loss = main + self.aux_weight * aux
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
        self.progress(self)
