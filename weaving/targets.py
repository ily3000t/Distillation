"""Single-environment, discrete-action adapter for the pinned sb3_distill algorithms."""
from types import SimpleNamespace

import torch
from stable_baselines3.common.distributions import CategoricalDistribution


class Targets:
    """Match SB3's shuffled minibatches by exact float32 observation bytes.

    The frozen feedforward teacher is deterministic for a given observation.
    Repeated observations have the same labels and still count once per transition.
    """
    def __init__(self, observations, logits, values):
        if len(observations) != len(logits) or logits.requires_grad:
            raise ValueError("Expected one detached action distribution per decision")
        self.logits, self.values = logits, values
        self.index = {x.tobytes(): i for i, x in enumerate(observations.numpy())}
        self.reads = 0

    def indices(self, observations):
        return [self.index[x.tobytes()] for x in observations.numpy()]

    def get_distribution(self, observations):
        self.reads += len(observations)
        return CategoricalDistribution(self.logits.shape[-1]).proba_distribution(
            action_logits=self.logits[self.indices(observations)])

    def predict_values(self, observations):
        if self.values is None:
            raise RuntimeError("PPD does not use teacher value targets")
        return self.values[self.indices(observations)]


class CachedDistillation:
    """Mixin that leaves the upstream policy loss, KL direction and PPD clipping intact."""
    def configure(self, method, options, progress):
        self.method = method
        self.teacher_drives = options["driver"] == "teacher"
        self.repeats = options["repeats"]
        self.progress = progress
        self.student = self.policy
        self.teacher_logits = []
        self.queries = self.target_reads = self.optimizer_steps = self.value_queries = 0
        self.teacher_model.policy.action_net.register_forward_hook(self._observe_teacher)
        self.teacher_model.policy.value_net.register_forward_hook(self._observe_values)
        self.student.optimizer.register_step_post_hook(self._count_update)

    def _observe_teacher(self, module, args, output):
        self.queries += len(output)
        self.teacher_logits.append(output.detach())

    def _observe_values(self, module, args, output):
        self.value_queries += len(output)

    def _count_update(self, *args):
        self.optimizer_steps += 1

    @torch.no_grad()
    def _targets(self):
        if self.policy is not self.student or self.n_envs != 1 or self.device.type != "cpu":
            raise RuntimeError("Expected restored student and a single CPU environment")
        buffer = self.rollout_buffer
        observations = torch.as_tensor(buffer.observations[:, 0])
        teacher = self.teacher_model.policy
        if self.teacher_drives:
            values = torch.as_tensor(buffer.values).reshape(-1, 1)
        else:
            if self.teacher_logits:
                raise RuntimeError("Unexpected teacher action on a student rollout")
            teacher.get_distribution(observations)
            values = None if self.method == "ppd" else teacher.predict_values(observations)
        logits = torch.cat(self.teacher_logits)
        self.teacher_logits.clear()
        if self.queries != self.num_timesteps:
            raise RuntimeError("Unmatched teacher query budget")
        if self.teacher_drives:
            actions = torch.as_tensor(buffer.actions).long().reshape(-1)
            behavior = torch.distributions.Categorical(logits=logits).log_prob(actions)
            torch.testing.assert_close(behavior, torch.as_tensor(buffer.log_probs).flatten())
        return Targets(observations, logits, values)

    def train(self):
        cache = self._targets()
        teacher = self.teacher_model
        self.teacher_model = SimpleNamespace(policy=cache)
        try:
            for _ in range(self.repeats):
                super().train()
        finally:
            self.teacher_model = teacher
        self.target_reads += cache.reads
        self.progress(self)
