import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO

from scripts.repro_common import UPSTREAM, source
from weaving.auxiliary import auxiliary_config
from weaving.auxiliary_loss import AuxiliaryStudent, ExitLabels, marginal_loss
from weaving.observations import DIM
from weaving.targets import CachedDistillation


def observations(n):
    x = np.zeros((n, DIM), dtype=np.float32)
    x[:, 5], x[:, 12] = -1, 1
    x[::2, 34] = 1
    return x


class LossTest(unittest.TestCase):
    def test_masks_across_rollout_and_episode_boundaries(self):
        x = observations(6)
        x[0, 5], x[2, 6] = 1, 1
        labels = ExitLabels("accel", 19)
        self.assertEqual(labels.build(x[:3], [1, 1, 0]).tolist(), [-1, 2, -1])
        self.assertEqual(labels.build(x[3:], [0, 1, 0]).tolist(), [-1, 0, 2])
        self.assertEqual(labels.stats["rule_queries"], 3)
        self.assertEqual(labels.stats["reentry_excluded"], 1)

    def test_shuffle_preserves_histogram_only_on_eligible_steps(self):
        x = observations(64)
        x[1, 5] = 1
        plain = ExitLabels("accel", 1).build(x, [0] * len(x))
        shuffled = ExitLabels("shuffle", 1).build(x, [0] * len(x))
        self.assertTrue(torch.equal(plain.sort().values, shuffled.sort().values))
        self.assertFalse(torch.equal(plain, shuffled))
        self.assertEqual(int(shuffled[1]), -1)

    def test_marginals_and_masked_gradients(self):
        logits = torch.arange(1., 10.).log().repeat(2, 1).requires_grad_()
        for mode, mass in (("accel", 6.), ("lane", 12.)):
            loss = marginal_loss(logits.log_softmax(1), torch.tensor([0, -1]), mode)
            torch.testing.assert_close(loss, -torch.tensor(mass / 45).log() / 2)
            g, = torch.autograd.grad(loss, logits)
            self.assertTrue(g[0].abs().sum() > 0)
            self.assertEqual(g[1].abs().sum(), 0)
            self.assertEqual(marginal_loss(logits.log_softmax(1), torch.tensor([-1, -1]), mode), 0)


@unittest.skipUnless((UPSTREAM / "sb3_distill.zip").exists(), "Pinned archive required")
class ZeroWeightTest(unittest.TestCase):
    def test_both_objectives_reduce_to_pinned_baselines(self):
        from test_upstream_parity import Fixture

        class ExitFixture(Fixture):
            def step(self, a):
                obs, *rest = super().step(a)
                obs[5], obs[6], obs[12] = -1, 0, 1
                return obs, *rest

        cfg = auxiliary_config(True)
        checkout = source(cfg["distill"]["upstream"])
        with patch.object(sys, "path", [str(checkout), *sys.path]):
            from sb3_distill import StudentDistill, ProximalPolicyDistillation
        for base, algorithm in (("sd10", StudentDistill), ("ppd", ProximalPolicyDistillation)):
            states = []
            for mixin, weight in [(CachedDistillation, 0), (AuxiliaryStudent, 0), (AuxiliaryStudent, 1)]:
                class Learner(mixin, algorithm):
                    pass

                teacher = PPO("MlpPolicy", ExitFixture(), seed=27, device="cpu")
                teacher.policy.requires_grad_(False)
                opts = cfg["distill"]["methods"][base + "_accel"]
                params = cfg["ppo"] if base == "ppd" else dict(n_steps=64, learning_rate=.0003)
                student = Learner("MlpPolicy", ExitFixture(), seed=11, device="cpu",
                                  policy_kwargs=dict(net_arch=[16, 16]), **params)
                student.set_teacher(teacher)
                student.configure(base, dict(opts, weight=weight), lambda m: None)
                student.learn(512)
                states.append(student.policy.state_dict())
                self.assertEqual((student.queries, student.optimizer_steps, student.target_reads), (512, 80, 5120))
            torch.testing.assert_close(states[0], states[1], rtol=1e-5, atol=1e-6)
            self.assertFalse(torch.allclose(states[1]["action_net.weight"], states[2]["action_net.weight"]))
