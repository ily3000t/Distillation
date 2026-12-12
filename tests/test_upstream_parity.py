"""Compare the frozen-label cache with the original pinned optimizer on a tiny discrete fixture."""
import sys
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from scripts.repro_common import UPSTREAM, source
from weaving.distillation import distill_config
from weaving.observations import ACTIONS, DIM
from weaving.targets import CachedDistillation


class Fixture(gym.Env):
    observation_space = gym.spaces.Box(-1., 1., shape=(DIM,), dtype=np.float32)
    action_space = gym.spaces.Discrete(len(ACTIONS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = 0
        return np.zeros(DIM, np.float32), {}

    def step(self, action):
        self.i += 1
        obs = np.sin(np.arange(DIM) + self.i * .1 + int(action)).astype(np.float32)
        return obs, float(action == self.i % len(ACTIONS)), False, self.i == 17, {}


def fit(algo, method, cached):
    teacher = PPO("MlpPolicy", Fixture(), device="cpu", seed=8,
                  policy_kwargs=dict(net_arch=[112, 112]))
    teacher.policy.requires_grad_(False)
    teacher.policy.set_training_mode(False)
    with torch.no_grad():
        teacher.policy.action_net.weight.mul_(100)
    calls = []
    teacher.policy.action_net.register_forward_hook(lambda m, x, y: calls.append(len(y)))

    class Adapted(CachedDistillation, algo):
        pass

    learner = Adapted if cached else algo
    options = dict(n_steps=64, learning_rate=3e-4, gae_lambda=.95)
    if method == "ppd":
        options.update(n_steps=128, batch_size=64, n_epochs=10, ent_coef=.005)
    model = learner("MlpPolicy", Fixture(), device="cpu", seed=11,
                    policy_kwargs=dict(net_arch=[16, 16]), **options)
    model.set_teacher(teacher)
    if cached:
        model.configure(method, distill_config()["distill"]["methods"][method], lambda m: None)
    model.learn(total_timesteps=256)
    return model.policy.state_dict(), sum(calls), model.rollout_buffer.actions


@unittest.skipUnless((UPSTREAM / "sb3_distill.zip").exists(), "No pinned upstream archive cached locally")
class ParityTest(unittest.TestCase):
    def test_unchanged_student_update_and_fewer_teacher_evaluations(self):
        checkout = source(distill_config()["distill"]["upstream"])
        with patch.object(sys, "path", [str(checkout), *sys.path]):
            from sb3_distill import TeacherDistill, StudentDistill, ProximalPolicyDistillation
        for name, algo, baseline_queries in [("td", TeacherDistill, 512), ("sd", StudentDistill, 256),
                                             ("ppd", ProximalPolicyDistillation, 2560)]:
            with self.subTest(method=name):
                direct, before, behavior = fit(algo, name, False)
                adapted, after, sampled = fit(algo, name, True)
                self.assertEqual((before, after), (baseline_queries, 256))
                np.testing.assert_array_equal(behavior, sampled)
                torch.testing.assert_close(direct, adapted, rtol=1e-5, atol=1e-6)
