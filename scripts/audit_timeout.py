"""Measure the SB3 rollout reward for two encodings of the same timeout transition."""
import argparse
import math
import sys
from dataclasses import asdict
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from scripts.calibrate_weaving import prepare
from scripts.report_capacity import write_table
from scripts.repro_common import source, write_json
from scripts.weaving_replay import actor_metadata, controller, frozen_source
from weaving.demand import scenario
from weaving.distillation import read
from weaving.env import WeavingEnv
from weaving.network import CONFIG


class Replay(gym.Env):
    """Repeated one-transition fixture, ignoring sampled actions. No policy updates."""
    def __init__(self, before, after, reward, truncated):
        self.observation_space = gym.spaces.Box(-1., 1., before.shape, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.before, self.after = before, after
        self.reward, self.truncated = reward, truncated

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.before.copy(), {}

    def step(self, action):
        return self.after.copy(), self.reward, not self.truncated, self.truncated, {}


def probe(before, after, reward, gamma, critic, seed):
    records = []
    for truncated in (True, False):
        model = PPO("MlpPolicy", Replay(before, after, reward, truncated), n_steps=2, batch_size=2,
                    device="cpu", gamma=gamma, seed=seed)
        with torch.no_grad():
            model.policy.value_net.weight.zero_()
            model.policy.value_net.bias.fill_(critic)
        _, callback = model._setup_learn(2)
        vec = model.get_env()
        try:
            model.collect_rollouts(vec, callback, model.rollout_buffer, n_rollout_steps=2)
            info = vec.buf_infos[0]
            if bool(info["TimeLimit.truncated"]) != truncated or not np.array_equal(
                    info["terminal_observation"], after):
                raise ValueError("Vector environment lost terminal information")
            expected = reward + (gamma * critic if truncated else 0)
            for values in (model.rollout_buffer.rewards, model.rollout_buffer.returns):
                np.testing.assert_allclose(values, expected, atol=2e-6)
            records.append(dict(mode="truncated" if truncated else "terminated", raw=reward,
                                critic=critic, gamma=gamma, expected=expected,
                                buffer=float(model.rollout_buffer.rewards[0, 0]),
                                target=float(model.rollout_buffer.returns[0, 0])))
        finally:
            vec.close()
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluated", default="aux-eval-v1")
    p.add_argument("--run", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    frozen = frozen_source(args.evaluated)
    spec = read(CONFIG / "audit.json")["bootstrap_probe"]
    seed = spec["training_seed"]
    actor = actor_metadata(frozen, spec["model"], seed)
    drive = controller(frozen[0], actor)
    gamma = frozen[1]["config"]["protocol"]["ppo"]["gamma"]
    upstream = read(CONFIG / "distill.json")["upstream"]
    sys.path.insert(0, str(source(upstream)))
    from sb3_distill import ProximalPolicyDistillation
    from weaving.auxiliary_loss import AuxiliaryStudent
    from weaving.targets import CachedDistillation

    for mixin in (CachedDistillation, AuxiliaryStudent):
        learner = type("Learner", (mixin, ProximalPolicyDistillation), {})
        if learner.collect_rollouts is not PPO.collect_rollouts:
            raise RuntimeError("Student collection differs from SB3 PPO")
    profile = spec["profile"]
    folder, m = prepare(args.run, dict(stage="timeout-audit", fixture=spec, actor=actor,
                                       upstream=upstream, gamma=gamma, evaluated=args.evaluated,
                                       profiles={profile: asdict(scenario(profile))}))
    for name in ("torch", "stable-baselines3"):
        m["versions"][name] = version(name)
    env = WeavingEnv(folder, profile, spec["task"])
    try:
        obs, _ = env.reset(seed=spec["traffic_seed"])
        m["versions"]["simulator"] = env.sim.getVersion()
        with torch.inference_mode():
            while True:
                before = obs
                obs, reward, end, trunc, info = env.step(drive(before))
                if end or trunc:
                    break
        if end or not trunc or not math.isclose(info["reward_parts"]["timeout"], -8):
            raise ValueError("Expected a truncated SUMO timeout")
        m["transition"] = info
    finally:
        env.close()
    table = probe(before, obs, reward, gamma, spec["critic"], seed)
    m["results"] = table
    write_table(folder / "bootstrap.csv", table)
    write_json(folder / "manifest.json", m)
    print(table)


if __name__ == "__main__":
    main()
