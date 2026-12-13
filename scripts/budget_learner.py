"""Continuous SB3 PPO with resumable post-update checkpoints, one libsumo per worker."""
import math
import random
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from scripts.budget_store import completed, lines, point, publish, read, verify
from scripts.repro_common import write_json
from weaving.budget import drivers, metrics
from weaving.budget_env import BudgetTrainingEnv
from weaving.deployment import extract


def capture_rng(env):
    alg, keys, pos, cached, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=[alg, keys.tolist(), pos, cached, value],
                torch=torch.get_rng_state().tolist(), action=env.action_space.np_random.bit_generator.state,
                gym=env.np_random.bit_generator.state)


def restore_rng(env, state):
    version, keys, gaussian = state["python"]
    random.setstate((version, tuple(keys), gaussian))
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    env.action_space.np_random.bit_generator.state = state["action"]
    env.np_random.bit_generator.state = state["gym"]


def restore(model, env, state):
    """Rebuild SUMO and the monitor's partial reward buffer without sampling an action."""
    active = state["episode"]
    vec = model.get_env()
    obs = vec.reset()
    for action in active["actions"]:
        obs, _, done, _ = vec.step(np.array([action]))
        if done[0]:
            raise ValueError("Episode ended during prefix reconstruction")
    if (active != env.active_episode() or not np.array_equal(obs, model._last_obs)
            or bool(model._last_episode_starts[0]) != (not active["actions"])
            or state["steps"] != model.num_timesteps or state["updates"] != model._n_updates):
        raise ValueError("Incomplete or divergent resume")
    restore_rng(env, state["rng"])


class Recorder(BaseCallback):
    def __init__(self, folder, label, cfg, env, start):
        super().__init__()
        self.folder, self.label, self.cfg, self.raw = folder, label, cfg, env
        self.start = start
        self.episodes, self.updates = [], []
        self.since = time.monotonic()

    def _on_step(self):
        info = self.locals["infos"][0]
        if "result" in info:
            row = dict(info["result"], step=self.num_timesteps)
            if row["outcome"] == "timeout":
                bootstrap = self.raw.mode == "truncated"
                if bool(info["TimeLimit.truncated"]) != bootstrap or not self.locals["dones"][0]:
                    raise ValueError("Unexpected SB3 timeout handling")
                policy = self.model.policy
                with torch.no_grad():
                    x = policy.obs_to_tensor(info["terminal_observation"])[0]
                    row["terminal_value"] = policy.predict_values(x).item()
                row["bootstrap"] = self.model.gamma * row["terminal_value"] if bootstrap else 0.
            self.episodes.append(row)
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps > self.start:
            self.after_update()

    def _on_training_end(self):
        self.after_update()

    def after_update(self):
        model, every = self.model, self.cfg["checkpoint_every"]
        step = model.num_timesteps
        values = {k[6:]: float(v) for k, v in model.logger.name_to_value.items()
                  if k.startswith("train/") and math.isfinite(float(v))}
        if "approx_kl" not in values or model._n_updates != step // model.n_steps * model.n_epochs:
            raise ValueError("Not a completed PPO update")
        self.updates.append(dict(step=step, **values))
        if step % every:
            return
        if (len(self.updates) != every // model.n_steps
                or not all(torch.isfinite(p).all() for p in model.policy.parameters())):
            raise ValueError("Invalid update interval")
        dest = point(self.folder, "models", self.label, step)
        with publish(dest, label=self.label, step=step) as tmp:
            with torch.random.fork_rng(devices=[]):
                actor = extract(model)
                if sum(p.numel() for p in actor.parameters()) != self.cfg["actor_parameters"][
                        self.label.rsplit("-", 1)[0]]:
                    raise ValueError("Actor width mismatch")
                torch.save(actor.state_dict(), tmp / "actor.pt")
            model.save(tmp / "ppo.zip")
            state = dict(steps=step, updates=model._n_updates, episode=self.raw.active_episode(),
                         rng=capture_rng(self.raw))
            write_json(tmp / "state.json", state)
            lines(tmp / "episodes.jsonl", self.episodes)
            lines(tmp / "updates.jsonl", self.updates)
            groups = {"all": metrics(self.episodes)}
            for task in self.cfg["tasks"]:
                groups[task] = metrics([r for r in self.episodes if r["task"] == task])
            write_json(tmp / "metrics.json", groups)
        print("train", self.label, step, round(time.monotonic()-self.since, 2), flush=True)
        self.episodes.clear()
        self.updates.clear()
        self.since = time.monotonic()


def train(folder, cfg, label, until):
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    mode, width, seed = drivers(cfg)[label]
    steps = completed(folder, "models", label, cfg["checkpoint_every"])
    start = steps[-1] if steps else 0
    if start >= until:
        return start
    if start:
        src = point(folder, "models", label, start)
        verify(src, label=label, step=start)
        state = read(src / "state.json")
    env = BudgetTrainingEnv(folder, cfg, mode, seed, state["episode"]["resets"] - 1 if start else 0)
    try:
        if start:
            model = PPO.load(src / "ppo.zip", env=env, device="cpu", force_reset=False)
            restore(model, env, state)
        else:
            model = PPO("MlpPolicy", env, device="cpu", seed=seed,
                        policy_kwargs=dict(net_arch=dict(pi=[width]*2, vf=[width]*2),
                                           activation_fn=torch.nn.Tanh), **cfg["ppo"])
        model.learn(total_timesteps=until-start, reset_num_timesteps=not start,
                    callback=Recorder(folder, label, cfg, env, start))
        if model.num_timesteps != until:
            raise ValueError("Incorrect step budget")
        return model.num_timesteps
    finally:
        env.close()
