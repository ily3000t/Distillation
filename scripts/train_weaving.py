"""Train one independent SB3 PPO per model and training seed."""
import argparse
import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product

import libsumo as sim
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from scripts.calibrate_weaving import prepare
from scripts.repro_common import sha256, write_json
from weaving.demand import scenario
from weaving.env import ApproachFailure, WeavingEnv
from weaving.protocol import actor_parameters, fixed_config, protocol, training_stream


class TrainingEnv(WeavingEnv):
    def __init__(self, folder, stream, log):
        super().__init__(folder)
        self.stream = stream
        self.log = log
        self.counts = Counter()

    def reset(self, *, seed=None, options=None):
        # SB3 seeds the learner. Explicit traffic seeds are isolated from its RNG.
        self.profile, self.task, traffic_seed = next(self.stream)
        base = dict(profile=self.profile, task=self.task, seed=traffic_seed)
        try:
            obs, info = super().reset(seed=traffic_seed)
        except ApproachFailure as exc:
            self.record(dict(base, outcome="not_started", reason=str(exc)))
            raise
        self.simulator = sim.getVersion()
        self.record(dict(base, event="reset"))
        return obs, info

    def record(self, row):
        print(json.dumps(row, allow_nan=False), file=self.log, flush=True)

    def step(self, action):
        state, reward, term, trunc, info = super().step(action)
        if term or trunc:
            row = info["result"]
            self.counts[row["outcome"]] += 1
            self.record(dict(row, profile=self.profile, event="end"))
        return state, reward, term, trunc, info


class SaveUpdates(BaseCallback):
    """SB3 updates after rollout_end. Save at the next start, plus the last update."""
    def __init__(self, folder, cfg, env):
        super().__init__()
        self.folder = folder
        self.cfg = cfg
        self.raw_env = env
        self.files = {}
        self.start = time.monotonic()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps:
            self.snapshot()

    def _on_training_end(self):
        self.snapshot()

    def snapshot(self):
        steps = self.model.num_timesteps
        if steps % self.cfg["checkpoint_every"] == 0:
            path = self.folder / f"ppo-{steps}.zip"
            self.model.save(path)
            self.files[path.name] = sha256(path)
        progress = dict(steps=steps, updates=self.model._n_updates,
                        seconds=round(time.monotonic() - self.start, 2),
                        simulator=self.raw_env.simulator, outcomes=self.raw_env.counts,
                        checkpoints=self.files)
        write_json(self.folder / "progress.json", progress)
        if steps % self.cfg["checkpoint_every"] == 0:
            print(self.folder.name, steps, progress["seconds"], dict(self.raw_env.counts), flush=True)


def train_one(job, *, env_class=TrainingEnv, callback_class=SaveUpdates):
    folder, cfg, name, seed = job
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    out = folder / f"{name}-{seed}"
    out.mkdir()
    width = cfg["widths"][name]
    with (out / "train.jsonl").open("x", encoding="utf-8") as stream:
        env = env_class(folder, training_stream(cfg, seed), stream)
        try:
            model = PPO("MlpPolicy", env, device=cfg["device"], seed=seed,
                        policy_kwargs=dict(net_arch=dict(pi=[width, width], vf=[width, width]),
                                           activation_fn=torch.nn.Tanh),
                        **cfg["ppo"])
            actor = (model.policy.mlp_extractor.policy_net, model.policy.action_net)
            if sum(p.numel() for layer in actor for p in layer.parameters()) != actor_parameters(width):
                raise RuntimeError("Unexpected actor architecture")
            callback = callback_class(out, cfg, env)
            model.learn(total_timesteps=cfg["total_steps"], callback=callback)
            if model.num_timesteps != cfg["total_steps"] or not all(
                    torch.isfinite(p).all() for p in model.policy.parameters()):
                raise RuntimeError("Incomplete or nonfinite model")
            return out.name, dict(simulator=env.simulator, checkpoints=callback.files,
                                  outcomes=env.counts, steps=model.num_timesteps)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = protocol(args.smoke)
    jobs = list(product(cfg["widths"], cfg["training_seeds"]))
    workers = min(args.workers, len(jobs))
    if workers < 1:
        parser.error("workers must be positive")
    profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"]))}
    folder, manifest = prepare(args.run, dict(stage="ppo-training", protocol=fixed_config(cfg),
                                            profiles=profiles, workers=workers))
    manifest["versions"].update({pkg: version(pkg) for pkg in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", manifest)
    jobs = [(folder, cfg, name, seed) for name, seed in jobs]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(train_one, jobs))
    versions = {tuple(r["simulator"]) for r in results.values()}
    if len(versions) != 1:
        raise RuntimeError("Inconsistent SUMO versions")
    manifest["versions"]["simulator"] = versions.pop()
    manifest["results"] = results
    write_json(folder / "manifest.json", manifest)
    print("Completed", folder)


if __name__ == "__main__":
    main()
