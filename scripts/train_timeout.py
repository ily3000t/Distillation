"""Stage 4.3. Keep PPO and raw episode accounting intact, only change the timeout flags."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from scripts.calibrate_weaving import prepare
from scripts.evaluate_capacity import inputs
from scripts.repro_common import ROOT, sha256, write_json
from scripts.train_weaving import SaveUpdates, TrainingEnv, train_one
from weaving.demand import scenario
from weaving.distillation import read
from weaving.network import CONFIG
from weaving.protocol import fixed_config

SPEC = read(CONFIG / "timeout.json")


class FiniteTrainingEnv(TrainingEnv):
    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        if trunc:
            if term or info["result"]["outcome"] != "timeout" or info["reward_parts"]["timeout"] != -8:
                raise ValueError("Only the 45 s timeout may be recoded")
            return obs, reward, True, False, info
        return obs, reward, term, trunc, info


class TimeoutUpdates(SaveUpdates):
    """Read the current critic on terminal observations, never modify rewards or RNG."""
    expected_truncation = False

    def _on_step(self):
        info = self.locals["infos"][0]
        if info.get("result", {}).get("outcome") == "timeout":
            if bool(info["TimeLimit.truncated"]) != self.expected_truncation or not self.locals["dones"][0]:
                raise ValueError("Unexpected timeout flags")
            policy = self.model.policy
            with torch.no_grad():
                x = policy.obs_to_tensor(info["terminal_observation"])[0]
                v = policy.predict_values(x).item()
            row = dict(step=self.num_timesteps, seed=info["result"]["seed"], value=v,
                       raw=float(self.locals["rewards"][0]))
            row["applied" if self.expected_truncation else "omitted"] = self.model.gamma*v
            with (self.folder / "timeout.jsonl").open("a", encoding="utf-8") as file:
                print(json.dumps(row, allow_nan=False), file=file)
        return True


def reference(trained):
    sources, cfg, old = inputs(trained)
    if cfg["smoke"] or cfg["total_steps"] != SPEC["steps"] or cfg["checkpoint_every"] != SPEC["checkpoint_every"]:
        raise ValueError("Use the original full training budget")
    if (cfg["training_seeds"] != SPEC["training_seeds"] or cfg["tasks"] != SPEC["tasks"]
            or any(cfg["widths"][k] != v for k, v in SPEC["widths"].items())):
        raise ValueError("Unexpected training panel")
    refs = {}
    for name in SPEC["widths"]:
        for seed in SPEC["training_seeds"]:
            label = f"{name}-{seed}"
            source = sources[label]
            m = read(source / "manifest.json")
            if m["versions"] != old["versions"]:
                raise ValueError("Different historical environment")
            refs[label] = dict(source=source.name, git_sha=m["git_sha"],
                               manifest=sha256(source / "manifest.json"),
                               log=sha256(source / label / "train.jsonl"),
                               files=m["results"][label]["checkpoints"])
    return refs, cfg, old


def paired_prefix(control, treatment):
    """Match every reset and completed episode through the first original timeout."""
    n = 0
    with control.open(encoding="utf-8") as left, treatment.open(encoding="utf-8") as right:
        for line in left:
            row = json.loads(line)
            other = right.readline()
            if not other or row != json.loads(other):
                raise ValueError("Training diverged before a timeout")
            n += row["event"] == "end"
            if row.get("outcome") == "timeout":
                return n
        if right.readline():
            raise ValueError("Unexpected continuation without a timeout")
        return n


def worker(job):
    folder, cfg, name, seed, source = job
    label, result = train_one((folder, cfg, name, seed), env_class=FiniteTrainingEnv, callback_class=TimeoutUpdates)
    log = folder / label / "train.jsonl"
    if source:
        result["prefix_episodes"] = paired_prefix(source / label / "train.jsonl", log)
    result["log"] = sha256(log)
    trace = folder / label / "timeout.jsonl"
    if trace.exists():
        result["timeouts"] = sha256(trace)
    return label, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--trained", default="capacity-3seed-v1")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or Path(args.trained).name != args.trained:
        p.error("Use a run name and positive worker count")
    root = ROOT / "runs" / "weaving"
    refs, cfg, old = reference(root / args.trained)
    if args.smoke:
        from weaving.capacity import capacity
        cfg = capacity(True)
    profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"]))}
    config = dict(stage="timeout-training", trained=args.trained, protocol=fixed_config(cfg),
                  design=SPEC, references=refs, workers=args.workers, profiles=profiles)
    folder, m = prepare(args.run, config)
    m["versions"].update({k: version(k) for k in ("torch", "stable-baselines3", "cloudpickle")})
    for k in ("python", "platform", "versions", "config"):
        if k == "config":
            serialized = json.loads(json.dumps(m[k]))
            if any(serialized[f] != old[k][f] for f in ("control", "demand", "road", "actions")):
                raise ValueError("Changed environment")
        elif k == "versions":
            if any(old[k][p] != v for p, v in m[k].items()):
                raise ValueError("Changed dependencies")
        elif m[k] != old[k]:
            raise ValueError(f"Changed {k}")
    write_json(folder / "manifest.json", m)
    jobs = [(folder, cfg, name, seed, None if args.smoke else root / refs[f"{name}-{seed}"]["source"])
            for name in SPEC["widths"] for seed in cfg["training_seeds"][:1 if args.smoke else None]]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(worker, jobs))
    if any(list(v["simulator"]) != old["versions"]["simulator"] for v in results.values()):
        raise ValueError("Changed simulator")
    m["versions"]["simulator"] = old["versions"]["simulator"]
    m["results"] = results
    write_json(folder / "manifest.json", m)
    print("Completed", folder)


if __name__ == "__main__":
    main()
