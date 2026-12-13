"""Audit the complete common 65,536-step prefix against each archived PPO run."""
import argparse
import json

import numpy as np
from stable_baselines3 import PPO

from scripts.budget_store import point, read, verify
from scripts.replay_timeout_control import check
from scripts.repro_common import provenance, sha256, write_json
from scripts.train_budget import PACKAGES, run_dir
from weaving.budget import drivers, plan


def legacy(mode, width, seed):
    if mode == "terminated":
        name = "finite-v1"
    elif width in (112, 256):
        name = "ppo-pilot-v1"
    else:
        name = "capacity-3seed-v1"
    prefix = {112: "small", 256: "teacher"}.get(width, f"w{width}")
    return run_dir(name) / f"{prefix}-{seed}"


def equal_models(old, new, step):
    a, b = [PPO.load(f, device="cpu") for f in (old, new)]
    if a.num_timesteps != step or b.num_timesteps != step or a._n_updates != b._n_updates:
        raise ValueError("Different update count")
    for attr in ("_last_obs", "_last_episode_starts"):
        np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
    check(a.policy.state_dict(), b.policy.state_dict())
    check(a.policy.optimizer.state_dict(), b.policy.optimizer.state_dict())


def compare_prefix(folder, label, cfg):
    source = legacy(*drivers(cfg)[label])
    manifest = source.parent / "manifest.json"
    previous = read(manifest)
    hashes = previous["results"][source.name]["checkpoints"]
    checkpoints = {}
    count = 0
    with (source / "train.jsonl").open(encoding="utf-8") as log:
        for step in range(cfg["checkpoint_every"], cfg["budgets"][0]+1, cfg["checkpoint_every"]):
            path = point(folder, "models", label, step)
            meta = verify(path, label=label, step=step)
            for line in (path / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                start, end = json.loads(next(log)), json.loads(next(log))
                if (start != dict(profile=row["profile"], task=row["task"], seed=row["seed"], event="reset")
                        or end.pop("event") != "end" or any(row[k] != v for k, v in end.items())):
                    raise ValueError(f"Episode mismatch {label} at episode {count+1}")
                count += 1
            old = source / f"ppo-{step}.zip"
            if old.name in hashes:
                if sha256(old) != hashes[old.name]:
                    raise ValueError(f"Modified reference {old}")
                equal_models(old, path / "ppo.zip", step)
                checkpoints[step] = dict(old=hashes[old.name], new=meta["files"]["ppo.zip"])
        active = read(path / "state.json")["episode"]
        if json.loads(next(log)) != dict(event="reset", **{k: active[k] for k in ("profile", "task", "seed")}):
            raise ValueError("Unfinished episode mismatch")
        if next(log, None) is not None or count+1 != active["resets"]:
            raise ValueError("Different numbers of episodes")
    if sorted(checkpoints) != [16384, 32768, 49152, 65536]:
        raise ValueError("Missing common snapshots")
    return dict(source=str(source), original_sha=previous["git_sha"], manifest=sha256(manifest),
                episodes=count, log=sha256(source / "train.jsonl"), identical=checkpoints)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    folder, out = run_dir(args.run), run_dir(args.out)
    manifest = folder / "manifest.json"
    cfg = read(manifest)["config"]["protocol"]
    if cfg != plan():
        raise ValueError("Requires a formal seven-arm run")
    result = provenance(dict(protocol=cfg, input=sha256(manifest), source=args.run), PACKAGES)
    out.mkdir()
    write_json(out / "manifest.json", result)
    audits = {}
    for label in drivers(cfg):
        audits[label] = compare_prefix(folder, label, cfg)
        print(label, audits[label]["episodes"], "matched", flush=True)
    result["audits"] = audits
    write_json(out / "manifest.json", result)
    print("Matched", sum(r["episodes"] for r in audits.values()), "episodes and",
          sum(len(r["identical"]) for r in audits.values()), "model/optimizer pairs")


if __name__ == "__main__":
    main()
