"""Read back full-budget checkpoints into SUMO without advancing the training budget."""
import argparse

import torch
from stable_baselines3 import PPO

from scripts.budget_learner import capture_rng, restore
from scripts.budget_store import point, read, verify
from scripts.replay_timeout_control import check
from scripts.repro_common import provenance, sha256, write_json
from scripts.train_budget import PACKAGES, fingerprint, run_dir
from weaving.budget import drivers, plan
from weaving.budget_env import BudgetTrainingEnv
from weaving.deployment import extract, load_actor


def check_driver(folder, cfg, label, step):
    path = point(folder, "models", label, step)
    meta = verify(path, label=label, step=step)
    state = read(path / "state.json")
    mode, width, seed = drivers(cfg)[label]
    env = BudgetTrainingEnv(folder, cfg, mode, seed, state["episode"]["resets"]-1)
    try:
        model = PPO.load(path / "ppo.zip", env=env, force_reset=False, device="cpu")
        restore(model, env, state)
        check(state["rng"], capture_rng(env))
        if model.num_timesteps != step or model.seed != seed:
            raise ValueError("Unexpected checkpoint metadata")
        check(extract(model).state_dict(), load_actor(path / "actor.pt", width).state_dict())
        optimizer = model.policy.optimizer.state_dict()["state"]
        if not optimizer or not all(torch.isfinite(v).all() for p in optimizer.values() for v in p.values()):
            raise ValueError("Missing or invalid optimizer")
        return dict(index_sha256=sha256(path / "done.json"), actor=meta["files"]["actor.pt"],
                    step=step, updates=state["updates"], resets=env.resets, partial=len(env.actions))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, default=262144)
    args = p.parse_args()
    folder, out = run_dir(args.run), run_dir(args.out)
    source = folder / "manifest.json"
    original = read(source)
    cfg = original["config"]["protocol"]
    if (cfg != plan(cfg["smoke"]) or args.step <= 0 or args.step % cfg["checkpoint_every"]
            or original["fingerprint"] != fingerprint(folder)):
        raise ValueError("Incompatible step or experiment")
    report = provenance(dict(run=args.run, step=args.step, manifest=sha256(source), protocol=cfg), PACKAGES)
    out.mkdir()
    write_json(out / "manifest.json", report)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {label: check_driver(folder, cfg, label, args.step) for label in drivers(cfg)}
    write_json(out / "manifest.json", dict(report, results=results))
    print("Verified", len(results), "checkpoints including",
          sum(r["partial"] > 0 for r in results.values()), "partial episodes")


if __name__ == "__main__":
    main()
