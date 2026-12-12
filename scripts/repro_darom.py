"""Evaluate the released DAROM-GRU checkpoint with reproducible SUMO episodes."""
import argparse
import contextlib
import json
import os
import random
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from repro_common import ROOT, provenance, sha256, source, write_json


def evaluate_seed(cfg, checkout, folder, seed):
    sys.path.insert(0, str(checkout))
    os.environ.pop("LIBTRACI_AS_TRACI", None)
    os.environ.pop("LIBSUMO_AS_TRACI", None)
    if cfg["backend"] == "libsumo":
        os.environ["LIBSUMO_AS_TRACI"] = "quiet"
    import numpy as np
    import torch
    import traci
    from stable_baselines3 import SAC
    from src.merging import Merging
    from src.wrapper import DelayWrapper
    from src.safety_controller import safetyCheck

    if cfg["backend"] == "libsumo" and not traci.start.__module__.startswith("libsumo"):
        raise RuntimeError("libsumo import failed")
    torch.set_num_threads(cfg["threads_per_worker"])
    env = DelayWrapper(Merging(seed=seed, render_mode="none"), max_delay=cfg["max_delay"],
                       mode=cfg["mode"], delay_mode=cfg["delay_mode"])
    model = SAC.load(checkout / cfg["model"], env=env, device=cfg["device"])
    traffic = checkout / "sumo_files" / "mergingP.sumocfg"
    start = traci.start
    set_acceleration = traci.vehicle.setAcceleration

    def apply_acceleration(vehicle, acceleration, duration):
        # SWIG expects a Python float, while the released policy emits numpy.float32.
        return set_acceleration(vehicle, float(acceleration), duration)

    def start_episode(command):
        # The release uses an absolute Linux path and wall-clock randomness.
        cmd = list(command)
        cmd[cmd.index("-c") + 1] = str(traffic)
        cmd[cmd.index("--tripinfo-output") + 1] = str(folder / f"tripinfo-{seed}.xml")
        idx = cmd.index("--random")
        cmd[idx:idx + 1] = ["--seed", str(episode_seed)]
        if float(cmd[cmd.index("--step-length") + 1]) != cfg["time_step"]:
            raise ValueError("Unexpected SUMO step length")
        return start(cmd)

    rows = []
    with (folder / f"{seed}.jsonl").open("x", encoding="utf-8") as stream, \
         (folder / f"{seed}.log").open("x", encoding="utf-8") as logfile, \
         contextlib.redirect_stdout(logfile), patch.object(traci, "start", start_episode), \
         patch.object(traci.vehicle, "setAcceleration", apply_acceleration):
        for episode in range(cfg["episodes"]):
            episode_seed = seed * 10000 + episode
            random.seed(episode_seed)
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)
            try:
                obs, _ = env.reset()
                if episode == 0:
                    write_json(folder / f"simulator-{seed}.json", {
                        "backend": traci.getVersion(), "model_steps": int(model.num_timesteps),
                        "encoder": type(model.actor.features_extractor).__name__,
                    })
                speeds = []
                total = 0.0
                while True:
                    speeds.append(float(obs[2]))
                    action, _ = model.predict(obs, deterministic=cfg["deterministic"])
                    if cfg["safety_controller"]:
                        action, _ = safetyCheck(action, obs, True, cfg["mode"])
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
            finally:
                if traci.isLoaded():
                    env.close()
            acc = np.diff(speeds) / cfg["time_step"]
            jerk = np.diff(acc) / cfg["time_step"]
            row = {
                "episode": episode, "seed": episode_seed, "outcome": info["message"],
                "steps": len(speeds), "return": total, "velocity": float(np.mean(speeds)),
                "acceleration": float(np.mean(acc)), "jerk": float(np.mean(jerk)),
            }
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            rows.append(row)
    counts = Counter(row["outcome"] for row in rows)
    if set(counts) - {"Arrived", "Collision", "Max Steps", "Emergency Stopping"}:
        raise ValueError(f"Unrecognized outcome: {counts}")
    summary = {"seed": seed, "counts": counts}
    for metric in ("return", "velocity", "acceleration", "jerk"):
        summary[metric] = statistics.mean(row[metric] for row in rows)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--backend", choices=["libsumo", "traci"], default="libsumo")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/upstream/darom.json").read_text())
    cfg["backend"] = args.backend
    if args.smoke:
        cfg.update(seeds=[42], episodes=2)
    checkout = source(cfg)
    if sha256(checkout / cfg["model"]) != cfg["model_sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    routes = checkout / "sumo_files"
    route_hash = sha256(routes / "mergingP.rou.xml")
    if route_hash != sha256(routes / f"mergingP_{cfg['traffic']}.rou.xml"):
        raise ValueError("Default SUMO route does not match the selected traffic mode")
    manifest = provenance(cfg, ["torch", "stable-baselines3", "gymnasium", "numpy", "cloudpickle",
                                "libsumo", "traci", "sumolib", "eclipse-sumo"])
    manifest.update(route_sha256=route_hash, sumo_home=os.environ["SUMO_HOME"],
                    episode_seeds="seed * 10000 + zero-based episode index")
    directory = ROOT / "runs/darom" / args.run
    directory.mkdir(parents=True)
    write_json(directory / "manifest.json", manifest)
    with ProcessPoolExecutor(max_workers=len(cfg["seeds"])) as workers:
        jobs = [workers.submit(evaluate_seed, cfg, checkout, directory, s) for s in cfg["seeds"]]
        results = [job.result() for job in jobs]
    write_json(directory / "summary.json", results)
    print(results)


if __name__ == "__main__":
    main()
