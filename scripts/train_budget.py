"""Train a fresh continuous sweep or continue every arm from its last complete update."""
import argparse
import hashlib
import multiprocessing
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version

import libsumo as sim

from scripts.budget_learner import train
from scripts.budget_store import completed, point, read, verify
from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, provenance, sha256, write_json
from weaving.budget import drivers, plan
from weaving.demand import scenario

ROOT_RUNS = ROOT / "runs" / "weaving"
PACKAGES = ("numpy", "gymnasium", "libsumo", "traci", "sumolib", "torch", "stable-baselines3",
            "cloudpickle", "tensorboard", "protobuf")
SOURCES = ("weaving/budget.py", "weaving/budget_env.py", "weaving/audit.py", "weaving/env.py",
           "weaving/observations.py", "weaving/network.py", "weaving/demand.py", "weaving/protocol.py",
           "weaving/deployment.py", "scripts/budget_learner.py", "scripts/budget_store.py",
           "scripts/train_budget.py", "scripts/calibrate_weaving.py", "scripts/repro_common.py",
           "configs/weaving/audit.json", "configs/weaving/road.json", "configs/weaving/control.json",
           "configs/weaving/demand.json", "configs/weaving/budget.json", "configs/weaving/ppo.json")


@contextmanager
def exclusive(folder, purpose):
    # The OS releases this lock even if the process is killed.
    with (folder / (purpose + ".lock")).open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_dir(name):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Invalid run name")
    return ROOT_RUNS / name


def source_hash(path):
    # A Windows merge can check out the same Git blob with CRLF.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint(folder):
    return dict(code={p: source_hash(ROOT / p) for p in SOURCES},
                networks={p.parent.name: sha256(p) for p in folder.glob("*/road.net.xml")},
                simulator=list(sim.getVersion()), versions={p: version(p) for p in PACKAGES},
                netconvert=subprocess.check_output(["netconvert", "--version"], text=True).splitlines()[0])


def invocation(folder, purpose, args):
    original = read(folder / "manifest.json")
    cfg = original["config"]["protocol"]
    record = provenance(dict(args=vars(args), original=sha256(folder / "manifest.json")), PACKAGES)
    if (original["config"]["stage"] != "ppo-budget" or cfg != plan(cfg["smoke"])
            or original["python"] != record["python"] or original["platform"] != record["platform"]
            or original["fingerprint"] != fingerprint(folder)):
        raise ValueError("Training code, plan, SUMO networks or environment changed")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    write_json(folder / f"{purpose}-{name}.json", record)
    return cfg


def check_target(cfg, until):
    if until is None:
        return cfg["total_steps"]
    if until <= 0 or until % cfg["checkpoint_every"]:
        raise ValueError("Choose a positive multiple of checkpoint_every")
    return until


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--until", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("workers must be positive")
    folder = run_dir(args.run)
    if not args.resume:
        cfg = plan(args.smoke)
        check_target(cfg, args.until)
        profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"] + cfg["profiles"]))}
        folder, manifest = prepare(args.run, dict(stage="ppo-budget", protocol=cfg, profiles=profiles,
                                                  workers=args.workers, until=check_target(cfg, args.until)))
        manifest["fingerprint"] = fingerprint(folder)
        manifest["versions"].update(manifest["fingerprint"]["versions"], simulator=list(sim.getVersion()))
        write_json(folder / "manifest.json", manifest)
    with exclusive(folder, "training"):
        cfg = invocation(folder, "training", args)
        if cfg["smoke"] != args.smoke:
            raise ValueError("Mismatch in smoke and full runs")
        until = check_target(cfg, args.until)
        labels = drivers(cfg)
        progress = {}
        for label in labels:
            steps = completed(folder, "models", label, cfg["checkpoint_every"])
            for step in steps:
                verify(point(folder, "models", label, step), label=label, step=step)
            progress[label] = steps[-1] if steps else 0
            if progress[label] > until:
                raise ValueError("Cannot roll a driver back")
        pending = [k for k in labels if progress[k] < until]
        print("Started", folder.name, "target", until, "pending", len(pending), flush=True)
        if pending:
            with ProcessPoolExecutor(min(args.workers, len(pending)),
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = {pool.submit(train, folder, cfg, label, until): label for label in pending}
                for future in as_completed(jobs):
                    progress[jobs[future]] = future.result()
        write_json(folder / f"trained-{until}.json", progress)
        print("Completed", folder, until, flush=True)


if __name__ == "__main__":
    main()
