"""Phase 4.3.4: new directories only. Archived training and validation code stays frozen."""
import argparse
import hashlib
import multiprocessing
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone

import torch

from scripts.budget_learner import train
from scripts.budget_store import completed, point, read, verify
from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, provenance, sha256, write_json
from scripts.train_budget import PACKAGES, check_target, exclusive, fingerprint, run_dir, source_hash
from scripts.validate_budget import monitor
from scripts.verify_budget import check_driver
from weaving.budget import drivers, plan
from weaving.demand import scenario
from weaving.formal import SPEC, formal_plan, learner_plan

EXTRA = ("scripts/formal_ppo.py", "weaving/formal.py", "configs/weaving/formal.json",
         "scripts/validate_budget.py", "scripts/report_weaving.py", "scripts/verify_budget.py")


def network_hashes(folder):
    # netconvert stamps comments with the date and absolute input paths.
    return {p.parent.name: hashlib.sha256(ET.tostring(ET.parse(p).getroot())).hexdigest()
            for p in folder.glob("*/road.net.xml")}


def check_reference(folder):
    old = read(folder / "manifest.json")
    if (old["config"]["stage"] != "ppo-budget" or old["config"]["protocol"] != plan()
            or old["fingerprint"] != fingerprint(folder)
            or read(folder / "validator.json") != {
                p: source_hash(ROOT / "scripts" / p) for p in ("validate_budget.py", "report_weaving.py")}):
        raise ValueError("Archived experiment does not match the frozen budget runner")
    status = read(folder / "status.json")
    if not status["complete"] or status["paired_through"] < SPEC["primary_step"]:
        raise ValueError("Incomplete reference panel")
    return old


def identity(folder, cfg):
    extra = {p: source_hash(ROOT / p) for p in EXTRA}
    data = dict(fingerprint=fingerprint(folder), sources=extra, networks=network_hashes(folder))
    if cfg["supplement"] and not cfg["smoke"]:
        ref = run_dir(SPEC["reference"])
        check_reference(ref)
        if data["networks"] != network_hashes(ref):
            raise ValueError("Different road network")
        data["reference"] = sha256(ref / "manifest.json")
    return data


def validate_manifest(folder):
    saved = read(folder / "manifest.json")
    cfg = saved["config"]["protocol"]
    if (saved["config"]["stage"] != "formal-ppo"
            or cfg != formal_plan(cfg["smoke"], cfg["supplement"])
            or saved["identity"] != identity(folder, cfg)):
        raise ValueError("Formal experiment fingerprint mismatch")
    return cfg


def initialize(args):
    cfg = formal_plan(args.smoke, args.supplement)
    until = check_target(cfg, args.until)
    profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"]+cfg["profiles"]))}
    folder, manifest = prepare(args.run, dict(stage="formal-ppo", protocol=cfg, profiles=profiles,
                                              workers=args.workers, until=until, specification=SPEC))
    manifest["identity"] = identity(folder, cfg)
    fp = manifest["identity"]["fingerprint"]
    manifest["versions"].update(fp["versions"], simulator=fp["simulator"])
    write_json(folder / "manifest.json", manifest)


def fit(folder, cfg, until, workers):
    progress = {}
    for label in drivers(cfg):
        steps = completed(folder, "models", label, cfg["checkpoint_every"])
        for step in steps:
            verify(point(folder, "models", label, step), label=label, step=step)
        progress[label] = steps[-1] if steps else 0
        if progress[label] > until:
            raise ValueError("Cannot roll back")
    pending = [k for k, n in progress.items() if n < until]
    print("Training", folder.name, "target", until, "pending", len(pending), flush=True)
    if pending:
        with ProcessPoolExecutor(min(workers, len(pending)), mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {}
            for label in pending:
                seed = drivers(cfg)[label][2]
                jobs[pool.submit(train, folder, learner_plan(cfg, seed), label, until)] = label
            for job in as_completed(jobs):
                progress[jobs[job]] = job.result()
    write_json(folder / f"trained-{until}.json", progress)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["train", "validate", "verify"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--until", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--supplement", action="store_true", help="Only missing widths 32, 64 and 256")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.watch and args.operation != "validate":
        parser.error("Invalid worker count or watch operation")
    if args.operation != "train" and (args.resume or args.smoke or args.supplement):
        parser.error("Validation and verification infer the protocol from the training manifest")
    folder = run_dir(args.run)
    if args.operation == "train" and not args.resume:
        initialize(args)
    with exclusive(folder, args.operation):
        cfg = validate_manifest(folder)
        if args.operation == "train" and cfg != formal_plan(args.smoke, args.supplement):
            raise ValueError("Repeat the same training flags on resume")
        until = check_target(cfg, args.until)
        source = folder / "manifest.json"
        record = provenance(dict(args=vars(args), original=sha256(source)), PACKAGES)
        if any(record[k] != read(source)[k] for k in ("platform", "python")):
            raise ValueError("Platform changed")
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = folder / f"{args.operation}-{name}.json"
        write_json(log, record)
        if args.operation == "train":
            fit(folder, cfg, until, args.workers)
        elif args.operation == "validate":
            monitor(folder, cfg, until, args.workers, args.watch)
        else:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            record["results"] = {k: check_driver(folder, learner_plan(cfg, seed), k, until)
                                 for k, (_, _, seed) in drivers(cfg).items()}
            write_json(log, record)
        print("Completed", args.operation, folder, until, flush=True)


if __name__ == "__main__":
    main()
