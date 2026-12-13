"""Watch committed PPO checkpoints in a separate process. No access to the learner's RNG."""
import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from scripts.budget_store import completed, lines, point, publish, read, verify
from scripts.report_weaving import START_FIELDS
from scripts.repro_common import write_json
from scripts.train_budget import check_target, exclusive, invocation, run_dir, source_hash
from weaving.budget import drivers, grid, metrics
from weaving.budget_env import BudgetEnv
from weaving.deployment import greedy, load_actor
from weaving.env import ApproachFailure


def panel_data(cfg, step, rows):
    keys = [(r["panel"], r["profile"], r["task"], r["seed"]) for r in rows]
    if keys != list(grid(cfg, step)):
        raise ValueError("Incomplete or duplicated validation panel")
    stats, signatures = {}, {}
    for panel in sorted({k[0] for k in keys}):
        cohort = [r for r in rows if r["panel"] == panel]
        fields = ("profile", "task", "seed", "start_hash", *START_FIELDS)
        starts = [[r.get(k) for k in fields] for r in cohort]
        data = json.dumps(starts, sort_keys=True, allow_nan=False).encode()
        signatures[panel] = hashlib.sha256(data).hexdigest()
        for profile, task in product(cfg["profiles"], cfg["tasks"]):
            group = [r for r in cohort if r["profile"] == profile and r["task"] == task]
            stats[f"{panel}/{profile}/{task}"] = metrics(group)
    return stats, signatures


def match(signatures, current):
    for panel, digest in current.items():
        if signatures.setdefault(panel, digest) != digest:
            raise ValueError(f"Different start conditions in {panel}")


@torch.inference_mode()
def validate(folder, cfg, label, step):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mode, width, _ = drivers(cfg)[label]
    source = point(folder, "models", label, step)
    dest = point(folder, "validation", label, step)
    actor_hash = verify(source, label=label, step=step)["files"]["actor.pt"]
    actor = load_actor(source / "actor.pt", width)
    env = BudgetEnv(folder, mode)
    rows = []
    try:
        for panel, profile, task, seed in grid(cfg, step):
            base = dict(panel=panel, profile=profile, task=task, seed=seed)
            try:
                obs, _ = env.reset(seed=seed, options=dict(profile=profile, task=task))
            except ApproachFailure as exc:
                rows.append(dict(base, outcome="not_started", reason=str(exc)))
                continue
            while True:
                obs, _, term, trunc, info = env.step(greedy(actor, obs))
                if term or trunc:
                    rows.append({**info["result"], **base})
                    break
    finally:
        env.close()
    stats, signatures = panel_data(cfg, step, rows)
    with publish(dest, label=label, step=step, actor=actor_hash, starts=signatures) as tmp:
        lines(tmp / "episodes.jsonl", rows)
        write_json(tmp / "metrics.json", stats)
    print("validated", label, step, len(rows), flush=True)


def log_metrics(writer, kind, dest, step):
    for group, values in read(dest / "metrics.json").items():
        for key, value in values.items():
            writer.add_scalar(f"{kind}/{group}/{key}", value, step)
    if kind == "models":
        for line in (dest / "updates.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            position = row.pop("step")
            for key, value in row.items():
                writer.add_scalar(f"ppo/{key}", value, position)
    writer.flush()


def publish_status(folder, status):
    # A concurrent Windows reader can temporarily deny replace access.
    for retry in range(8):
        try:
            write_json(folder / "status.json", status)
            return
        except PermissionError:
            if retry == 7:
                raise
            time.sleep(.04 * 2**retry)


def monitor(folder, cfg, until, workers, watch):
    every = cfg["checkpoint_every"]
    labels = drivers(cfg)
    train_pos = dict.fromkeys(labels, 0)
    val_pos = dict.fromkeys(labels, 0)
    signatures, jobs, actors = {}, {}, {}
    count = 0
    last_change = time.monotonic()
    with ExitStack() as stack:
        writers = {k: stack.enter_context(SummaryWriter(str(folder / "tb" / k), purge_step=0))
                   for k in labels}
        pool = stack.enter_context(ProcessPoolExecutor(min(len(labels), workers),
                                   mp_context=multiprocessing.get_context("spawn")))
        for label in labels:
            models = completed(folder, "models", label, every)
            done = completed(folder, "validation", label, every)
            if len(done) > len(models) or (models and models[-1] > until):
                raise ValueError("Inconsistent target or orphaned validation")
        while True:
            changed = False
            for label in sorted(labels, key=val_pos.get):
                if label in jobs and jobs[label].done():
                    jobs.pop(label).result()
                while train_pos[label] < until:
                    step = train_pos[label] + every
                    dest = point(folder, "models", label, step)
                    if not dest.is_dir():
                        break
                    actors[label, step] = verify(dest, label=label, step=step)["files"]["actor.pt"]
                    log_metrics(writers[label], "models", dest, step)
                    train_pos[label] = step
                    changed = True
                while label not in jobs and val_pos[label] < train_pos[label]:
                    step = val_pos[label] + every
                    dest = point(folder, "validation", label, step)
                    if not dest.is_dir():
                        jobs[label] = pool.submit(validate, folder, cfg, label, step)
                        break
                    meta = verify(dest, label=label, step=step, actor=actors[label, step])
                    match(signatures, meta["starts"])
                    log_metrics(writers[label], "validation", dest, step)
                    count += len(list(grid(cfg, step)))
                    val_pos[label] = step
                    changed = True
            if changed:
                last_change = time.monotonic()
            if changed or not jobs:
                status = dict(utc=datetime.now(timezone.utc).isoformat(), target=until, trained=train_pos,
                              validated=val_pos, attempts=count, paired_through=min(val_pos.values()),
                              signatures=signatures, complete=min(val_pos.values()) == until)
                publish_status(folder, status)
            if not jobs and (not watch or min(val_pos.values()) == until):
                return
            if time.monotonic() - last_change > 3600:
                raise TimeoutError("No committed training or validation progress for one hour")
            time.sleep(0.4 if cfg["smoke"] else 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--until", type=int)
    p.add_argument("--watch", action="store_true", help="Wait for all drivers to reach the target")
    args = p.parse_args()
    if args.workers <= 0:
        p.error("workers must be positive")
    folder = run_dir(args.run)
    with exclusive(folder, "validation"):
        cfg = invocation(folder, "validation", args)
        source = folder / "validator.json"
        code = {p: source_hash(Path(__file__).with_name(p))
                for p in ("validate_budget.py", "report_weaving.py")}
        if source.exists() and read(source) != code:
            raise ValueError("Validator source changed")
        write_json(source, code)
        monitor(folder, cfg, check_target(cfg, args.until), args.workers, args.watch)
        print("Validation synchronized", folder, flush=True)


if __name__ == "__main__":
    main()
