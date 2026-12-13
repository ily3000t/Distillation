"""Reproduce the frozen 4.2 pilot, continue timeouts and run controlled demand probes."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import product

from scripts.calibrate_weaving import prepare
from scripts.report_weaving import START_FIELDS
from scripts.repro_common import sha256, write_json
from scripts.weaving_replay import actor_metadata, controller, frozen_source
from weaving.audit import AuditEnv
from weaving.demand import DEMAND, scenario
from weaving.distillation import read
from weaving.env import ApproachFailure
from weaving.network import CONFIG


def cases(cfg):
    for profile in cfg["profiles"]:
        full = profile in cfg["pilot_profiles"]
        tasks = "B" if profile in cfg["sensitivity"] else "AB"
        for key, actor in cfg["actors"].items():
            if full or actor["model"] in cfg["extra_drivers"]:
                yield from product([profile], tasks, [key], cfg["seeds"])


def worker(job):
    import torch
    folder, source, cfg, profile, task, key, seeds = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Spawned process only. Append diagnostic names without replacing any training profile.
    if profile in cfg["sensitivity"]:
        if DEMAND["profiles"].setdefault(profile, cfg["profiles"][profile]) != cfg["profiles"][profile]:
            raise ValueError("Scenario name collision")
    env = AuditEnv(folder, cfg)
    drive = controller(source, cfg["actors"][key])
    batch = []
    try:
        with torch.inference_mode():
            for seed in seeds:
                try:
                    r = env.replay(drive, profile, task, seed)
                except ApproachFailure as exc:
                    r = dict(original=dict(outcome="not_started", reason=str(exc)))
                if list(env.sim.getVersion()) != cfg["simulator"]:
                    raise ValueError("Simulator drift")
                batch.append(dict(profile=profile, task=task, policy=key, seed=seed, **r))
    finally:
        env.close()
    return batch


def check_row(row, reference, starts):
    key = tuple(row[k] for k in ("profile", "task", "policy", "seed"))
    r = row["original"]
    if key in reference:
        old = reference[key]
        for k, v in r.items():
            if old[k] != v:
                raise ValueError(f"Changed 45 s result {key}: {k} {v} != {old[k]}")
    start = key[0], key[1], key[3]
    signature = tuple(r.get(k) for k in (*START_FIELDS, "start_hash", "reason"))
    if starts.setdefault(start, signature) != signature:
        raise ValueError(f"Unpaired start {start}")
    return key


def main():
    from scripts.report_auxiliary import checked
    from scripts.report_ppo import audit_pilot

    p = argparse.ArgumentParser()
    p.add_argument("--evaluated", default="aux-eval-v1")
    p.add_argument("--run", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive worker count required")
    source = frozen_source(args.evaluated)
    folder, meta, selection, = source
    checked(folder, None)
    pilot, _ = audit_pilot(folder, meta, dict({k: v["selected"]["step"] for k, v in selection.items()}, gap=None))
    reference = {(r["profile"], r["task"], r["policy"], r["seed"]): r for r in pilot}
    original = meta["config"]["protocol"]
    cfg = read(CONFIG / "audit.json")
    seeds = cfg["smoke_seeds"] if args.smoke else original["pilot"]["seeds"]
    if not set(seeds) <= set(range(30300, 30400)) or cfg["pilot_profiles"] != original["pilot"]["profiles"]:
        raise ValueError("Use the stage 4.2 pilot partition only")
    profiles = {k: asdict(scenario(k)) for k in cfg["pilot_profiles"] + cfg["additional_profiles"]}
    profiles.update({k: asdict(replace(scenario("extreme"), **v)) for k, v in cfg["sensitivity"].items()})
    actors = {k: dict(model=v["name"], **actor_metadata(source, v["name"], v["training_seed"]))
              for k, v in selection.items() if not args.smoke or k in ("ppd-11", "ppd-33", "ppd_accel-11")}
    actors["gap"] = dict(model="gap", **actor_metadata(source, "gap", None))
    cfg.update(stage="weaving-audit", source=folder.name, source_sha=meta["git_sha"],
               source_manifest_sha256=sha256(folder / "manifest.json"), seeds=seeds,
               profiles=profiles, actors=actors, smoke=args.smoke, workers=args.workers, threads=1,
               proxies=read(CONFIG / "exit_diagnosis.json"), simulator=meta["versions"]["simulator"])
    grid = list(cases(cfg))
    remaining = set(grid)
    expected = {k for k in remaining if k[0] in cfg["pilot_profiles"]}
    if len(grid) != len(remaining) or not expected <= reference.keys() or (not args.smoke and expected != reference.keys()):
        raise ValueError("Mismatched pilot coverage")
    out, manifest = prepare(args.run, cfg)
    for name in ("torch", "stable-baselines3"):
        manifest["versions"][name] = version(name)
    for k, v in manifest["versions"].items():
        if meta["versions"][k] != v:
            raise ValueError(f"Version drift in {k}")
    write_json(out / "manifest.json", manifest)
    jobs = [(out, folder, cfg, *group, seeds[i:i+10])
            for group in dict.fromkeys(k[:3] for k in grid) for i in range(0, len(seeds), 10)]
    starts = {}
    target = out / "episodes.jsonl"
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, \
            target.open("x", encoding="utf-8") as stream:
        for batch in pool.map(worker, jobs):
            for row in batch:
                remaining.remove(check_row(row, reference, starts))
                print(json.dumps(row, allow_nan=False), file=stream)
            stream.flush()
            if len(remaining) % 500 == 0:
                print("remaining", len(remaining), flush=True)
    if remaining:
        raise RuntimeError("Missing cases")
    manifest["versions"]["simulator"] = cfg["simulator"]
    manifest["results"] = dict(attempted=len(grid), verified=len(expected), sha256=sha256(target))
    write_json(out / "manifest.json", manifest)
    print(out, manifest["results"])


if __name__ == "__main__":
    main()
