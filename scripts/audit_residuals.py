"""Recheck timeouts and SUMO teleports at the end of the 90 s observation window."""
import argparse
import json
import statistics
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from scripts.calibrate_weaving import prepare
from scripts.report_capacity import write_table
from scripts.repro_common import sha256, write_json
from scripts.weaving_replay import actor_metadata, controller, frozen_source
from weaving.audit import AuditEnv
from weaving.demand import DEMAND, Scenario
from weaving.distillation import read
from weaving.env import INTERVAL
from weaving.exit_diagnosis import motion
from weaving.observations import ACTIONS

WINDOW = 10


def classify(trace):
    """Describe samples immediately before termination. No inferred cause or route fault."""
    c = Counter()
    for slow, queued, acceleration in trace:
        c["slow"] += slow
        c["queued"] += queued
        c["braking"] += acceleration < 0
    n = len(trace)
    if n < 1:
        raise ValueError("Missing tail")
    if c["queued"] > n/2:
        return "queued"
    if c["slow"] > n/2:
        return "slow_brake" if c["braking"] > n/2 else "slow_other"
    return "moving"


def summary(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["profile"], r["task"], r["end"]].append(r)
    for (profile, task, end), rows in groups.items():
        c = Counter(r["tail"] for r in rows)
        yield dict(profile=profile, task=task, end=end, n=len(rows),
                   queued=c["queued"], moving=c["moving"], slow_brake=c["slow_brake"],
                   slow_other=c["slow_other"], entered=sum(r["entered"] for r in rows),
                   on_road=sum(r["on_road"] for r in rows),
                   median_progress_m=round(statistics.median(r["progress_m"] for r in rows), 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    original = read(args.audit / "manifest.json")
    cfg = original["config"]
    path = args.audit / "episodes.jsonl"
    if original["results"]["sha256"] != sha256(path):
        raise ValueError("Audit integrity check failed")
    with path.open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r.get("last") in ("timeout", "teleport")]
    if not rows:
        raise ValueError("No late cases")
    frozen = frozen_source(cfg["source"])
    if sha256(frozen[0] / "manifest.json") != cfg["source_manifest_sha256"]:
        raise ValueError("Changed selection")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    profiles = {r["profile"]: asdict(Scenario(**cfg["profiles"][r["profile"]])) for r in rows}
    out, m = prepare(args.run, dict(stage="audit-residuals", audit_sha=original["git_sha"],
                                   audit_manifest=sha256(args.audit / "manifest.json"), protocol=cfg,
                                   profiles=profiles, window_s=WINDOW))
    m["versions"]["torch"] = version("torch")
    for key in cfg["sensitivity"]:
        if key in profiles:
            if key in DEMAND["profiles"]:
                raise ValueError("Profile collision")
            DEMAND["profiles"][key] = profiles[key]
    env = AuditEnv(out, cfg)
    drivers, result = {}, []
    try:
        with torch.inference_mode():
            for r in rows:
                key = r["policy"]
                if key not in drivers:
                    spec = cfg["actors"][key]
                    verified = actor_metadata(frozen, spec["model"], spec["training_seed"])
                    if any(spec[k] != v for k, v in verified.items()):
                        raise ValueError("Changed driver")
                    drivers[key] = controller(frozen[0], verified)
                trace = deque(maxlen=int(WINDOW / INTERVAL))
                positions = deque(maxlen=trace.maxlen)

                def sample(x):
                    a = drivers[key](x)
                    trace.append((*motion(x, cfg["proxies"]), ACTIONS[a][0]))
                    positions.append(-float(x[3])*600)
                    return a

                replay = env.replay(sample, r["profile"], r["task"], r["seed"])
                if any(r[k] != v for k, v in replay.items()):
                    raise ValueError("Residual replay drift")
                result.append(dict(profile=r["profile"], task=r["task"], policy=key, seed=r["seed"],
                                   end=r["last"], tail=classify(trace), entered="lane" in r["events"],
                                   on_road="0" in r["events"], progress_m=positions[-1]-positions[0],
                                   samples=list(trace)))
        m["versions"]["simulator"] = env.sim.getVersion()
    finally:
        env.close()
        for key in cfg["sensitivity"].keys() & profiles.keys():
            del DEMAND["profiles"][key]
    write_json(out / "tails.json", result)
    table = list(summary(result))
    write_table(out / "residuals.csv", table)
    m["results"] = dict(n=len(result), table_sha256=sha256(out / "residuals.csv"))
    write_json(out / "manifest.json", m)
    print(table)


if __name__ == "__main__":
    main()
