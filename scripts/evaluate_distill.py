"""Select students on the same validation grid as PPO, then rerun all frozen actors on new traffic."""
import argparse
import multiprocessing
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.evaluate_capacity import REFERENCES, evaluate_policy
from scripts.report_ppo import audit, read_rows
from scripts.repro_common import ROOT, sha256, write_json
from weaving.capacity import candidates
from weaving.demand import scenario
from weaving.distillation import distill_config, inputs, read, update_count
from weaving.protocol import fixed_config


def check_budget(row, cfg, method, teacher_sha):
    expected = update_count(cfg, method)
    if (row["steps"] != cfg["total_steps"] or row["policy_queries"] != row["steps"] or
            row["optimizer_steps"] != expected or not row["teacher_unchanged"] or
            row["target_reads"] != expected * cfg["distill"]["distill_batch"] or
            row["teacher_sha256"] != teacher_sha):
        raise ValueError(f"Wrong teacher or budget for {method}")


def training(trained, *, auxiliary=False):
    meta = read(trained / "manifest.json")
    c = meta["config"]
    stage = "auxiliary-training" if auxiliary else "distill-training"
    if c["stage"] != stage or "results" not in meta:
        raise ValueError("Incomplete distillation training")
    if auxiliary:
        from weaving.auxiliary import auxiliary_config
        cfg = auxiliary_config(c["protocol"]["smoke"])
    else:
        cfg = distill_config(c["protocol"]["smoke"])
    prev = trained.parent / c["evaluated"]
    weights, controls, prior = inputs(prev, cfg)
    if (fixed_config(cfg) != c["protocol"] or c["evaluation_sha"] != prior["git_sha"] or
            any(c[k] != prior["config"][k] for k in ("road", "demand", "control", "actions")) or
            any(c[k] != prior[k] for k in ("selection_sha256", "decision_sha256"))):
        raise ValueError("Training protocol or teacher selection changed")
    for seed, weight in weights.items():
        teacher_sha = sha256(weight)
        if c["teacher_checkpoints"][str(seed)] != teacher_sha:
            raise ValueError("Teacher mismatch")
        initial = set()
        for method in cfg["distill"]["methods"]:
            label = f"{method}-{seed}"
            row = meta["results"][label]
            check_budget(row, cfg, method, teacher_sha)
            initial.add(row["initial_sha256"])
            for step in candidates(cfg, method):
                path = trained / label / f"actor-{step}.pt"
                if sha256(path) != row["checkpoints"][path.name]:
                    raise ValueError(f"Modified actor: {path}")
        if len(initial) != 1:
            raise ValueError("Different initial student weights")
    return meta, cfg, prev, controls


def select(job):
    import torch
    from scripts.evaluate_weaving import panel, rank
    from weaving.deployment import load_actor

    folder, trained, cfg, name, seed = job
    torch.set_num_threads(cfg["threads"])
    label = f"{name}-{seed}"
    out = folder / label
    out.mkdir()
    scores = []
    with (out / "validation.jsonl").open("x", encoding="utf-8") as stream:
        for step in candidates(cfg, name):
            actor = load_actor(trained / label / f"actor-{step}.pt", cfg["widths"][name])
            scores.append(panel(folder, cfg, "validation", label, actor, step, stream))
    best = max(scores, key=rank)
    path = trained / label / f"actor-{best['step']}.pt"
    target = out / "actor.pt"
    shutil.copyfile(path, target)
    entry = dict(name=name, training_seed=seed, scores=scores, selected=best,
                 checkpoint_sha256=sha256(path), actor_sha256=sha256(target),
                 actor_bytes=target.stat().st_size, parameters=sum(p.numel() for p in actor.parameters()))
    print("Selected", label, best["step"], best["success"], "/", best["n"], flush=True)
    return label, entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if Path(args.trained).name != args.trained or args.workers < 1:
        parser.error("Supply a completed training run name and positive worker count")
    trained = ROOT / "runs" / "weaving" / args.trained
    meta, cfg, prev, controls = training(trained)
    config = dict(stage="distill-evaluation", trained=args.trained, training_sha=meta["git_sha"],
                  training_manifest_sha256=sha256(trained / "manifest.json"),
                  controls=prev.name, controls_sha256=meta["config"]["selection_sha256"],
                  profiles={p: asdict(scenario(p)) for p in cfg["pilot"]["profiles"]},
                  protocol=fixed_config(cfg), workers=args.workers, references=REFERENCES, inference="greedy")
    folder, manifest = prepare(args.run, config)
    manifest["versions"].update({p: version(p) for p in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", manifest)
    for label in controls:
        (folder / label).mkdir()
        shutil.copyfile(prev / label / "actor.pt", folder / label / "actor.pt")
        if not cfg["smoke"]:
            shutil.copyfile(prev / label / "validation.jsonl", folder / label / "validation.jsonl")
    jobs = [(folder, trained, cfg, name, seed)
            for name, seed in product(cfg["distill"]["methods"], cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        students = dict(pool.map(select, jobs))
        selected = {**controls, **students}
        # Smoke panels use disjoint seeds. Their frozen controls retain the original full selection.
        checked = students if cfg["smoke"] else selected
        expected = [(k, s) for k, r in checked.items() for s in candidates(cfg, r["name"])]
        rows = [r for k in checked for r in read_rows(folder / k / "validation.jsonl")]
        audit(rows, config["protocol"], "validation", expected)
        write_json(folder / "selection.json", selected)
        manifest["selection_sha256"] = sha256(folder / "selection.json")
        write_json(folder / "manifest.json", manifest)
        pilots = [(folder, cfg, k, selected.get(k)) for k in [*selected, *REFERENCES]]
        results = dict(pool.map(evaluate_policy, pilots))
    if any(list(row["simulator"]) != meta["versions"]["simulator"] for row in results.values()):
        raise ValueError("Simulator version changed")
    manifest["versions"]["simulator"] = meta["versions"]["simulator"]
    manifest["results"] = results
    write_json(folder / "manifest.json", manifest)
    print("Completed", folder)


if __name__ == "__main__":
    main()
