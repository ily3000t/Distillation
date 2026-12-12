"""Train the pinned three methods with one teacher action query per SUMO transition."""
import argparse
import hashlib
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, sha256, source, write_json
from weaving.demand import scenario
from weaving.distillation import distill_config, inputs, update_count
from weaving.protocol import fixed_config, training_stream


def worker(job):
    folder, checkout, cfg, method, seed, checkpoint, locked_actor = job
    sys.path.insert(0, str(checkout))
    import torch
    from sb3_distill import ProximalPolicyDistillation, TeacherDistill, StudentDistill
    from stable_baselines3 import PPO

    from scripts.train_weaving import TrainingEnv
    from weaving.deployment import extract
    from weaving.targets import CachedDistillation

    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    spec = cfg["distill"]
    opts = spec["methods"][method]
    name = f"{method}-{seed}"
    out = folder / name
    out.mkdir()
    teacher = PPO.load(checkpoint, device="cpu")
    teacher.policy.set_training_mode(False)
    teacher.policy.requires_grad_(False)
    frozen = {k: v.clone() for k, v in teacher.policy.state_dict().items()}
    exported = torch.load(locked_actor, map_location="cpu", weights_only=True)
    for k, tensor in extract(teacher).state_dict().items():
        if not torch.equal(tensor, exported[k]):
            raise ValueError("Full teacher and frozen deployment actor differ")

    base = opts.get("base", method)
    algorithm = (ProximalPolicyDistillation if base == "ppd" else
                 TeacherDistill if opts["driver"] == "teacher" else StudentDistill)
    adapter = CachedDistillation
    if "auxiliary" in cfg:
        from weaving.auxiliary_loss import AuxiliaryStudent
        adapter = AuxiliaryStudent

    class Learner(adapter, algorithm):
        pass

    options = dict(cfg["ppo"])
    if base != "ppd":
        options = {k: options[k] for k in ("learning_rate", "gamma", "gae_lambda", "vf_coef", "max_grad_norm")}
        options.update(n_steps=spec["distill_batch"], ent_coef=spec["pure_entropy"])
    width = cfg["widths"][method]
    files = {}
    start = time.monotonic()

    def progress(model):
        steps = model.num_timesteps
        if steps % cfg["checkpoint_every"] == 0:
            if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
                raise RuntimeError("Nonfinite student")
            path = out / f"actor-{steps}.pt"
            # Export only the student after its optimizer update. Do not perturb the sampling RNG.
            with torch.random.fork_rng(devices=[]):
                torch.save(extract(model).state_dict(), path)
            files[path.name] = sha256(path)
            print(name, steps, model.queries, model.optimizer_steps, flush=True)
        if steps % cfg["ppo"]["n_steps"] == 0:
            write_json(out / "progress.json", dict(steps=steps, queries=model.queries,
                       optimizer_steps=model.optimizer_steps, outcomes=env.counts,
                       seconds=round(time.monotonic() - start, 2), checkpoints=files))

    with (out / "train.jsonl").open("x", encoding="utf-8") as stream:
        env = TrainingEnv(folder, training_stream(cfg, seed), stream)
        try:
            student = Learner("MlpPolicy", env, device="cpu", seed=seed,
                              policy_kwargs=dict(net_arch=dict(pi=[width, width], vf=[width, width]),
                                                 activation_fn=torch.nn.Tanh), **options)
            initial = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in student.policy.parameters()))
            if base == "ppd":
                student.set_teacher(teacher, distill_lambda=spec["distill_lambda"], kl_mode=spec["kl_mode"])
            else:
                student.set_teacher(teacher)
            student.configure(base, opts, progress)
            student.learn(total_timesteps=cfg["total_steps"])
            if any(not torch.equal(tensor, frozen[k]) for k, tensor in teacher.policy.state_dict().items()):
                raise RuntimeError("Teacher was modified")
            if (student.queries != student.num_timesteps or student.num_timesteps != cfg["total_steps"]
                    or student.optimizer_steps != update_count(cfg, method)
                    or student.target_reads != student.optimizer_steps * spec["distill_batch"]
                    or len(files) != cfg["total_steps"] // cfg["checkpoint_every"]):
                raise RuntimeError("Distillation budget mismatch")
            extra = {}
            if "auxiliary" in cfg:
                counts = student.labels.stats
                queries = counts["rule_queries"]
                if (not 0 < queries <= counts["exit_steps"] or sum(counts["classes"]) != queries or
                        counts["label_reads"] != queries * (student.target_reads // student.num_timesteps)):
                    raise RuntimeError("Auxiliary label accounting mismatch")
                extra["auxiliary"] = counts
            return name, dict(steps=student.num_timesteps, policy_queries=student.queries,
                              value_queries=student.value_queries, target_reads=student.target_reads,
                              optimizer_steps=student.optimizer_steps, outcomes=env.counts,
                              simulator=env.simulator, checkpoints=files, initial_sha256=initial.hexdigest(),
                              teacher_sha256=sha256(checkpoint), teacher_unchanged=True, **extra)
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--auxiliary", action="store_true", help="Train the stage 4.2 supervision variants")
    args = parser.parse_args()
    if args.workers < 1 or Path(args.evaluated).name != args.evaluated:
        parser.error("Supply a capacity evaluation name and positive worker count")
    prev = ROOT / "runs" / "weaving" / args.evaluated
    if args.auxiliary:
        from weaving.auxiliary import auxiliary_config
        cfg = auxiliary_config(args.smoke)
    else:
        cfg = distill_config(args.smoke)
    weights, controls, prior = inputs(prev, cfg)
    spec = cfg["distill"]
    checkout = source(spec["upstream"])
    profiles = {p: asdict(scenario(p)) for p in sorted(set(cfg["train_profiles"]))}
    config = dict(stage="auxiliary-training" if args.auxiliary else "distill-training",
                  protocol=fixed_config(cfg), profiles=profiles,
                  evaluated=args.evaluated, evaluation_sha=prior["git_sha"], workers=args.workers,
                  selection_sha256=prior["selection_sha256"], decision_sha256=prior["decision_sha256"],
                  teacher_checkpoints={str(s): sha256(p) for s, p in weights.items()})
    folder, meta = prepare(args.run, config)
    meta["versions"].update({p: version(p) for p in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", meta)
    jobs = [(folder, checkout, cfg, method, seed, weights[seed], prev / f"{spec['teacher']}-{seed}" / "actor.pt")
            for method, seed in product(spec["methods"], cfg["training_seeds"])]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(worker, jobs))
    for seed in cfg["training_seeds"]:
        if len({results[f"{m}-{seed}"]["initial_sha256"] for m in spec["methods"]}) != 1:
            raise ValueError("Unpaired student initialization")
    if any(list(r["simulator"]) != prior["versions"]["simulator"] for r in results.values()):
        raise ValueError("Simulator version mismatch")
    meta["versions"]["simulator"] = prior["versions"]["simulator"]
    meta["results"] = results
    write_json(folder / "manifest.json", meta)
    print("Completed", folder)


if __name__ == "__main__":
    main()
