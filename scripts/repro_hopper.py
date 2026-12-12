"""Run the Hopper-v4 small-network subset of Spigler (TMLR 2025)."""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from repro_common import ROOT, provenance, sha256, source, write_json


def run_seed(cfg, checkout, directory, seed, teacher_run, students):
    sys.path.insert(0, str(checkout))
    import numpy as np
    import torch
    from sb3_distill import ProximalPolicyDistillation, StudentDistill, TeacherDistill
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(cfg["threads_per_worker"])
    folder = directory / str(seed)
    folder.mkdir()
    evaluation = VecNormalize(make_vec_env(cfg["env"], n_envs=5), training=False, norm_reward=False)

    def evaluate(model, env, episodes):
        evaluation.obs_rms = copy.deepcopy(env.obs_rms)
        evaluation.seed(seed + cfg["eval_seed_offset"])
        returns, _ = evaluate_policy(model, evaluation, n_eval_episodes=episodes,
                                     deterministic=True, return_episode_rewards=True)
        return [float(value) for value in returns]

    class Progress(BaseCallback):
        def _on_training_start(self):
            self.next_log = 0
            self.next_eval = budget / 5
            self.start = time.monotonic()

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            steps = self.num_timesteps
            if steps < self.next_log:
                return
            record = {"steps": steps, "seconds": round(time.monotonic() - self.start, 2)}
            if steps >= self.next_eval:
                # TeacherDistill temporarily swaps model.policy during collect_rollouts.
                policy = self.model.student_policy if method == "td" else self.model.policy
                scores = evaluate(policy, self.training_env, cfg["curve_episodes"])
                record["eval_return"] = float(np.mean(scores))
                self.next_eval += budget / 5
            with (folder / f"{method}.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(record), file=log)
            self.next_log += max(1, budget // 100)

    methods = {"teacher": PPO, "td": TeacherDistill, "sd": StudentDistill,
               "ppd": ProximalPolicyDistillation}
    if teacher_run:
        shared = teacher_run / str(seed)
        teacher = PPO.load(shared / "teacher.zip", device=cfg["device"])
        teacher.policy.requires_grad_(False)
        stats = VecNormalize.load(shared / "normalize.pkl", make_vec_env(cfg["env"], n_envs=1))
        teacher_stats = (stats.obs_rms, stats.ret_rms)
        stats.close()
    results = {}
    for method in (students if teacher_run else ["teacher", *students]):
        algorithm = methods[method]
        spec = cfg["teacher" if method == "teacher" else "student"]
        budget = spec["steps"]
        raw_env = make_vec_env(cfg["env"], n_envs=cfg["n_envs"], seed=seed)
        env = VecNormalize(raw_env, gamma=cfg["gamma"], **cfg["normalization"])
        if method != "teacher":
            env.obs_rms = copy.deepcopy(teacher_stats[0])
            env.ret_rms = copy.deepcopy(teacher_stats[1])
            env.training = False
        rollout = cfg["ppd"]["rollout"] if method == "ppd" else spec["rollout"]
        options = cfg["ppo"] if method in ("teacher", "ppd") else {}
        model = algorithm(
            "MlpPolicy", env, seed=seed, device=cfg["device"],
            policy_kwargs={"net_arch": spec["layers"], "activation_fn": torch.nn.ReLU},
            learning_rate=cfg["learning_rate"], gamma=cfg["gamma"],
            gae_lambda=cfg["gae_lambda"], n_steps=rollout, ent_coef=spec["entropy"], **options,
        )
        if method == "ppd":
            model.set_teacher(teacher, distill_lambda=cfg["ppd"]["distill_lambda"],
                              kl_mode=cfg["ppd"]["kl_mode"])
        elif method != "teacher":
            model.set_teacher(teacher)
        start = time.monotonic()
        model.learn(total_timesteps=budget, callback=Progress())
        if method == "teacher":
            teacher = model
            teacher.policy.requires_grad_(False)
            teacher_stats = (env.obs_rms, env.ret_rms)
            env.save(str(folder / "normalize.pkl"))
        model.save(folder / method, exclude=["student_policy"])
        scores = evaluate(model, env, cfg["eval_episodes"])
        actor = model.policy.mlp_extractor.policy_net
        results[method] = {
            "steps": model.num_timesteps, "seed": seed, "eval_seed": seed + cfg["eval_seed_offset"],
            "actor_params": sum(p.numel() for module in (actor, model.policy.action_net)
                                for p in module.parameters()),
            "mean": float(np.mean(scores)), "returns": scores,
            "seconds": round(time.monotonic() - start, 2),
        }
        write_json(folder / "metrics.json", results)
        print(seed, method, results[method]["mean"], flush=True)
        env.close()
    evaluation.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--teacher-run", help="Reuse saved teachers from a matching Hopper run")
    parser.add_argument("--students", nargs="+", choices=["td", "sd", "ppd"],
                        default=["td", "sd", "ppd"])
    parser.add_argument("--run", required=True, help="New directory name below runs/hopper")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/upstream/hopper.json").read_text())
    if args.smoke:
        cfg.update(seeds=[100], eval_episodes=5)
        cfg["teacher"]["steps"] = 9216
        cfg["student"]["steps"] = 2304
    checkout = source(cfg)
    manifest = provenance(cfg, ["torch", "gymnasium", "stable-baselines3", "numpy",
                                "mujoco", "imageio", "cloudpickle"])
    teacher_run = None
    if args.teacher_run:
        teacher_run = ROOT / "runs/hopper" / args.teacher_run
        prior = json.loads((teacher_run / "manifest.json").read_text())
        if prior["config"] != cfg:
            raise ValueError("Teacher configuration mismatch")
        manifest["teacher_sha"] = prior["git_sha"]
        manifest["input_sha256"] = {
            f"{seed}/{name}": sha256(teacher_run / str(seed) / name)
            for seed in cfg["seeds"] for name in ("teacher.zip", "normalize.pkl")
        }
    manifest["students"] = args.students
    directory = ROOT / "runs/hopper" / args.run
    directory.mkdir(parents=True)
    write_json(directory / "manifest.json", manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_seed, cfg, checkout, directory, seed, teacher_run, args.students)
                   for seed in cfg["seeds"]]
        results = [job.result() for job in futures]
    means = {name: sum(r[name]["mean"] for r in results) / len(results) for name in results[0]}
    write_json(directory / "means.json", means)
    print(means)


if __name__ == "__main__":
    main()
