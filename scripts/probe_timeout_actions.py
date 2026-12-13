"""Post-hoc diagnostic only: action probabilities at unchanged, hash-checked Hard starts."""
import argparse
import hashlib
import statistics
from dataclasses import asdict
from importlib.metadata import version

import torch
from stable_baselines3 import PPO

from scripts.calibrate_weaving import prepare
from scripts.evaluate_timeout import ARMS, DESIGN, check_training
from scripts.report_capacity import write_table
from scripts.report_ppo import read_rows
from scripts.repro_common import ROOT, sha256, write_json
from weaving.demand import scenario
from weaving.deployment import extract
from weaving.distillation import read
from weaving.env import WeavingEnv
from weaving.observations import ACTIONS


def decisions(logits, direction):
    """Distinguish the joint argmax from the sum of three probabilities for a direction."""
    mask = torch.tensor([d == direction for a, d in ACTIONS])
    return float(logits.softmax(0)[mask].sum()), ACTIONS[int(logits.argmax())][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluated", default="finite-eval-v1")
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    root = ROOT / "runs" / "weaving"
    evaluation = root / args.evaluated
    m = read(evaluation / "manifest.json")
    if (m["config"]["design"] != DESIGN or sha256(evaluation / "selection.json") != m["selection_sha256"]):
        raise ValueError("Changed comparison")
    trained = root / m["config"]["trained"]
    _, _, _, refs = check_training(trained)
    choices = read(evaluation / "selection.json")
    seeds = m["config"]["protocol"]["validation"]["seeds"]
    steps = [DESIGN["checkpoint_every"], DESIGN["steps"]]
    out, meta = prepare(args.run, dict(stage="timeout-action-check", evaluated=args.evaluated,
                        training_sha=sha256(trained / "manifest.json"), selection_sha256=m["selection_sha256"],
                        profiles={"hard": asdict(scenario("hard"))}, steps=steps, seeds=seeds,
                        training_seeds=DESIGN["training_seeds"], tasks=DESIGN["tasks"], threads=1))
    torch.set_num_threads(1)
    meta["versions"].update({p: version(p) for p in ("torch", "stable-baselines3")})
    write_json(out / "manifest.json", meta)
    env = WeavingEnv(out, "hard")
    states, table = {}, []
    try:
        for task in DESIGN["tasks"]:
            for seed in seeds:
                x, _ = env.reset(seed=seed, options=dict(task=task))
                states[task, seed] = x
        meta["versions"]["simulator"] = env.sim.getVersion()
    finally:
        env.close()
    for c in choices.values():
        label = c["label"]
        if label not in refs or c["arm"] not in ARMS:
            raise ValueError("Unexpected driver")
        log = root / c["validation"] / label / "validation.jsonl"
        if sha256(log) != c["validation_hash"]:
            raise ValueError("Validation drift")
        data = read_rows(log)
        for step in steps:
            model = PPO.load(root / c["source"] / label / f"ppo-{step}.zip", device="cpu")
            net = extract(model)
            with torch.inference_mode():
                for task in DESIGN["tasks"]:
                    subset = [r for r in data if r["checkpoint"] == step and r["task"] == task]
                    if sorted(r["seed"] for r in subset) != seeds:
                        raise ValueError("Missing traffic")
                    scores, greedy = [], []
                    for r in subset:
                        x = states[task, r["seed"]]
                        if hashlib.sha256(x.tobytes()).hexdigest() != r["start_hash"]:
                            raise ValueError("Different initial observation")
                        target = 1 if task == "A" else -1
                        p, d = decisions(net(torch.from_numpy(x).unsqueeze(0))[0], target)
                        scores.append(p)
                        greedy.append(d)
                    table.append(dict(arm=c["arm"], label=label, step=step, task=task, n=len(subset),
                        target_probability=round(statistics.mean(scores), 7), greedy_target=greedy.count(target),
                        greedy_hold=greedy.count(0), greedy_other=greedy.count(-target),
                        episode_request=sum(r["requests"] > 0 for r in subset),
                        episode_invalid=sum(r["invalid"] > 0 for r in subset),
                        success=sum(r["outcome"] == "success" for r in subset)))
    write_table(out / "actions.csv", table)
    meta["results"] = dict(rows=len(table), starts=len(states), sha256=sha256(out / "actions.csv"))
    write_json(out / "manifest.json", meta)
    print(meta["results"])


if __name__ == "__main__":
    main()
