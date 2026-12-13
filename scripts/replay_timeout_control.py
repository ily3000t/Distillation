"""A/A check: observe the original truncated PPO 16-11 run through its first update checkpoint."""
import argparse
from dataclasses import asdict
from importlib.metadata import version

import torch
from stable_baselines3 import PPO

from scripts.calibrate_weaving import prepare
from scripts.repro_common import ROOT, sha256, write_json
from scripts.train_timeout import TimeoutUpdates, reference
from scripts.train_weaving import train_one
from weaving.demand import scenario
from weaving.protocol import fixed_config


class ObservedControl(TimeoutUpdates):
    expected_truncation = True


def check(left, right):
    if isinstance(left, torch.Tensor):
        if not torch.equal(left, right):
            raise ValueError("Tensor mismatch")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Different keys")
        for key in left:
            check(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise ValueError("Different sequence lengths")
        for x, y in zip(left, right):
            check(x, y)
    elif left != right:
        raise ValueError("Different state")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    args = p.parse_args()
    root = ROOT / "runs" / "weaving"
    refs, cfg, _ = reference(root / "capacity-3seed-v1")
    label = "w16-11"
    src = root / refs[label]["source"] / label
    cfg["total_steps"] = cfg["checkpoint_every"]
    folder, m = prepare(args.run, dict(stage="timeout-control-replay", reference=refs[label],
                        protocol=fixed_config(cfg), label=label, seed=11, width=16,
                        profiles={k: asdict(scenario(k)) for k in set(cfg["train_profiles"])}))
    m["versions"].update({k: version(k) for k in ("torch", "stable-baselines3", "cloudpickle")})
    write_json(folder / "manifest.json", m)
    _, result = train_one((folder, cfg, "w16", 11), callback_class=ObservedControl)
    m["versions"]["simulator"] = result["simulator"]
    path = folder / label
    if not (src / "train.jsonl").read_bytes().startswith((path / "train.jsonl").read_bytes()):
        raise ValueError("Historical trajectory prefix changed")
    archive = f"ppo-{cfg['total_steps']}.zip"
    old, new = [PPO.load(d / archive, device="cpu") for d in (src, path)]
    check(old.policy.state_dict(), new.policy.state_dict())
    check(old.policy.optimizer.state_dict(), new.policy.optimizer.state_dict())
    m["results"] = dict(result, log=sha256(path / "train.jsonl"), prefix_equal=True,
                        policy_equal=True, optimizer_equal=True)
    write_json(folder / "manifest.json", m)
    print(m["results"])


if __name__ == "__main__":
    main()
