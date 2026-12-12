"""Audit pairing and report equal-weight task scores on complete seed blocks."""
import argparse
import json
import statistics
from itertools import product
from pathlib import Path

START_FIELDS = ("scheduled", "inserted", "start_s", "departure_delay_s",
                "halted_at_start", "vehicles_at_start")


def compare(rows, config):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in ("profile", "task", "seed", "policy"))
        if key in index:
            raise ValueError(f"Duplicate episode: {key}")
        index[key] = row
    policies, seeds, tasks = (config[k] for k in ("policies", "seeds", "tasks"))
    if set(index) != set(product(config["profiles"], tasks, seeds, policies)):
        raise ValueError("Episodes do not match the manifest")
    for profile in config["profiles"]:
        pairs = []
        for seed in seeds:
            block = []
            for task in tasks:
                group = [index[profile, task, seed, p] for p in policies]
                if all(row["outcome"] == "not_started" for row in group):
                    continue
                if any(row["outcome"] == "not_started" or any(
                        row[k] != group[0][k] for k in START_FIELDS) for row in group):
                    raise ValueError(f"Inconsistent starts for {profile} {task} {seed}")
                block.append(group)
            if len(block) == len(tasks):
                pairs.extend(block)
        if not pairs:
            raise ValueError(f"No complete paired seeds for {profile}")
        reference = [group[0]["outcome"] == "success" for group in pairs]
        for i, name in enumerate(policies):
            selected = [group[i] for group in pairs]
            success = [r["outcome"] == "success" for r in selected]
            yield dict(profile=profile, policy=name, n=len(pairs), success=sum(success),
                       wins=sum(a and not b for a, b in zip(success, reference)),
                       losses=sum(b and not a for a, b in zip(success, reference)),
                       timeout=sum(r["outcome"] == "timeout" for r in selected),
                       mean_seconds=round(statistics.mean(r["seconds"] for r in selected), 2),
                       mean_unfulfilled=round(statistics.mean(r["unfulfilled"] for r in selected), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    config = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["config"]
    with (folder / "episodes.jsonl").open(encoding="utf-8") as stream:
        for i, row in enumerate(compare(map(json.loads, stream), config)):
            if i == 0:
                print(" ".join(row))
            print(*row.values())
