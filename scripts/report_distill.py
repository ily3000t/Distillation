"""Audit closed-loop distillation, retaining seed-level contrasts and both driving tasks."""
import argparse
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.evaluate_distill import REFERENCES, training
from scripts.report_capacity import paired_results, write_table
from scripts.report_ppo import audit_pilot, audit_selection, excluded_blocks, read_rows
from scripts.repro_common import provenance, sha256, write_json
from weaving.capacity import candidates, extension_stream
from weaving.distillation import read
from weaving.observations import ACTIONS
from weaving.protocol import fixed_config


def checked_inputs(folder, latency):
    meta = read(folder / "manifest.json")
    config = meta["config"]
    if config["stage"] != "distill-evaluation" or "results" not in meta:
        raise ValueError("Expected a complete distillation evaluation")
    trained = folder.parent / config["trained"]
    source, cfg, prev, controls = training(trained)
    if (fixed_config(cfg) != config["protocol"] or config["controls"] != prev.name or
            config["controls_sha256"] != source["config"]["selection_sha256"] or
            sha256(trained / "manifest.json") != config["training_manifest_sha256"] or
            source["git_sha"] != config["training_sha"] or config["references"] != list(REFERENCES) or
            sha256(folder / "selection.json") != meta["selection_sha256"]):
        raise ValueError("Inconsistent manifest chain")
    selected = read(folder / "selection.json")
    if set(selected) != {f"{m}-{s}" for m, s in product(cfg["widths"], cfg["training_seeds"])}:
        raise ValueError("Unexpected selection grid")
    speed = {}
    if latency:
        timing = read(latency / "manifest.json")["config"]
        speed = read(latency / "summary.json")
        if (timing["selection_sha256"] != meta["selection_sha256"] or timing["latency"] != cfg["latency"]
                or timing["evaluation_sha"] != meta["git_sha"] or set(speed) != set(selected)):
            raise ValueError("Latency does not belong to this selection")
    for label, model in selected.items():
        actor_hash = sha256(folder / label / "actor.pt")
        if (label != f"{model['name']}-{model['training_seed']}" or model["actor_sha256"] != actor_hash or
                model["parameters"] != config["protocol"]["actor_parameters"][model["name"]] or
                (latency and speed[label]["sha256"] != actor_hash)):
            raise ValueError(f"Invalid deployment actor {label}")
        if label in controls:
            if controls[label] != model:
                raise ValueError(f"Reselected control {label}")
        else:
            row = source["results"][label]
            filename = f"actor-{model['selected']['step']}.pt"
            if actor_hash != row["checkpoints"][filename] or actor_hash != model["checkpoint_sha256"]:
                raise ValueError(f"Unexpected training checkpoint {label}")
            resets, _ = extension_stream(cfg, model["training_seed"], trained / label / "train.jsonl")
            if resets != sum(row["outcomes"].values()) + 1:
                raise ValueError(f"Inconsistent training resets for {label}")
    return meta, source, selected, speed, controls


def group_metrics(group):
    if not group:
        raise ValueError("No complete paired scenarios")
    counts = Counter(r["outcome"] for r in group)
    failed = [r for r in group if r["outcome"] != "success"]
    exit_timeouts = [r for r in failed if r["outcome"] == "timeout" and r["task"] == "B"
                     and r["changes"] > 0 and r["final_lane"] == 0]
    metrics = {k: round(statistics.mean(r[k] for r in group), 6)
               for k in ("total_reward", "seconds", "mean_speed", "mean_abs_jerk", "min_ttc_s",
                         "requests", "changes", "invalid", "unfulfilled", "harsh_brake_steps")}
    return dict(n=len(group), success=counts["success"], miss=counts["miss"],
                timeout=counts["timeout"], collision=counts["collision"], teleport=counts["teleport"],
                failed_no_change=sum(r["changes"] == 0 for r in failed),
                failed_no_request=sum(r["requests"] == 0 for r in failed),
                exit_timeout_in_aux_lane=sum(r["final_edge"] == "weave" for r in exit_timeouts),
                exit_timeout_on_exit=sum(r["final_edge"] == "exit" for r in exit_timeouts), **metrics)


def comparisons(pilot, cfg):
    """Count both directions of discordance, without pooling training seeds for inference."""
    spec = cfg["distill"]
    contrasts = [(ref, m) for ref in (spec["student"], spec["teacher"]) for m in spec["methods"]]
    contrasts += [("td", "sd"), ("td", "td10"), ("sd", "sd10"), ("td10", "sd10"),
                  ("td", "ppd"), ("sd", "ppd"), ("td10", "ppd"), ("sd10", "ppd")]
    pairs = []
    for task in ["all", *cfg["tasks"]]:
        grouped = {k: [r for r in records if task == "all" or r["task"] == task]
                   for k, records in pilot.items()}
        for (ref, target), profile in product(contrasts, cfg["pilot"]["profiles"]):
            result = paired_results(grouped, cfg, ref, target, profile)
            for row in result["per_seed"]:
                pairs.append(dict(reference=ref, target=target, profile=profile, task=task, **row))
    return pairs


def review_failure(row, trace):
    """Read the attempted direction from recorded actions, keeping invalid commands separate."""
    toward = 1 if row["task"] == "A" else -1
    requested = [s for s in trace if not s["invalid"] and ACTIONS[s["action"]][1]]
    if len(requested) != row["requests"] or not trace:
        raise ValueError("Inconsistent failure trace")
    attempts = [s for s in requested if ACTIONS[s["action"]][1] == toward]
    if row["changes"]:
        category = "changed"
    elif attempts:
        category = "requested_without_change"
    else:
        category = "no_target_request"
    return category, (attempts[0]["remaining"] if attempts else None)


def failure_table(folder, cfg, pilot):
    teacher = cfg["distill"]["teacher"]
    solved = {(label, r["profile"], r["task"], r["seed"])
              for label, records in pilot.items() for r in records if r["outcome"] == "success"}
    result = []
    for method, seed in product(cfg["distill"]["methods"], cfg["training_seeds"]):
        label = f"{method}-{seed}"
        traces = {(r["profile"], r["task"], r["seed"], r["outcome"]): r["trace"]
                  for r in read_rows(folder / label / "failures.jsonl")}
        for p, task in product(cfg["pilot"]["profiles"], cfg["tasks"]):
            failed = [r for r in pilot[label] if r["profile"] == p and r["task"] == task
                      and r["outcome"] != "success"]
            counts = Counter()
            distances = []
            for r in failed:
                trace = traces[p, task, r["seed"], r["outcome"]]
                category, first = review_failure(r, trace)
                counts[category] += 1
                if category == "requested_without_change":
                    distances.append(first)
            def rescued(key):
                return sum((key, p, task, r["seed"]) in solved for r in failed)
            result.append(dict(model=method, seed=seed, profile=p, task=task, failed=len(failed),
                               no_target_request=counts["no_target_request"],
                               requested_without_change=len(distances), changed=counts["changed"],
                               first_target_median_m=round(statistics.median(distances), 2) if distances else None,
                               first_target_last_50m=sum(x <= 50 for x in distances),
                               teacher_succeeded=rescued(f"{teacher}-{seed}"), gap_succeeded=rescued("gap")))
    return result


def tables(folder, latency=None):
    meta, source, selected, speed, controls = checked_inputs(folder, latency)
    cfg = meta["config"]["protocol"]
    checked = {k: m for k, m in selected.items() if k not in controls or not cfg["smoke"]}
    steps = {k: candidates(cfg, m["name"]) for k, m in checked.items()}
    validation_n, final = audit_selection(folder, cfg, checked, steps)
    final.update({k: m["selected"]["step"] for k, m in controls.items()})
    final.update(dict.fromkeys(REFERENCES))
    rows, failures = audit_pilot(folder, meta, final)
    excluded = excluded_blocks(rows)
    complete = [r for r in rows if (r["profile"], r["seed"]) not in excluded]
    pilot = {k: [r for r in complete if r["policy"] == k] for k in final}
    curves, results, budgets = [], [], []
    for label, step in final.items():
        base = dict(model=label, seed=None, selected_step=step,
                    actor_parameters=None, actor_bytes=None, p50_us=None, p95_us=None)
        if label in selected:
            model = selected[label]
            base.update(model=model["name"], seed=model["training_seed"],
                        actor_parameters=model["parameters"], actor_bytes=model["actor_bytes"])
            if latency:
                base.update({k: round(speed[label][k], 4) for k in ("p50_us", "p95_us")})
            if label in checked:
                for score in model["scores"]:
                    curves.append(dict(model=model["name"], seed=model["training_seed"], step=score["step"],
                                       selected=step == score["step"], n=score["n"], success=score["success"],
                                       collision=score["collision"], mean_return=round(score["mean_return"], 6)))
            if label not in controls:
                row = source["results"][label]
                budgets.append(dict(model=model["name"], seed=model["training_seed"],
                                    **{k: row[k] for k in ("steps", "policy_queries", "value_queries",
                                                          "target_reads", "optimizer_steps", "initial_sha256",
                                                          "teacher_sha256")}, actor_sha256=model["actor_sha256"]))
        for profile, task in product(cfg["pilot"]["profiles"], cfg["tasks"]):
            group = [r for r in pilot[label] if r["profile"] == profile and r["task"] == task]
            results.append(dict(base, profile=profile, task=task, **group_metrics(group)))
    summary = dict(validation_n=validation_n, pilot_n=len(rows), paired_n=len(complete), selected=final,
                   not_started=[r for r in rows if r["outcome"] == "not_started"],
                   excluded_blocks=sorted(excluded), failures=failures)
    return summary, dict(validation=curves, pilot=results, budgets=budgets,
                         contrasts=comparisons(pilot, cfg), failures=failure_table(folder, cfg, pilot))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--latency", type=Path)
    args = parser.parse_args()
    config = dict(stage="distill-report", evaluation_manifest_sha256=sha256(args.folder / "manifest.json"),
                  latency_manifest_sha256=sha256(args.latency / "manifest.json") if args.latency else None,
                  protocol=read(args.folder / "manifest.json")["config"]["protocol"])
    manifest = provenance(config, ["numpy", "libsumo", "gymnasium", "torch", "stable-baselines3"])
    summary, tables_out = tables(args.folder, args.latency)
    for key, rows in tables_out.items():
        write_table(args.folder / f"{key}.csv", rows)
    write_json(args.folder / "summary.json", summary)
    manifest["sha256"] = {k: sha256(args.folder / f"{k}.csv") for k in tables_out}
    write_json(args.folder / "report_manifest.json", manifest)
    print("Validation / attempted / paired", summary["validation_n"], summary["pilot_n"], summary["paired_n"])
    print("Excluded", summary["excluded_blocks"])
    print("Compact tables", {k: len(v) for k, v in tables_out.items()})


if __name__ == "__main__":
    main()
