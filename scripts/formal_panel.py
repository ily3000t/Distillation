"""Read-only join of the archived seven arms and three missing terminated widths."""
from itertools import product

from scripts.budget_store import point, read
from scripts.formal_ppo import check_reference, validate_manifest
from scripts.report_budget import collect
from scripts.report_ppo import read_rows
from scripts.repro_common import sha256
from scripts.train_budget import run_dir
from weaving.budget import drivers, plan
from weaving.formal import SPEC, formal_plan


def sources(folder):
    cfg = validate_manifest(folder)
    if cfg != formal_plan(supplement=True):
        raise ValueError("Expected the formal supplement")
    ref = run_dir(SPEC["reference"])
    old = check_reference(ref)
    new = read(folder / "manifest.json")
    for k in ("python", "platform", "versions"):
        if new[k] != old[k]:
            raise ValueError(f"Environment mismatch: {k}")
    for k in ("profiles", "road", "demand", "control", "actions"):
        if new["config"][k] != old["config"][k]:
            raise ValueError(f"Protocol mismatch: {k}")
    return ref, folder


def join_config():
    cfg, new = plan(), formal_plan(supplement=True)
    for key in ("widths", "actor_parameters"):
        if set(cfg[key]).intersection(new[key]):
            raise ValueError("Duplicate experiment arm")
        cfg[key].update(new[key])
    cfg["arms"]["terminated"] = SPEC["widths"]
    if len(drivers(cfg)) != 30:
        raise ValueError("Incomplete formal and historical matrix")
    return cfg


def paired_prefix(a, b):
    """The first timeout changes the return, but cannot change the preceding actions."""
    count = 0
    for left, right in zip(a, b, strict=True):
        count += 1
        if left["outcome"] == "timeout":
            if "bootstrap" not in left or right.get("bootstrap") != 0:
                raise ValueError("Incorrect timeout adjustment")
            left = dict(left, bootstrap=0.)
        if left != right:
            raise ValueError(f"Unmatched prefix at episode {count}")
        if left["outcome"] == "timeout":
            return dict(episodes=count, first_timeout_step=left["step"])
    return dict(episodes=count, first_timeout_step=None)


def training_log(folder, label, steps):
    for step in steps:
        yield from read_rows(point(folder, "models", label, step) / "episodes.jsonl")


def verify_prefixes(ref, folder, cfg, through):
    steps = range(cfg["checkpoint_every"], through+1, cfg["checkpoint_every"])
    checks = {}
    for width, seed in product(SPEC["widths"], cfg["training_seeds"]):
        source = folder if width in SPEC["supplement"] else ref
        label = f"{width}-{seed}"
        checks[label] = paired_prefix(training_log(ref, f"truncated-{label}", steps),
                                        training_log(source, f"terminated-{label}", steps))
    return checks


def joined_panel(ref, folder, through, record):
    cfg = join_config()
    if through not in cfg["budgets"]:
        raise ValueError("Use a prespecified budget")
    rows, outcomes, signatures = [], {}, {}
    record["panels"] = {}
    for path in (ref, folder):
        source = path / "manifest.json"
        data = read(source)
        status = read(path / "status.json")
        local = data["config"]["protocol"]
        if min(status["validated"].get(k, 0) for k in drivers(local)) < through:
            raise ValueError("Unfinished validation panel")
        metadata = dict(sha256=sha256(source), git_sha=data["git_sha"])
        summaries, cells = collect(path, local, through, metadata)
        if signatures and signatures != metadata["starts"]:
            raise ValueError("Different exogenous starts between studies")
        signatures = metadata["starts"]
        if set(outcomes).intersection(cells):
            raise ValueError("Repeated trial")
        outcomes.update(cells)
        rows.extend(summaries)
        record["panels"][path.name] = metadata
    expected = len(drivers(cfg))*sum(b <= through for b in cfg["budgets"])*400
    if len(outcomes) != expected:
        raise ValueError("Incomplete confirm matrix")
    record["matched_prefixes"] = verify_prefixes(ref, folder, cfg, through)
    return rows, outcomes
