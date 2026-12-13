"""Resolve a frozen evaluation actor without loading any optimizer or teacher."""
import json

from scripts.repro_common import ROOT, sha256
from weaving.demand import DEMAND
from weaving.network import ROAD
from weaving.observations import ACTIONS, CONTROL
from weaving.policies import POLICIES, action


def frozen_source(name):
    folder = ROOT / "runs" / "weaving" / name
    if folder.resolve().parent != (ROOT / "runs" / "weaving").resolve():
        raise ValueError("Expected an evaluation directory name")
    manifest = json.loads((folder / "manifest.json").read_text())
    if sha256(folder / "selection.json") != manifest["selection_sha256"]:
        raise ValueError("Invalid selection digest")
    for key, value in dict(road=ROAD, demand=DEMAND, control=CONTROL, actions=list(map(list, ACTIONS))).items():
        if manifest["config"][key] != value:
            raise ValueError(f"Changed environment: {key}")
    return folder, manifest, json.loads((folder / "selection.json").read_text())


def actor_metadata(source, model, seed):
    if model in POLICIES:
        return dict(policy=model, training_seed=None)
    folder, meta, selection = source
    key = f"{model}-{seed}"
    if key not in selection:
        raise ValueError(f"Unknown selection {key}. Available: {', '.join(selection)}")
    spec = selection[key]
    if (spec["name"], spec["training_seed"]) != (model, seed) or (
            sha256(folder / key / "actor.pt") != spec["actor_sha256"]):
        raise ValueError(f"Actor identity mismatch: {key}")
    return dict(policy=key, training_seed=seed, width=meta["config"]["protocol"]["widths"][model],
                step=spec["selected"]["step"], actor_sha256=spec["actor_sha256"],
                selection_sha256=meta["selection_sha256"])


def controller(folder, spec):
    if spec["policy"] in POLICIES:
        return lambda x: action(spec["policy"], x)
    from weaving.deployment import greedy, load_actor
    policy = load_actor(folder / spec["policy"] / "actor.pt", spec["width"])
    return lambda x: greedy(policy, x)
