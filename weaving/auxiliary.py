"""Paired development protocol for marginal supervision of exit actions."""
from itertools import product

from .distillation import distill_config, read
from .exit_diagnosis import protocol as diagnosis
from .network import CONFIG
from .protocol import scenarios


def auxiliary_config(smoke=False):
    cfg = distill_config(smoke)
    aux = read(CONFIG / "auxiliary.json")
    spec = cfg["distill"]
    if (aux["validation_start"] <= max(diagnosis()["seeds"]) or
            aux["pilot_start"] <= max(s for _, _, s in scenarios(distill_config(), "pilot"))):
        raise ValueError("Use new traffic after the diagnosis and distillation panels")
    for split in ("validation", "pilot"):
        cfg["splits"][split][0] = aux[split + "_start"]
        if not smoke:
            cfg[split]["seeds_per_task"] = aux[split + "_count"]
    if smoke:
        cfg["splits"]["smoke"][0] = aux["smoke_start"]
    for split in ("validation", "pilot"):
        scenarios(cfg, split)
    methods = {}
    for base, variant in product(aux["bases"], aux["variants"]):
        methods[base + "_" + variant] = dict(spec["methods"][base], base=base, variant=variant,
                                             weight=aux["weight"], shuffle_seed_offset=aux["shuffle_seed_offset"])
    cfg["widths"] = {k: cfg["widths"][k] for k in [spec["teacher"], spec["student"], *aux["bases"]]}
    cfg["widths"].update({k: cfg["widths"][spec["student"]] for k in methods})
    spec["methods"] = methods
    cfg["auxiliary"] = aux
    if aux["primary"] not in methods or aux["normalization"] != "all_minibatch_steps" or (
            aux["shuffle"] != "eligible_within_rollout" or aux["weight"] <= 0):
        raise ValueError("Unsupported supervision protocol")
    return cfg
