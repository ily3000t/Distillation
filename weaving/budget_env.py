"""Observe the original 45 s task, without extending or reshaping it."""
import hashlib
import json
from itertools import islice

from .audit import AuditEnv, target_risk
from .network import CONFIG
from .protocol import training_stream

AUDIT = json.loads((CONFIG / "audit.json").read_text(encoding="utf-8"))


class BudgetEnv(AuditEnv):
    def __init__(self, folder, mode="truncated"):
        super().__init__(folder, AUDIT)
        if mode not in ("truncated", "terminated"):
            raise ValueError(mode)
        self.mode = mode

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.obs = obs
        self.digest = hashlib.sha256(obs.tobytes())
        self.start_hash = self.digest.hexdigest()
        self.actions = []
        self.adjacent = self.conflicts = 0
        return obs, info

    def step(self, action):
        if "lane" not in self.events_s and round(float(self.obs[2])*3) == int(self.goal == "B"):
            _, short, overlap = target_risk(self.obs, AUDIT["target_ttc_s"])
            self.adjacent += 1
            self.conflicts += int(short or overlap)
        obs, reward, term, trunc, info = super().step(action)
        self.actions.append(int(action))
        self.obs = obs
        self.digest.update(bytes([action]))
        self.digest.update(obs.tobytes())
        self.digest.update(reward.hex().encode())
        if term or trunc:
            row = info["result"]
            row.update(profile=self.profile, start_hash=self.start_hash, trace=self.digest.hexdigest(),
                       lane="lane" in self.events_s, weave="0" in self.events_s,
                       events=self.events_s, adjacent=self.adjacent, conflicts=self.conflicts,
                       decisions=len(self.actions))
            if trunc:
                if term or row["outcome"] != "timeout" or info["reward_parts"]["timeout"] != -8:
                    raise ValueError("Unexpected timeout")
                term = self.mode == "terminated"
                trunc = not term
        return obs, reward, term, trunc, info


class BudgetTrainingEnv(BudgetEnv):
    def __init__(self, folder, cfg, mode, seed, skip=0):
        super().__init__(folder, mode)
        self.resets = skip
        self.stream = islice(training_stream(cfg, seed), skip, None)

    def reset(self, **kwargs):
        self.profile, self.task, traffic_seed = next(self.stream)
        self.resets += 1
        return super().reset(seed=traffic_seed)

    def active_episode(self):
        return dict(resets=self.resets, profile=self.profile, task=self.goal, seed=self.seed_value,
                    actions=self.actions, trace=self.digest.hexdigest())
