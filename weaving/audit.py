"""Read-only measures through the original deadline, followed by optional extra observation."""
import hashlib
import math
from collections import Counter

import traci.constants as tc

from .demand import DEMAND
from .env import CONTROL, DT, WeavingEnv
from .exit_diagnosis import gap_open, motion
from .observations import ACTIONS

LIMIT = CONTROL["deadline_s"]
HORIZON = DEMAND["warmup_s"] + DEMAND["approach_limit_s"] + LIMIT + 1


def target_risk(state, threshold):
    """Only when the exact target is adjacent. Missing neighbours have no measured gap."""
    offset = 24 if state[5] > 0 else 34
    gaps = {}
    short = overlap = False
    for key, i, sign in (("front", offset, -1), ("rear", offset+5, 1)):
        if state[i]:
            gap = float(state[i+1]) * CONTROL["sensor_m"]
            closing = sign * float(state[i+2]) * 35
            gaps[key] = gap
            overlap |= gap <= 0
            short |= closing > 0 and max(0, gap) < threshold * closing
    return gaps, short, overlap


class AuditEnv(WeavingEnv):
    def __init__(self, folder, cfg):
        super().__init__(folder)
        self.cfg = cfg

    def reset(self, **kwargs):
        self.events_s = {}
        self.request = 0
        self.blocked = 0
        return super().reset(**kwargs)

    def _outcome(self, edge, lane, x):
        # Called on every collision-free, teleport-free simulator tick.
        t = round(self.ticks * DT, 6)
        if edge == "weave":
            if (lane > 0) == (self.goal == "A"):
                self.events_s.setdefault("lane", t)
            elif self.request:
                self.blocked |= self.sim.vehicle.getLaneChangeState("ego", self.request)[1]
        elif edge == self.destination:
            for d in self.cfg["distances"]:
                if x >= self.length + d:
                    self.events_s.setdefault(str(d), t)
        outcome = super()._outcome(edge, lane, x)
        if outcome == "timeout" and LIMIT < t < max(self.cfg["deadlines"]):
            return None
        return outcome

    def extend(self):
        """Resume the same SUMO process once. Keep the original result and clock scale."""
        if not self.done or self.ticks * DT != LIMIT or self.original["outcome"] != "timeout":
            raise RuntimeError("Only an original timeout may be followed")
        self.request = 0
        self.done = False
        self.total_reward -= CONTROL["reward"]["timeout"]

    def measure(self, state, choice, counts):
        pre = "lane" not in self.events_s
        direction = 1 if self.goal == "A" else -1
        adjacent = pre and round(float(state[2])*3) == int(self.goal == "B")
        accel, delta = ACTIONS[choice]
        self.blocked = 0
        self.request = direction if adjacent and delta == direction and state[11 if direction > 0 else 12] else 0
        slow, queue = motion(state, self.cfg["proxies"])
        counts["decisions"] += 1
        counts["slow"] += slow
        counts["queued"] += queue
        counts["queued_after"] += queue and not pre
        counts["post"] += not pre
        if not pre:
            return False, False
        counts["pre"] += 1
        counts[{-2: "brake", 0: "neutral", 2: "accel"}[accel]] += 1
        remain = float(state[3]) * 600
        counts["remaining"] += remain
        if not adjacent:
            return True, False
        counts["adjacent"] += 1
        gaps, short, overlap = target_risk(state, self.cfg["target_ttc_s"])
        for k, gap in gaps.items():
            counts[k] += 1
            counts[k + "_m"] += gap
        counts["short"] += short
        counts["overlap"] += overlap
        counts["conflict"] += short or overlap
        counts["conflict_clear_here"] += (short or overlap) and self.ttc >= 3
        if state[11 if direction > 0 else 12] and not gap_open(state, self.cfg["proxies"]):
            counts["tight"] += 1
            counts["tight_accel"] += accel == 2
            counts["tight_brake"] += accel == -2
        if self.request:
            counts["direct"] += 1
            if counts["direct"] == 1:
                counts["first_request_m"] = remain
        return True, short or overlap

    def replay(self, drive, profile, task, seed):
        state, _ = self.reset(seed=seed, options=dict(profile=profile, task=task))
        start = hashlib.sha256(state.tobytes()).hexdigest()
        c, parts, before = Counter(), Counter(), Counter()
        self.original = None
        while True:
            a = drive(state)
            if self.original is None:
                pre, risk = self.measure(state, a, c)
            state, _, term, trunc, info = self.step(a)
            if self.original is None:
                parts.update(info["reward_parts"])
                if pre:
                    before.update(info["reward_parts"])
                c["conflict_zero"] += risk and info["reward_parts"]["risk"] == 0
                if self.request and info["unfulfilled"]:
                    c["denied"] += 1
                    mask = tc.LCA_BLOCKED_LEFT if self.request > 0 else tc.LCA_BLOCKED_RIGHT
                    c["blocked"] += bool(self.blocked & mask)
                    c["leader"] += bool(self.blocked & mask & tc.LCA_BLOCKED_BY_LEADER)
                    c["follower"] += bool(self.blocked & mask & tc.LCA_BLOCKED_BY_FOLLOWER)
                if term or trunc:
                    self.original = dict(info["result"], start_hash=start)
                    if not math.isclose(sum(parts.values()), self.original["total_reward"], abs_tol=1e-9):
                        raise ValueError("Reward decomposition drift")
                    if trunc:
                        self.extend()
                        continue
            if term or trunc:
                result = info["result"]
                return dict(original=self.original, events=self.events_s, counts=dict(c),
                            rewards=dict(parts), pre_rewards=dict(before),
                            last=result["outcome"], seconds=result["seconds"],
                            beyond_schedule=result["seconds"] + result["start_s"] > HORIZON)
