"""Gymnasium interface. libsumo supports one active simulator per process."""
import os
from collections import Counter
from pathlib import Path

import gymnasium as gym
import libsumo as sim
import numpy as np
from gymnasium import spaces

from .demand import DEMAND, ROUTES, TASKS, scenario, write_routes
from .observations import ACTIONS, CONTROL, DIM, allowed, coordinates, observe

DT = CONTROL["step_s"]
INTERVAL = DT * CONTROL["decision_steps"]
REWARD = CONTROL["reward"]


class ApproachFailure(RuntimeError):
    """An episode could not start. Report it separately from policy failures."""


class WeavingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, folder, profile="medium", task="A", *, simulator=sim):
        self.sim = simulator
        self.folder = Path(folder)
        self.profile = profile
        self.task = task
        self.observation_space = spaces.Box(-1., 1., (DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.active = False
        self.done = True

    def close(self):
        if self.active:
            if self.sim.isLoaded():
                self.sim.close()
            self.active = False
        self.done = True

    def reset(self, *, seed=None, options=None):
        sim = self.sim
        super().reset(seed=seed)
        self.close()
        if sim.isLoaded():
            raise RuntimeError("Use one active environment per simulator")
        options = options or {}
        case = scenario(options.get("profile", self.profile))
        self.goal = options.get("task", self.task)
        self.destination = ROUTES[TASKS[self.goal]].split()[-1]
        self.length = case.length
        self.seed_value = int(self.np_random.integers(1, 2**31)) if seed is None else int(seed)
        sumo_seed = self.seed_value % (2**31)
        network = self.folder / str(case.length) / "road.net.xml"
        if not network.is_file():
            raise FileNotFoundError(f"Build the network before reset: {network}")
        routes = self.folder / f"traffic-{os.getpid()}.rou.xml"
        horizon = DEMAND["warmup_s"] + DEMAND["approach_limit_s"]
        self.events = write_routes(routes, case, self.goal, self.seed_value,
                                   horizon + CONTROL["deadline_s"] + 1)
        self.inserted = Counter()
        self.stats = dict(seed=self.seed_value, sumo_seed=sumo_seed, task=self.goal,
                          length=self.length, requests=0, invalid=0, unfulfilled=0,
                          changes=0, bg_teleports=0, bg_collision_participants=0,
                          emergency_stops=0, harsh_brake_steps=0, min_ttc_s=30.)
        self.active = True
        try:
            sim.start(["sumo", "-n", str(network), "-r", str(routes),
                       "--step-length", str(DT), "--seed", str(sumo_seed),
                       *CONTROL["sumo_options"]])
            self._approach(horizon)
            self.ticks = self.cooldown = 0
            self.previous = (0, 0)
            self.jerk_sum = self.total_reward = 0.
            self.last_acceleration = sim.vehicle.getAcceleration("ego")
            self.start_x = self._position()[2]
            self.done = False
            return self._sense(), dict(self.stats)
        except BaseException:
            self.close()
            raise

    def _advance(self):
        sim = self.sim
        sim.simulationStep()
        s = sim.simulation
        departed = s.getDepartedIDList()
        self.inserted.update(name[:2] for name in departed if name != "ego")
        collisions = s.getCollidingVehiclesIDList()
        teleports = s.getStartingTeleportIDList()
        self.stats["bg_teleports"] += len(teleports) - int("ego" in teleports)
        self.stats["bg_collision_participants"] += len(collisions) - int("ego" in collisions)
        if "ego" in collisions:
            return "collision", departed
        if "ego" in teleports:
            return "teleport", departed
        return None, departed

    def _approach(self, horizon):
        sim = self.sim
        launched = False
        while sim.simulation.getTime() < horizon:
            failure, departed = self._advance()
            if failure:
                raise ApproachFailure(failure)
            if "ego" in departed:
                launched = True
                sim.vehicle.setLaneChangeMode("ego", CONTROL["lane_change_mode"])
                sim.vehicle.setSpeedMode("ego", CONTROL["speed_mode"])
                self.stats["departure_delay_s"] = sim.simulation.getTime() - DT - DEMAND["warmup_s"]
            if launched and sim.vehicle.getRoadID("ego") == "weave":
                if sim.vehicle.getLaneIndex("ego") != int(self.goal == "B"):
                    raise RuntimeError("Ego did not enter on the prescribed lane")
                now = sim.simulation.getTime()
                planned = Counter(od for t, od, _ in self.events if t < now)
                self.stats.update(start_s=now, scheduled=dict(planned), inserted=dict(self.inserted),
                                  halted_at_start=sim.edge.getLastStepHaltingNumber("weave"),
                                  vehicles_at_start=sim.edge.getLastStepVehicleNumber("weave"))
                return
        raise ApproachFailure("approach_timeout" if launched else "insertion_timeout")

    def _position(self):
        v = self.sim.vehicle
        road = v.getRoadID("ego")
        return (road, *coordinates(road, v.getLaneIndex("ego"), v.getLanePosition("ego"), self.length))

    def _sense(self):
        state, ttc = observe(self.length, self.goal, self.ticks * DT, self.cooldown, self.previous,
                             sim=self.sim)
        self.stats["min_ttc_s"] = min(self.stats["min_ttc_s"], ttc)
        self.ttc = ttc
        return state

    def _outcome(self, edge, lane, x):
        if edge == "weave":
            if self.length - x <= CONTROL["miss_margin_m"] and (lane > 0) != (self.goal == "A"):
                return "miss"
        elif edge != self.destination:
            return "miss"
        elif x >= self.length + CONTROL["confirmation_m"]:
            return "success"
        if self.ticks * DT >= CONTROL["deadline_s"]:
            return "timeout"
        return None

    def step(self, action):
        sim = self.sim
        if self.done:
            raise gym.error.ResetNeeded("Call reset before stepping")
        if not self.action_space.contains(action):
            raise ValueError(action)
        acceleration, delta = self.previous = ACTIONS[int(action)]
        edge, initial_lane, old_x = self._position()
        lane, x = initial_lane, old_x
        invalid = not allowed(edge, lane, delta, self.cooldown)
        requested = bool(delta and not invalid)
        self.stats["invalid"] += int(invalid)
        self.stats["requests"] += int(requested)
        v = sim.vehicle
        if edge == "weave":
            v.changeLane("ego", lane + delta if requested else lane, INTERVAL)
        v.setAcceleration("ego", float(acceleration), INTERVAL)
        start = self.ticks
        jerk = speed_error = 0.
        changed = False
        for _ in range(CONTROL["decision_steps"]):
            outcome, _ = self._advance()
            self.ticks += 1
            self.cooldown = max(0, self.cooldown - 1)
            if outcome:
                break
            edge, lane, x = self._position()
            if not changed and lane != initial_lane:
                changed = True
                self.stats["changes"] += 1
                self.cooldown = CONTROL["cooldown_steps"]
            actual = v.getAcceleration("ego")
            jerk += abs(actual - self.last_acceleration)
            self.last_acceleration = actual
            speed_error += abs(1 - v.getSpeed("ego") / v.getAllowedSpeed("ego")) * DT
            self.stats["harsh_brake_steps"] += int(actual <= -4.5)
            self.stats["emergency_stops"] += int("ego" in sim.simulation.getEmergencyStoppingVehiclesIDList())
            outcome = self._outcome(edge, lane, x)
            if outcome:
                break
        unfulfilled = requested and lane != initial_lane + delta
        self.stats["unfulfilled"] += int(unfulfilled)
        self.jerk_sum += jerk
        if outcome in ("teleport", "collision"):
            state = np.zeros(DIM, dtype=np.float32)
        else:
            state = self._sense()
        duration = (self.ticks - start) * DT
        components = {
            "progress": (x - old_x) / (self.length + CONTROL["confirmation_m"]),
            "second": duration, "speed_error": speed_error,
            "risk": max(0., 1 - self.ttc / 3) * duration, "jerk": jerk,
            "lane_change": int(changed), "invalid": int(invalid), "unfulfilled": int(unfulfilled),
        }
        if outcome:
            components[outcome] = 1
        reward_parts = {key: value * REWARD[key] for key, value in components.items()}
        reward = float(sum(reward_parts.values()))
        self.total_reward += reward
        self.done = outcome is not None
        info = dict(requested_delta=delta, actual_delta=lane - initial_lane,
                    invalid=invalid, unfulfilled=unfulfilled, reward_parts=reward_parts)
        if self.done:
            elapsed = self.ticks * DT
            info["result"] = dict(self.stats, outcome=outcome, seconds=elapsed,
                                  mean_abs_jerk=self.jerk_sum / elapsed,
                                  mean_speed=(x - self.start_x) / elapsed,
                                  total_reward=self.total_reward, final_edge=edge, final_lane=lane)
        return state, reward, self.done and outcome != "timeout", outcome == "timeout", info
