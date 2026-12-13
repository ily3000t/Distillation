"""Watch one independent frozen driver with a native SUMO-GUI overlay."""
import argparse
import hashlib
import json
import math
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version

import torch

from scripts.calibrate_weaving import PROFILES, prepare
from scripts.repro_common import sha256, write_json
from scripts.weaving_replay import actor_metadata, controller, frozen_source
from weaving.demand import scenario
from weaving.env import ApproachFailure, DT, WeavingEnv
from weaving.network import CONFIG
from weaving.observations import ACTIONS
from weaving.policies import POLICIES
from weaving.traci_backend import TraCIBackend


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="ppd", help="e.g. ppd, ppd_accel, sd10, small, w16, gap")
    p.add_argument("--evaluated", default="aux-eval-v1")
    p.add_argument("--train-seed", type=int, default=11)
    p.add_argument("--traffic-seed", type=int, default=30304)
    p.add_argument("--profile", choices=[*PROFILES, "L250"], default="extreme")
    p.add_argument("--task", choices=("A", "B"), default="B")
    p.add_argument("--speed", type=float, default=1., help="Target playback multiplier after approach")
    p.add_argument("--track", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--headless", action="store_true", help="Reference replay through libsumo")
    p.add_argument("--snapshot", action="store_true", help="Capture the first driving view")
    p.add_argument("--hold", action="store_true", help="Wait for Enter at the end")
    p.add_argument("--run", default=datetime.now().strftime("view-%Y%m%d-%H%M%S-%f"))
    args = p.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0 or args.traffic_seed < 0:
        p.error("Use a positive finite speed and a nonnegative traffic seed")
    if args.headless and (args.snapshot or args.hold):
        p.error("Snapshot and hold require the GUI")
    return args


class Display:
    def __init__(self, env, args):
        self.env, self.args = env, args
        sim = env.sim
        self.view = sim.gui.getIDList()[0]
        sim.vehicle.setColor("ego", (255, 56, 30, 255))
        sim.gui.setBoundary(self.view, -60, -60, env.length + 100, 50)
        if args.track:
            sim.gui.trackVehicle(self.view, "ego")
            sim.gui.setZoom(self.view, 850)
        for key in ("driver", "state", "decision"):
            sim.poi.add(key, 0, 0, (238, 243, 248, 255), layer=100, width=.2, height=.2)
        sim.play(args.speed)

    def update(self, state, decision):
        sim, a = self.env.sim, self.args
        x = sim.vehicle.getPosition("ego")[0] if a.track else self.env.length / 2
        name = a.model if a.model in POLICIES else f"{a.model}-{a.train_seed}"
        label = f"{name}  |  {a.profile} {a.task}  |  traffic {a.traffic_seed}"
        spacing = 8 if a.track else (self.env.length + 160) / 21
        for key, y, text in (("driver", 2*spacing, label), ("state", spacing, state),
                             ("decision", -18-spacing, decision)):
            sim.poi.setPosition(key, x, y)
            sim.poi.setType(key, text)


def run(args):
    source = None if args.model in POLICIES else frozen_source(args.evaluated)
    spec = actor_metadata(source, args.model, args.train_seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    drive = controller(source[0] if source else None, spec)
    settings = CONFIG / "view.xml"
    config = dict(stage="visualize", profiles={args.profile: asdict(scenario(args.profile))},
                  options=vars(args), actor=spec, view_sha256=sha256(settings))
    folder, meta = prepare(args.run, config)
    meta["versions"]["torch"] = version("torch")
    kwargs = {} if args.headless else dict(simulator=TraCIBackend(gui=True, settings=settings))
    env = WeavingEnv(folder, args.profile, args.task, **kwargs)
    print(folder, spec["policy"], flush=True)
    try:
        try:
            obs, initial = env.reset(seed=args.traffic_seed)
        except ApproachFailure as exc:
            meta["result"] = dict(outcome="not_started", reason=str(exc))
            return
        meta["versions"]["simulator"] = env.sim.getVersion()
        meta["start"] = initial
        write_json(folder / "manifest.json", meta)
        digest = hashlib.sha256(obs.tobytes())
        display = None if args.headless else Display(env, args)
        previous = "start"
        with (folder / "decisions.jsonl").open("x", encoding="utf-8") as log, torch.inference_mode():
            while True:
                choice = drive(obs)
                accel, delta = ACTIONS[choice]
                edge, lane, x = env._position()
                t = env.ticks * DT
                remaining = (f"{env.length-x:.0f} m to split" if edge == "weave"
                             else f"{x-env.length:.0f} m past split")
                state = f"{t:.1f} s  |  {edge} L{lane}  |  {obs[0]*35:.1f} m/s  |  {remaining}"
                decision = f"a {accel:+d}  lane {delta:+d}  |  prev {previous}  |  return {env.total_reward:.2f}"
                if display:
                    display.update(state, decision)
                    if args.snapshot and not env.ticks:
                        env.sim.gui.screenshot(display.view, str(folder / "view.png"), 1200, 600)
                print(state, decision, flush=True)
                obs, reward, term, trunc, info = env.step(choice)
                digest.update(bytes([choice]))
                digest.update(obs.tobytes())
                digest.update(reward.hex().encode())
                previous = ("invalid" if info["invalid"] else "unfulfilled" if info["unfulfilled"]
                            else "changed" if info["actual_delta"] else "stay")
                print(json.dumps(dict(t=t, edge=edge, lane=lane, remaining=env.length-x,
                                      action=choice, reward=reward, **info)), file=log, flush=True)
                if term or trunc:
                    result = meta["result"] = info["result"]
                    meta["trace_sha256"] = digest.hexdigest()
                    print(result["outcome"], result["seconds"], result["total_reward"],
                          meta["trace_sha256"], flush=True)
                    if args.hold:
                        input("Press Enter to close SUMO-GUI...")
                    break
    except KeyboardInterrupt:
        meta["interrupted"] = True
    finally:
        write_json(folder / "manifest.json", meta)
        env.close()


if __name__ == "__main__":
    run(arguments())
