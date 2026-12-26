"""pi0.5 grabs a bowl from a moving belt and puts it on the plate, in the LIBERO simulator.

    python simulate.py --speed 7                          # with tracking, server.py running on this computer
    python simulate.py --speed 7 --no-track --host user@jetson

The arm never stops: an answer arrives --wait steps (of 50 ms) after its picture was taken, as on a real robot. The delay is counted in steps, so the result does not
depend on how fast the computer is."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.append(str(HERE.parent / "pi05_jetson"))                # client.py and wire.py
from belt import Belt                                                         # noqa: E402
from client import Client                                                     # noqa: E402
from finder import Finder                                                     # noqa: E402
from scene import Scene, fixed_picture, look                                  # noqa: E402
from track import Track                                                       # noqa: E402

BOWL = "akita_black_bowl_1"


def attempt(c, talk, start, speed, finder, wait, limit):
    scene = Scene(); scene.begin(start); env = scene.env; belt = Belt(env, BOWL, speed, seed=start)
    o = env.env._get_observations(force_update=True)                          # the belt has put the bowl somewhere else
    track = Track() if finder else None; errors = []

    def watch():
        if track:
            x, y, _, sureness = finder(fixed_picture(o))[BOWL]; track.see((x, y), sureness); errors.append(np.linalg.norm(np.array([x, y]) - belt.place()[:2]) * 1000)

    def ask(step, new=False):
        return talk.submit(c.act, *look(o), scene.text, seed=1000 * start + step, new=new)

    watch(); plan = ask(0, True).result()[0]; base = asked = 0; coming = None; ok = False; step = 0
    if track:
        track.new_plan(0)
    while step < limit and not ok:
        if coming and step == asked + wait:                                   # the answer is there: go on at the action that belongs to this moment
            plan, base, coming = coming.result()[0], asked, None
            if track:
                track.new_plan(asked)
        if not coming and step - asked >= wait:
            coming, asked = ask(step), step
        action = plan[step - base].astype(float)
        if track:
            action = track.shift(action, step, o["robot0_eef_pos"])
        o, _, done, _ = env.step(action); step += 1; belt.after(step); watch(); ok = bool(done or env.check_success())
    if coming:
        coming.result()
    env.close()
    r = {"start": start, "speed": speed, "track": bool(track), "wait": wait, "on_plate": ok, "steps": step, "grabbed_at": belt.caught, "belt_end": belt.end}
    if errors:
        r["camera_error_mm"] = round(float(np.median(errors[:belt.caught or step])), 1)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=7, help="cm/s"); ap.add_argument("--starts", type=int, nargs="+", default=list(range(8, 16)), help="start scenes")
    ap.add_argument("--no-track", action="store_true"); ap.add_argument("--wait", type=int, default=4, help="an answer arrives so many steps of 50 ms after its picture"); ap.add_argument("--limit", type=int, default=300, help="steps per attempt")
    ap.add_argument("--host", help="user@jetson: server.py runs there, reached through SSH"); ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--finder", default=str(HERE / "finder.pt")); ap.add_argument("--device", default="cpu", help="for the finder"); ap.add_argument("--out", help="also write the results to this file")
    a = ap.parse_args(); finder = None if a.no_track else Finder(a.finder, a.device); R = []
    with Client(a.host, a.port) as c, ThreadPoolExecutor(1) as talk:
        for s in a.starts:
            r = attempt(c, talk, s, a.speed, finder, a.wait, a.limit); R.append(r); print(json.dumps(r), flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
    print(f"{a.speed:g} cm/s, {'tracking with the camera' if finder else 'no tracking'}: grabbed from the moving belt {sum(r['grabbed_at'] is not None and r['belt_end'] is None for r in R)}, on the plate {sum(r['on_plate'] for r in R)} of {len(R)}")
