"""Diagnostics: send the first inputs of recorded trials to the model server again, and see
whether the policy plans to move. No arm, no cameras.

For two recorded trials (A = one where the arm moved, Z = one where it froze), the inputs at the
start of each are rebuilt from its run folder: scene image (frame0.jpg), wrist image (first frame
of wrist.mp4) and joint state (first line of steps.jsonl). Every mix of the two (which trial each of
scene / wrist / state comes from) is sent N times; SmolVLA samples noise per chunk, so each mix
gives a fraction of chunks that plan to move. "Moves" = some arm joint in the chunk goes more than
MOVE units from the current state (lift, elbow, wrist flex: the reach starts with them).

    python scripts/replay_first_chunk.py --server 43.205.209.118 --arm B --checkpoint 10000 \
        --a runs/dev_B_S-04_ck10k_1 --z runs/dev_B_S-04_ck10k_6
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_trials import (OBS_STR, Policy, build_dataset_frame, connect_robot, dataset_features,  # noqa: E402
                        make_default_processors, pack_frame)

MOVE = 10.0
REACH_JOINTS = ["shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos"]


def load(folder):
    f = Path(folder)
    scene = cv2.cvtColor(cv2.imread(str(f / "frame0.jpg")), cv2.COLOR_BGR2RGB)
    cap = cv2.VideoCapture(str(f / "wrist.mp4"))
    ok, wrist = cap.read()
    assert ok, f"no wrist frame in {f}"
    wrist = cv2.cvtColor(wrist, cv2.COLOR_BGR2RGB)
    state = json.loads(open(f / "steps.jsonl").readline())["state"]
    summary = json.load(open(f / "summary.json"))
    return {"scene": scene, "wrist": wrist, "state": state, "task": summary["instruction"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--arm", default="B")
    ap.add_argument("--checkpoint", type=int, default=10000)
    ap.add_argument("--a", required=True, help="run folder of a trial where the arm moved")
    ap.add_argument("--z", required=True, help="run folder of a trial where it froze")
    ap.add_argument("-n", type=int, default=12, help="calls per mix")
    args = ap.parse_args()

    class _A:  # connect_robot only reads these
        follower_port, scene_cam, wrist_cam = "/dev/null", 0, 1
    robot = connect_robot(_A)
    features = dataset_features(robot)
    _, _, o_proc = make_default_processors()
    pol = Policy(args.arm, args.checkpoint, "cpu", features, args.server)
    src = {"A": load(args.a), "Z": load(args.z)}
    assert src["A"]["task"] == src["Z"]["task"], "the two trials should have the same instruction"
    task = src["A"]["task"]
    print(f"A = {args.a}\nZ = {args.z}\ntask: {task}\n")
    print(f"{'scene':>5} {'wrist':>5} {'state':>5}   moves   median max reach-joint change over the chunk")
    for s, w, q in itertools.product("AZ", repeat=3):
        obs = {**src[q]["state"], "scene": src[s]["scene"], "wrist": src[w]["wrist"]}
        frame = build_dataset_frame(features, o_proc(obs), prefix=OBS_STR)
        moves, spans = 0, []
        for _ in range(args.n):
            pol.reset()
            acts, _ = pol._call("infer", pack_frame(frame), task, robot.name)
            span = max(abs(a[k] - obs[k]) for a in acts for k in REACH_JOINTS)
            spans.append(span)
            moves += span > MOVE
        print(f"{s:>5} {w:>5} {q:>5}   {moves:2d}/{args.n}   {np.median(spans):6.1f}")
    pol.close()


if __name__ == "__main__":
    main()
