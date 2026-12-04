"""Move the follower arm, slowly, to the demonstrations' starting pose (calib/start_pose_demos.json).

The pose is the median first-frame joint state of the 80 demonstrations, gripper closed included.
Lifts first (shoulder, elbow, wrist flex), then pan, roll and gripper, at the runner's return speed;
then prints how far each joint ended from its target and from the demos' middle 50%.
No cameras, no policy. The arm should be near rest when you run it.

    python scripts/go_rest.py
    python scripts/go_rest.py --gripper 17   # diagnostics: same pose, gripper open
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_trials import LIFT_JOINTS, REPO, drive, joints, observe  # noqa: E402
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402

POSE_FILE = REPO / "calib" / "start_pose_demos.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--follower-port", default="/dev/tty.usbmodem5B141148491")
    ap.add_argument("--gripper", type=float, help="override the gripper target (diagnostics only; the demos start at 1.5)")
    args = ap.parse_args()
    spec = json.load(open(POSE_FILE))
    target, iqr = dict(spec["pose"]), spec["demo_iqr"]
    if args.gripper is not None:
        target["gripper.pos"] = args.gripper
    robot = SO101Follower(SO101FollowerConfig(port=args.follower_port, id="follower", cameras={}))
    robot.connect()
    try:
        before = joints(observe(robot))
        drive(robot, {**before, **{k: target[k] for k in LIFT_JOINTS}})
        drive(robot, target)
        time.sleep(0.5)
        after = joints(observe(robot))
    finally:
        robot.disconnect()
    print(f"{'joint':18s} {'before':>8s} {'target':>8s} {'now':>8s}   demos' middle 50%")
    for k in target:
        lo, hi = iqr[k]
        flag = "" if lo - 2 <= after[k] <= hi + 2 else "   <- outside"
        print(f"{k:18s} {before[k]:8.1f} {target[k]:8.1f} {after[k]:8.1f}   {lo:.1f} to {hi:.1f}{flag}")


if __name__ == "__main__":
    main()
