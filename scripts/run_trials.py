"""Run and score trials of the learned arms (B, C, C-ACT) on the robot.

    python scripts/run_trials.py --arms B --checkpoint 20000 --smoke           # B on the 5 smoke layouts
    python scripts/run_trials.py --arms B,C,C-ACT --checkpoint 20000 --eval    # scored trials
    python scripts/run_trials.py --arms B --checkpoint 20000 --layouts S-01    # one layout

Per trial, in one window:
  PLACE   live scene with the layout's ghost. Pieces on their outlines, containers on their dots,
          arm at rest.   space: start   a: ghost blend   s: skip this trial   q: quit
  RUN     the policy drives the arm at 30 Hz for at most 120 s. For C and C-ACT, one Claude call
          on the first scene frame gives the marks (arm_c.marks, as in training) and the rings are
          drawn on every scene frame before the policy sees it; the 120 s include that call.
          e: end now (done, or clearly stuck)   x: void (setup problem; the trial is run again)
  RETURN  the arm goes back to the pose it started from, lifting first. A held piece is
          released there; nothing after the end of the trial counts.
  SCORE   how far it got (0-4; 4 = success), what went wrong if below 4, then Enter to save.

With --eval each layout runs the arms in its preregistered arm_order (A skipped). Trials already
in the results file (same kind, arm and checkpoint) are skipped, so a session can be resumed.
Per trial: runs/<trial_id>/ (scene video as the policy saw it, wrist video, frame0, final frame,
steps.jsonl, summary.json) and one row in results/trials.csv.
"""
import argparse
import csv
import json
import math
import os
import queue
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from arm_c import marks as M  # noqa: E402
from ghost import RIMS, outlines  # noqa: E402

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets import aggregate_pipeline_dataset_features, create_initial_features  # noqa: E402
from lerobot.policies import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference  # noqa: E402
from lerobot.processor import make_default_processors  # noqa: E402
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402
from lerobot.utils.constants import OBS_STR  # noqa: E402
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402

FPS = 30
LIMIT_S = 120.0
RESULTS = REPO / "results" / "trials.csv"
RUNS = REPO / "runs"
SMOLVLA_RENAME = {"observation.images.scene": "observation.images.camera1",
                  "observation.images.wrist": "observation.images.camera2"}
ARMS = {
    "B": {"repo": "ankurcw/wmta_B_smolvla", "rings": False, "rename": SMOLVLA_RENAME},
    "C": {"repo": "ankurcw/wmta_C_smolvla", "rings": True, "rename": SMOLVLA_RENAME},
    "C-ACT": {"repo": "ankurcw/wmta_C-ACT_act", "rings": True, "rename": {}},
}
LIFT_JOINTS = ["shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos"]
RETURN_SPEED = 40.0  # deg/s
REST_PAN = (45.0, 70.0)

PROGRESS = [("0", "Nothing", "never got near the right piece"),
            ("1", "Reached", "gripper within ~3 cm of the piece"),
            ("2", "Holding", "piece lifted in the gripper"),
            ("3", "Over the container", "carried above the right container"),
            ("4", "Inside  =  success", "released inside, gripper open, arm clear")]
FROZE = ("froze", "Froze or wandered", "stopped moving or drifted")
TIMEOUT = ("timeout", "Ran out of time", "still going at 120 s")
OTHER = ("other", "Other", "type a note in the terminal")
REASONS = {
    0: [("wrong_piece", "Went for the wrong piece", "reached for another object"),
        ("missed", "Missed it", "went near it but not within ~3 cm"), FROZE, TIMEOUT, OTHER],
    1: [("grasp", "Grasp failed", "closed but did not lift it"), FROZE, TIMEOUT, OTHER],
    2: [("dropped", "Dropped it", "fell before reaching the container"),
        ("wrong_container", "Wrong container", "carried to the other one"), FROZE, TIMEOUT, OTHER],
    3: [("released_outside", "Released outside", "dropped next to the container"),
        ("rim", "Dropped on the rim", "or bounced out"), FROZE, TIMEOUT, OTHER],
}
FAILED_STEP = {0: "reach", 1: "grasp", 2: "transport", 3: "release"}
FIELDS = ["trial_id", "kind", "arm", "checkpoint", "layout_id", "condition", "instruction", "void",
          "success", "progress", "reason", "failed_step", "note", "duration_s", "ended_by",
          "marks_grasp", "marks_release", "marks_attempts", "marks_latency_s",
          "infer_ms_median", "infer_ms_max", "late_ticks", "ticks", "started_at"]

# ---------------------------------------------------------------- look
W_LIVE, W_PANEL, H = 640, 420, 480
BLUE, BLACK, GREY, WHITE, RED = (20, 110, 200), (20, 20, 20), (140, 140, 140), (255, 255, 255), (200, 30, 30)  # RGB
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, t, xy, s=0.6, c=BLACK, th=1):
    cv2.putText(img, t, xy, FONT, s, c, th, cv2.LINE_AA)


class Window:
    """One OpenCV window: a 640x480 image on the left, a panel on the right. Keys and clicks."""

    def __init__(self, scale):
        self.name, self.scale, self.click, self.boxes = "trials", scale, None, []
        cv2.namedWindow(self.name)
        cv2.setMouseCallback(self.name, self._mouse)

    def _mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONUP:
            x, y = x / self.scale, y / self.scale
            for key, (x0, y0, x1, y1) in self.boxes:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.click = key

    def show(self, left_rgb, panel, wait_ms=1):
        canvas = np.hstack([left_rgb, panel])
        if self.scale != 1:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(self.name, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        k = cv2.waitKey(wait_ms)
        if self.click is not None:
            k, self.click = self.click, None
        return k

    def panel(self, head, title, sub="", options=(), sel=None, footer="", lines=(), kv=()):
        """Panel with a header, a title, optional option buttons (key, label, hint) and text lines."""
        p = np.full((H, W_PANEL, 3), 255, np.uint8)
        self.boxes = []
        put(p, head, (16, 26), 0.5, GREY)
        put(p, title, (16, 64), 0.8, BLACK, 2)
        if sub:
            put(p, sub, (16, 90), 0.5, GREY)
        y = 112
        for i, (key, label, hint) in enumerate(options):
            on = sel == key
            cv2.rectangle(p, (14, y), (406, y + 52), BLUE if on else (215, 215, 215), -1 if on else 1)
            cv2.rectangle(p, (24, y + 10), (56, y + 42), WHITE if on else (240, 240, 240), -1)
            put(p, str(i if options is PROGRESS_OPTS else i + 1), (33, y + 34), 0.7, BLUE if on else BLACK, 2)
            put(p, label, (70, y + 24), 0.62, WHITE if on else BLACK, 2 if on else 1)
            if hint:
                put(p, hint, (70, y + 44), 0.45, (235, 235, 235) if on else GREY)
            self.boxes.append((ord(str(i if options is PROGRESS_OPTS else i + 1)), (14, y, 406, y + 52)))
            y += 60
        for text, s, c, th in lines:
            put(p, text, (16, y + 10), s, c, th)
            y += int(34 * s / 0.6)
        for label, value in kv:  # label grey, value bold, in two columns
            put(p, label, (16, y + 30), 0.6, GREY)
            put(p, value, (150, y + 30), 0.75, BLACK, 2)
            y += 46
        if footer:
            put(p, footer, (16, 466), 0.5, GREY)
        return p


PROGRESS_OPTS = PROGRESS


# ---------------------------------------------------------------- robot and policies

def connect_robot(args):
    cams = {"scene": OpenCVCameraConfig(index_or_path=args.scene_cam, fps=FPS, width=640, height=480, fourcc="MJPG"),
            "wrist": OpenCVCameraConfig(index_or_path=args.wrist_cam, fps=FPS, width=640, height=480, fourcc="MJPG")}
    robot = SO101Follower(SO101FollowerConfig(port=args.follower_port, id="follower", cameras=cams))
    robot.connect()
    return robot


def observe(robot):
    """get_observation, retrying for ~2 s if a camera frame is late (as in record_demos.py)."""
    for _ in range(40):
        try:
            return robot.get_observation()
        except TimeoutError:
            time.sleep(0.05)
    raise TimeoutError("a camera has sent no new frame for about 2 s")


def joints(obs):
    return {k: float(v) for k, v in obs.items() if k.endswith(".pos")}


def drive(robot, target, speed=RETURN_SPEED):
    cur = joints(observe(robot))
    span = max(abs(target[k] - cur[k]) for k in target)
    n = max(1, math.ceil(span / speed * FPS))
    for i in range(1, n + 1):
        robot.send_action({k: cur[k] + (target.get(k, cur[k]) - cur[k]) * i / n for k in cur})
        time.sleep(1 / FPS)
    time.sleep(0.4)


def return_to(robot, start):
    """Lift (shoulder, elbow, wrist flex to their start values), then pan, roll and gripper."""
    cur = joints(observe(robot))
    drive(robot, {**cur, **{k: start[k] for k in LIFT_JOINTS}})
    drive(robot, start)


class Policy:
    def __init__(self, arm, step, device):
        from huggingface_hub import snapshot_download
        self.arm, self.cfg, self.step = arm, ARMS[arm], step
        sub = f"checkpoints/{step:06d}"
        local = snapshot_download(self.cfg["repo"], allow_patterns=[f"{sub}/*"])
        path = os.path.join(local, sub)
        assert os.path.exists(os.path.join(path, "config.json")), f"{self.cfg['repo']} has no {sub}"
        pcfg = PreTrainedConfig.from_pretrained(path)
        pcfg.pretrained_path, pcfg.device = path, device
        self.policy = get_policy_class(pcfg.type).from_pretrained(path, config=pcfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=pcfg, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": self.cfg["rename"]}})
        self.device = torch.device(device)
        self.n_steps = int(pcfg.n_action_steps)
        self.queue = []
        print(f"loaded {arm}: {self.cfg['repo']} {sub} ({pcfg.type}) on {device}")

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        self.queue = []

    def needs_chunk(self):
        return not self.queue

    def act(self, frame, task, features, robot_type):
        """The next action. A new chunk (n_action_steps actions, as select_action would queue them)
        is computed only when the previous one is used up, so the camera frames are prepared for
        the model only on those ticks; every other tick just takes the next queued action."""
        if not self.queue:
            with torch.inference_mode():
                obs = prepare_observation_for_inference(dict(frame), self.device, task, robot_type)
                chunk = self.policy.predict_action_chunk(self.pre(obs))[:, : self.n_steps]
                acts = self.post(chunk).float().cpu()[0]
            self.queue = [make_robot_action(a, features) for a in acts]
        return {k: float(v) for k, v in self.queue.pop(0).items()}

    def warm_up(self, frame, task, features, robot_type):
        """One full call before any trial: the first call on the Mac's GPU is several times slower."""
        t = time.perf_counter()
        self.reset()
        self.act(frame, task, features, robot_type)
        self.reset()
        print(f"warmed up {self.arm}: first call {time.perf_counter() - t:.1f} s")


def dataset_features(robot):
    t_proc, _, o_proc = make_default_processors()
    return combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=t_proc, initial_features=create_initial_features(action=robot.action_features), use_videos=True),
        aggregate_pipeline_dataset_features(
            pipeline=o_proc, initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True))


class VideoWriter:
    """Writes scene and wrist mp4s in a background thread so the control loop keeps its pace."""

    def __init__(self, folder):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.w = {k: cv2.VideoWriter(str(folder / f"{k}.mp4"), fourcc, FPS, (640, 480)) for k in ("scene", "wrist")}
        self.q, self.t = queue.Queue(), threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while (item := self.q.get()) is not None:
            for k, img in item.items():
                self.w[k].write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def add(self, scene, wrist):
        self.q.put({"scene": scene, "wrist": wrist})

    def close(self):
        self.q.put(None)
        self.t.join()
        for w in self.w.values():
            w.release()


# ---------------------------------------------------------------- phases

def ghost(live, ref, cs, w):
    view = cv2.addWeighted(ref, w, live, 1 - w, 0)
    cv2.drawContours(view, cs, -1, BLUE, 1, cv2.LINE_AA)
    for u, v, a, b in RIMS.values():
        cv2.ellipse(view, (round(u), round(v)), (round(a), round(b)), 0, 0, 360, BLUE, 1, cv2.LINE_AA)
    return view


def place(win, robot, L, arm, k, n, base):
    """Returns 'start', 'skip' or 'quit'."""
    ref = cv2.cvtColor(cv2.imread(str(REPO / L["image"])), cv2.COLOR_BGR2RGB)
    cs = outlines(cv2.cvtColor(ref, cv2.COLOR_RGB2BGR), base)
    w = 0.5
    while True:
        obs = observe(robot)
        pan = obs["shoulder_pan.pos"]
        warn = [] if REST_PAN[0] <= pan <= REST_PAN[1] else \
            [(f"base at {pan:.0f} deg; rest is {REST_PAN[0]:.0f}-{REST_PAN[1]:.0f}", 0.55, RED, 1)]
        p = win.panel(f"{arm}  |  {L['layout_id']}  |  trial {k} of {n}", "Place the layout",
                      lines=[(t, 0.75, BLACK, 2) for t in wrap(L["instruction"], 24)] + [("", 0.4, GREY, 1)] + warn,
                      footer="space start   a blend   s skip   q quit")
        key = win.show(ghost(obs["scene"], ref, cs, w), p) & 0xFF
        if key == ord(" "):
            return "start"
        if key == ord("a"):
            w = {0.5: 0.25, 0.25: 0.0, 0.0: 0.5}[w]
        if key == ord("s"):
            return "skip"
        if key == ord("q"):
            return "quit"


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    return lines + [line]


def run(win, robot, pol, L, head, features, api, folder, state):
    """One trial. Returns a dict for the results row (without the score)."""
    pol.reset()
    obs = observe(robot)
    start = state["start"] = joints(obs)  # main returns the arm here even if this is interrupted
    frame0 = obs["scene"].copy()
    t0 = time.time()
    info = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "void": False}
    marks = None
    cv2.imwrite(str(folder / "frame0.jpg"), cv2.cvtColor(frame0, cv2.COLOR_RGB2BGR))
    if pol.cfg["rings"]:
        win.show(frame0, win.panel(head, "Asking Claude for marks...", footer="(up to 3 attempts)"), 1)
        try:
            marks = M.get_marks(frame0, L["instruction"], api)
        except M.NoMarks as e:
            info.update(ended_by="no_marks", duration_s=round(time.time() - t0, 1), note=str(e)[:300])
            return info, start, frame0
        info.update(marks_grasp=marks["grasp"], marks_release=marks["release"],
                    marks_attempts=marks["attempts"], marks_latency_s=marks["latency_s"])
        cv2.imwrite(str(folder / "frame0_marked.jpg"), cv2.cvtColor(M.draw(frame0, marks), cv2.COLOR_RGB2BGR))
    _, _, o_proc = make_default_processors()
    video, log = VideoWriter(folder), open(folder / "steps.jsonl", "w")
    infer_ms, late, ticks, ended_by, view = [], 0, 0, "time", frame0
    try:
        while True:
            tick = time.perf_counter()
            obs = observe(robot)
            if marks:
                obs["scene"] = M.draw(obs["scene"], marks)
            new_chunk = pol.needs_chunk()
            frame = build_dataset_frame(features, o_proc(obs), prefix=OBS_STR) if new_chunk else None
            ti = time.perf_counter()
            action = pol.act(frame, L["instruction"], features, robot.name)
            tick_ms = (time.perf_counter() - ti) * 1000
            if new_chunk:
                infer_ms.append(tick_ms)
            robot.send_action(action)
            video.add(obs["scene"], obs["wrist"])
            el = time.time() - t0
            log.write(json.dumps({"t": round(el, 3), "infer_ms": round(tick_ms, 1), "new_chunk": new_chunk,
                                  "state": joints(obs), "action": {k: round(float(v), 3) for k, v in action.items()}}) + "\n")
            view, ticks = obs["scene"], ticks + 1
            key = -1
            if ticks % 2 == 0:
                p = win.panel(head, f"Running   {el:5.1f} s", lines=[(t, 0.6, BLACK, 1) for t in wrap(L["instruction"], 30)],
                              footer="e end now   x void (setup problem)")
                key = win.show(view, p) & 0xFF
            if key == ord("e"):
                ended_by = "key"
                break
            if key == ord("x"):
                ended_by, info["void"] = "void", True
                break
            if el >= LIMIT_S:
                break
            spare = 1 / FPS - (time.perf_counter() - tick)
            if spare < 0:
                late += 1
            precise_sleep(max(spare, 0))
    finally:
        video.close()
        log.close()
    info.update(ended_by=ended_by, duration_s=round(time.time() - t0, 1), ticks=ticks, late_ticks=late,
                infer_ms_median=round(statistics.median(infer_ms), 1) if infer_ms else "",
                infer_ms_max=round(max(infer_ms), 1) if infer_ms else "")
    return info, start, view


def score(win, head, final, info):
    """The three scoring screens. Returns (progress, reason, note)."""
    if info.get("ended_by") == "no_marks":
        prog, reason, note = 0, "no_marks", info.get("note", "")
        stage = 2
    else:
        prog, reason, note, stage = None, None, "", 0
    while True:
        if stage == 0:
            p = win.panel(head, "How far did it get?", "the furthest step it reached", PROGRESS_OPTS,
                          sel=None if prog is None else str(prog), footer="press a key or click")
            key = win.show(final, p, 0) & 0xFF
            if ord("0") <= key <= ord("4"):
                prog = key - ord("0")
                stage, reason = (2, None) if prog == 4 else (1, None)
        elif stage == 1:
            opts = REASONS[prog]
            p = win.panel(head, "What went wrong?", f"after {PROGRESS[prog][1]}", opts,
                          sel=reason, footer="press a key or click   |   backspace: back")
            key = win.show(final, p, 0) & 0xFF
            if key in (8, 127):
                stage = 0
            elif ord("1") <= key < ord("1") + len(opts):
                reason = opts[key - ord("1")][0]
                if reason == "other":
                    note = input("note for this trial: ").strip()
                stage = 2
        else:
            label = dict((r[0], r[1]) for rs in REASONS.values() for r in rs).get(reason, reason or "-")
            kv = [("Progress", f"{prog}  {PROGRESS[prog][1].split('  =')[0]}"), ("Success", "yes" if prog == 4 else "no")]
            if prog < 4:
                kv.append(("Went wrong", "no marks from Claude" if reason == "no_marks" else label))
            if note:
                kv.append(("Note", note[:28]))
            p = win.panel(head, "Save this score?", kv=kv, footer="Enter: save and next   |   Backspace: change")
            key = win.show(final, p, 0) & 0xFF
            if key in (13, 10):
                return prog, reason or "", note
            if key in (8, 127) and reason != "no_marks":
                stage = 0 if prog == 4 else 1


# ---------------------------------------------------------------- session

def done_trials():
    if not RESULTS.exists():
        return []
    return list(csv.DictReader(open(RESULTS)))


def append(row):
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="comma-separated: B, C, C-ACT")
    ap.add_argument("--checkpoint", type=int, required=True, help="training step, e.g. 20000")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true", help="the 5 smoke layouts (layouts/smoke.json)")
    g.add_argument("--eval", action="store_true", help="the 30 evaluation layouts, scored")
    g.add_argument("--layouts", help="comma-separated layout ids (kind 'dev': not part of any result)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--scale", type=float, default=1.4, help="window size")
    ap.add_argument("--follower-port", default="/dev/tty.usbmodem5B141148491")
    ap.add_argument("--scene-cam", type=int, default=0)
    ap.add_argument("--wrist-cam", type=int, default=1)
    args = ap.parse_args()
    os.chdir(REPO)

    arms = [a.strip() for a in args.arms.split(",")]
    assert all(a in ARMS for a in arms), f"arms must be among {list(ARMS)}"
    main_layouts = json.load(open("layouts/layouts.json"))
    base = cv2.imread(main_layouts["meta"]["base_image"])
    if args.smoke:
        kind, layouts = "smoke", json.load(open("layouts/smoke.json"))["layouts"]
    else:
        every = {L["layout_id"]: L for L in main_layouts["layouts"]}
        if os.path.exists("layouts/smoke.json"):
            every.update({L["layout_id"]: L for L in json.load(open("layouts/smoke.json"))["layouts"]})
        if args.eval:
            kind, layouts = "scored", [L for L in main_layouts["layouts"] if L["set"] == "eval"]
        else:
            kind, layouts = "dev", [every[x.strip()] for x in args.layouts.split(",")]
    plan = [(L, a) for L in layouts for a in (L["arm_order"] if args.eval else arms) if a in arms]
    have = {(r["layout_id"], r["arm"]) for r in done_trials()
            if r["kind"] == kind and r["checkpoint"] == str(args.checkpoint) and r["void"] != "True"}
    todo = plan if kind == "dev" else [(L, a) for L, a in plan if (L["layout_id"], a) not in have]
    print(f"{kind}: {len(plan)} trials planned, {len(plan) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    policies = {a: Policy(a, args.checkpoint, args.device) for a in arms}
    api = M.client() if any(ARMS[a]["rings"] for a in arms) else None
    robot = connect_robot(args)
    features = dataset_features(robot)
    _, _, o_proc = make_default_processors()
    obs = observe(robot)
    for a, pol in policies.items():
        pol.warm_up(build_dataset_frame(features, o_proc(obs), prefix=OBS_STR), "warm up", features, robot.name)
    win = Window(args.scale)
    k, state = 0, {}
    try:
        while k < len(todo):
            L, arm = todo[k]
            head = f"{arm}  |  {L['layout_id']}  |  trial {k + 1} of {len(todo)}"
            what = place(win, robot, L, arm, k + 1, len(todo), base)
            if what == "quit":
                break
            if what == "skip":
                k += 1
                continue
            n = 1
            while (RUNS / f"{kind}_{arm}_{L['layout_id']}_ck{args.checkpoint // 1000}k_{n}").exists():
                n += 1
            trial_id = f"{kind}_{arm}_{L['layout_id']}_ck{args.checkpoint // 1000}k_{n}"
            folder = RUNS / trial_id
            folder.mkdir(parents=True)
            info, start, final = run(win, robot, policies[arm], L, head, features, api, folder, state)
            cv2.imwrite(str(folder / "final.jpg"), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
            win.show(final, win.panel(head, "Returning to rest...", footer=""), 1)
            return_to(robot, start)
            state.clear()
            row = {"trial_id": trial_id, "kind": kind, "arm": arm, "checkpoint": args.checkpoint,
                   "layout_id": L["layout_id"], "condition": L["condition"], "instruction": L["instruction"], **info}
            if info["void"]:
                append(row)
                print(f"{trial_id}: void; it will be run again")
                continue  # same (layout, arm) again
            prog, reason, note = score(win, head, final, info)
            step = "" if prog == 4 else {"wrong_piece": "perception", "froze": "freeze", "no_marks": "perception"}.get(reason, FAILED_STEP[prog])
            row.update(success=prog == 4, progress=prog, reason=reason, failed_step=step, note=note or info.get("note", ""))
            append(row)
            json.dump(row, open(folder / "summary.json", "w"), indent=1, default=str)
            print(f"{trial_id}: progress {prog}{' (success)' if prog == 4 else ', ' + reason}"
                  f", {info.get('duration_s')} s, inference median {info.get('infer_ms_median')} ms"
                  f" max {info.get('infer_ms_max')} ms, late ticks {info.get('late_ticks')}/{info.get('ticks')}")
            k += 1
    finally:
        if state.get("start"):  # interrupted mid-trial (Ctrl-C or an error): fold the arm before torque goes
            print("returning the arm to its start pose before disconnecting...")
            try:
                return_to(robot, state["start"])
            except Exception as e:
                print(f"could not return the arm: {e}")
        cv2.destroyAllWindows()
        robot.disconnect()
    print(f"results: {RESULTS.relative_to(REPO)}")


if __name__ == "__main__":
    main()
