"""Run and score trials of the learned arms (B, C, C-ACT) on the robot.

    python scripts/run_trials.py --arms B --checkpoint 20000 --smoke           # B on the 5 smoke layouts
    python scripts/run_trials.py --arms B,C,C-ACT --checkpoint B=20000,C=20000,C-ACT=30000 --eval
    python scripts/run_trials.py --arms B --checkpoint 20000 --layouts S-01 --server 13.x.x.x
                                       # model computed on a GPU machine running scripts/policy_server.py

Per trial, in one window:
  PLACE   live scene with the layout's ghost. Pieces on their outlines, containers on their dots,
          arm at the demonstrations' start pose (calib/start_pose_demos.json; the arm is driven
          there when the session starts and after every trial).   space: start   a: ghost blend   s: skip this trial   q: quit
  RUN     the policy drives the arm at 30 Hz for at most 120 s. The next chunk of actions is
          computed in the background while the current one plays (see Policy), so the arm does
          not stop for inference; any stall is logged per trial. For C and C-ACT, one Claude call
          on the first scene frame gives the marks (arm_c.marks, as in training) and the rings are
          drawn on every scene frame before the policy sees it; the 120 s include that call.
          e: end now (done, or clearly stuck)   x: void (setup problem; the trial is run again)
          The trial also ends by itself once the arm has reached out (shoulder lift or elbow) and
          then stayed settled near its start pose for 3 s (see AUTO_END_*), or at 120 s.
  RETURN  the arm goes back to the start pose, lifting first; a held piece is released there
          (the gripper opens, then closes). Nothing after the end of the trial counts.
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
import multiprocessing as mp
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
REPLAN_AT = 30  # ask for the next chunk, in the background, when this many queued actions (1 s) are left
# Automatic end: the policies never learned to stop, so a trial ends by itself once the arm has
# reached out and come back to rest. Revised 6 Dec (PREREG deviation 12) from the 3-4 Dec trials:
# "reached out" counts only the shoulder lift and the elbow (a swaying base alone ended one trial
# that never left rest), and "back at rest" ignores the wrist roll and the gripper, which a policy
# often leaves 13-20 units from where they started (two trials sat at rest for 100 s without ending).
# During the task the lift and elbow move 50 to 130 units; at rest the joints jitter within about
# 2.3 units over 3 s, the base within about 7.5.
AUTO_END_AWAY_JOINTS = ["shoulder_lift.pos", "elbow_flex.pos"]
AUTO_END_AWAY = 20.0      # one of these must first have moved at least this far from its start value
AUTO_END_REST_JOINTS = ["shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos"]
AUTO_END_NEAR = 10.0      # then each of these back within this of its start value
AUTO_END_STILL = 4.0      # and none of them ranging more than this over the window
AUTO_END_PAN_NEAR = 15.0  # the base back within this of its start value
AUTO_END_PAN_STILL = 8.0  # and not ranging more than this
AUTO_END_WINDOW_S = 3.0   # how long it must stay settled
AUTO_END_MIN_S = 5.0      # never in the first 5 s of a trial
# A new chunk replaces the queue gradually: over its first BLEND_TICKS actions it is mixed with the
# actions the previous chunk planned for the same ticks, its weight rising linearly from
# 1/(BLEND_TICKS+1) to 1 (deviation 12; before, the switch was immediate and the arm jolted).
BLEND_TICKS = 10
START_POSE = json.load(open(Path(__file__).resolve().parent.parent / "calib" / "start_pose_demos.json"))["pose"]
RELEASE_OPEN = 30.0       # gripper opening used to drop a held piece at the end of a trial
RESULTS = REPO / "results" / "trials.csv"
RUNS = REPO / "runs"
SMOLVLA_RENAME = {"observation.images.scene": "observation.images.camera1",
                  "observation.images.wrist": "observation.images.camera2"}
ARMS = {
    # the retrained models (deviation 12); the first ones are in the same repo names without "_r2"
    "B": {"repo": "ankurcw/wmta_B_smolvla_r2", "rings": False, "rename": SMOLVLA_RENAME},
    "C": {"repo": "ankurcw/wmta_C_smolvla_r2", "rings": True, "rename": SMOLVLA_RENAME},
    "C-ACT": {"repo": "ankurcw/wmta_C-ACT_act_r2", "rings": True, "rename": {}},
    # deviation 15: arm C's trained policy, with the two points from a small VLM on the model server
    "C-Q": {"repo": "ankurcw/wmta_C_smolvla_r2", "rings": True, "rename": SMOLVLA_RENAME, "pointer": "qwen3vl-2b"},
    # Study 3 (PREREG_STUDY3.md): the two missing cells of trained-with-rings x used-with-rings
    # B-R: B's policy (trained without rings) shown C-Q's frozen Study 2 rings (layouts/study3_marks.json)
    "B-R": {"repo": "ankurcw/wmta_B_smolvla_r2", "rings": True, "rename": SMOLVLA_RENAME, "saved_marks": "layouts/study3_marks.json"},
    # C-0: C's policy (trained with rings) shown no rings
    "C-0": {"repo": "ankurcw/wmta_C_smolvla_r2", "rings": False, "rename": SMOLVLA_RENAME},
    # exploratory check after Study 3 (kind 'dev', counts for nothing): B's policy with only the magenta
    # object ring from the same frozen marks, no container ring
    "B-R1": {"repo": "ankurcw/wmta_B_smolvla_r2", "rings": True, "rename": SMOLVLA_RENAME,
             "saved_marks": "layouts/study3_marks.json", "only": "grasp"},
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
# Study 2 (G1, G2): which object the gripper went for first, before anything else (PREREG_STUDY2, right choice)
FIRST = [("asked", "The one asked for", "its first approach was to the asked object"),
         ("other", "Another object", "its first approach was to a different object"),
         ("none", "None", "never went for any object")]
FIELDS = ["trial_id", "kind", "arm", "checkpoint", "model_on", "layout_id", "condition", "instruction", "void",
          "success", "progress", "reason", "failed_step", "note", "duration_s", "ended_by",
          "marks_grasp", "marks_release", "marks_attempts", "marks_latency_s",
          "infer_ms_median", "infer_ms_max", "chunks", "skipped_median", "stall_ticks", "stall_ms_total",
          "late_ticks", "ticks", "started_at", "start_dev", "model_repo", "marks_model", "first_choice"]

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
        try:  # macOS often opens OpenCV windows behind the Terminal
            cv2.setWindowProperty(self.name, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass
        cv2.setMouseCallback(self.name, self._mouse)
        print("the 'trials' window is open; if you can't see it, Cmd-Tab to Python. Quit with q there, not Ctrl-C")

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
    return SO101Follower(SO101FollowerConfig(port=args.follower_port, id="follower", cameras=cams))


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


def return_to(robot, target, release=False):
    """Lift (shoulder, elbow, wrist flex to their target values), then pan and roll with the gripper
    as it is; with release, open the gripper (dropping a held piece) before closing it to its target."""
    cur = joints(observe(robot))
    drive(robot, {**cur, **{k: target[k] for k in LIFT_JOINTS}})
    grip = joints(observe(robot))["gripper.pos"]
    drive(robot, {**target, "gripper.pos": grip})
    if release:
        drive(robot, {**target, "gripper.pos": max(grip, RELEASE_OPEN)})
        time.sleep(0.5)
    drive(robot, target)


class LocalPolicy:
    """The trained policy and its processors, loaded in the current process."""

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
        print(f"loaded {arm}: {self.cfg['repo']} {sub} ({pcfg.type}) on {device}")

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def infer(self, frame, task, features, robot_type):
        t = time.perf_counter()
        with torch.inference_mode():
            obs = prepare_observation_for_inference(dict(frame), self.device, task, robot_type)
            chunk = self.policy.predict_action_chunk(self.pre(obs))[:, : self.n_steps]
            acts = self.post(chunk).float().cpu()[0]
        acts = [{k: float(v) for k, v in make_robot_action(a, features).items()} for a in acts]
        return acts, (time.perf_counter() - t) * 1000


SERVER_PORT = 8765
JPEG_QUALITY = 95  # camera frames sent to a remote model server are JPEG-compressed at this quality


def server_key():
    """Shared secret for the model server (both ends): $WMTA_KEY or ~/.config/who-moves-the-arm/server_key."""
    key = os.environ.get("WMTA_KEY")
    path = Path.home() / ".config" / "who-moves-the-arm" / "server_key"
    if not key and path.exists():
        key = path.read_text().strip()
    assert key, "set WMTA_KEY or write the key to ~/.config/who-moves-the-arm/server_key"
    return key.encode()


def pack_frame(frame):
    """JPEG-compress the camera images of a frame for the network; the rest is unchanged."""
    out = {}
    for k, v in frame.items():
        if k.startswith("observation.images"):
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            out[k] = ("jpg", buf.tobytes())
        else:
            out[k] = v
    return out


def unpack_frame(frame):
    out = {}
    for k, v in frame.items():
        if isinstance(v, tuple) and v and v[0] == "jpg":
            out[k] = cv2.cvtColor(cv2.imdecode(np.frombuffer(v[1], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        else:
            out[k] = v
    return out


def parse_checkpoints(text, arms):
    """'20000' (every arm) or 'B=20000,C=20000,C-ACT=30000' -> {arm: step}."""
    if "=" not in text:
        return {a: int(text) for a in arms}
    steps = {k.strip(): int(v) for k, v in (p.split("=") for p in text.split(","))}
    missing = [a for a in arms if a not in steps]
    assert not missing, f"no checkpoint given for {missing}"
    return steps


def _policy_worker(arm, step, device, features, conn):
    """Runs in its own process, so the model never waits for the control loop's Python code."""
    pol = LocalPolicy(arm, step, device)
    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        if msg[0] == "infer":
            conn.send(("acts", pol.infer(msg[1], msg[2], features, msg[3])))
        elif msg[0] == "reset":
            pol.reset()
            conn.send(("ok", None))
        else:
            break


class Policy:
    """Control-loop side of one policy; the model itself runs in a worker process.

    The first chunk of a trial is computed before the arm moves. After that, when REPLAN_AT
    actions are left, the next chunk is requested with the current frame and computed while the
    arm keeps playing the queue; when it arrives, the actions it planned for the ticks that passed
    meanwhile are skipped and the rest replace the queue. If the queue runs dry first, the arm
    holds and the stall is logged (as in LeRobot's async inference)."""

    def __init__(self, arm, step, device, features, server=None):
        self.arm, self.cfg, self.step, self.remote = arm, ARMS[arm], step, server is not None
        if self.remote:  # the model runs on a GPU machine (scripts/policy_server.py)
            from multiprocessing.connection import Client
            host, _, port = server.partition(":")
            self.conn, self.proc = Client((host, int(port or SERVER_PORT)), authkey=server_key()), None
            self.conn.send(("hello", arm, step, features))
            kind, info = self.conn.recv()
            assert kind == "ready", f"model server: {info}"
            print(f"connected to the model server for {arm} (checkpoint {step}): {info}")
        else:
            ctx = mp.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_policy_worker, args=(arm, step, device, features, child), daemon=True)
            self.proc.start()
            self.conn.recv()  # wait until the model is loaded
        self.pending, self.sent_at = False, 0.0
        self.queue, self.tick, self.launch_tick, self.chunks = [], 0, 0, []

    def _call(self, *msg):
        self.conn.send(msg)
        return self.conn.recv()[1]

    def reset(self):
        self.finish()
        self._call("reset")
        self.queue, self.tick, self.launch_tick, self.chunks = [], 0, 0, []

    def wants_frame(self):
        return not self.chunks or (not self.pending and len(self.queue) <= REPLAN_AT)

    def give_frame(self, frame, task, robot_type):
        if self.remote:
            frame = pack_frame(frame)
        if not self.chunks:  # first chunk of the trial: computed now, before the arm moves
            t = time.perf_counter()
            self.queue, ms = self._call("infer", frame, task, robot_type)
            self.chunks.append({"launch": 0, "arrive": 0, "ms": round(ms, 1), "skipped": 0, "stall_ms": 0.0,
                                "round_trip_ms": round((time.perf_counter() - t) * 1000, 1)})
        else:
            self.sent_at = time.perf_counter()
            self.conn.send(("infer", frame, task, robot_type))
            self.pending, self.launch_tick = True, self.tick

    def next_action(self):
        """The action for this tick, and how long the arm had to wait for it (ms)."""
        stall = 0.0
        if self.pending and (self.conn.poll() or not self.queue):
            t = time.perf_counter()
            acts, ms = self.conn.recv()[1]
            stall = (time.perf_counter() - t) * 1000 if not self.queue else 0.0
            self.pending = False
            d = self.tick - self.launch_tick  # ticks played since the frame it was computed from
            new = acts[d:] if d < len(acts) else acts[-1:]
            for i in range(min(BLEND_TICKS, len(new), len(self.queue))):  # fade from the old plan to the new
                w = (i + 1) / (BLEND_TICKS + 1)
                new[i] = {k: w * new[i][k] + (1 - w) * self.queue[i][k] for k in new[i]}
            self.queue = new
            self.chunks.append({"launch": self.launch_tick, "arrive": self.tick, "ms": round(ms, 1),
                                "skipped": d, "stall_ms": round(stall, 1),
                                "round_trip_ms": round((time.perf_counter() - self.sent_at) * 1000, 1)})
        self.tick += 1
        return self.queue.pop(0), stall

    def point(self, rgb, instruction):
        """Arm C-Q: the small VLM's marks for this frame, computed on the model server (raises M.NoMarks)."""
        assert self.remote and not self.pending
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        t = time.time()
        self.conn.send(("point", ("jpg", buf.tobytes()), instruction))
        kind, out = self.conn.recv()
        if kind != "marks":
            raise M.NoMarks(out)
        out["latency_s"] = round(time.time() - t, 2)  # wall clock from here, network included
        return out

    def finish(self):
        """Wait for a request still running when the trial ended; its actions are not used."""
        if self.pending:
            self.conn.recv()
            self.pending = False

    def warm_up(self, frame, task, robot_type):
        """Two full calls before any trial: the first call on the Mac's GPU is several times slower."""
        if self.remote:
            frame = pack_frame(frame)
        _, ms = self._call("infer", frame, task, robot_type)
        t = time.perf_counter()
        _, ms2 = self._call("infer", frame, task, robot_type)
        rt = time.perf_counter() - t
        self.reset()
        print(f"warmed up {self.arm}: first call {ms / 1000:.1f} s, then {ms2 / 1000:.2f} s per chunk"
              + (f", {rt:.2f} s round trip from here" if self.remote else ""))

    def close(self):
        try:
            self.conn.send(("stop",))
            if self.remote:
                self.conn.close()
        except Exception:
            pass
        if self.proc is not None:
            self.proc.join(timeout=5)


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

def ghost(live, ref, cs, w, rims=RIMS):
    view = cv2.addWeighted(ref, w, live, 1 - w, 0)
    cv2.drawContours(view, cs, -1, BLUE, 1, cv2.LINE_AA)
    for u, v, a, b in rims.values():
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
        key = win.show(ghost(obs["scene"], ref, cs, w, L.get("rims", RIMS)), p) & 0xFF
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


def draw_rings(cfg, rgb, marks):
    """The arm's rings on a copy of the frame: both, as in training, or only the object ring ("only": "grasp")."""
    if cfg.get("only") == "grasp":
        out = np.ascontiguousarray(rgb).copy()
        gu, gv = (int(round(x)) for x in marks["grasp"])
        cv2.circle(out, (gu, gv), M.GRASP_RADIUS, M.GRASP_RGB, M.THICKNESS, M.LINE_TYPE)
        return out
    return M.draw(rgb, marks)


def saved_marks(path, layout_id):
    """Study 3, arm B-R: the frozen rings for this layout (raises M.NoMarks if there are none)."""
    m = json.load(open(REPO / path))["marks"].get(layout_id)
    if not m:
        raise M.NoMarks(f"no saved marks for {layout_id} in {path}")
    return {"grasp": m["grasp"], "release": m["release"], "attempts": 0, "latency_s": 0.0,
            "model": f"saved: {m['model']} from {m['from_trial']}"}


def run(win, robot, pol, L, head, features, api, folder, state, opts):
    """One trial. Returns a dict for the results row (without the score)."""
    pol.reset()
    obs = observe(robot)
    start = joints(obs)
    state["start"] = START_POSE  # main returns the arm there even if this is interrupted
    frame0 = obs["scene"].copy()
    t0 = time.time()
    info = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "void": False,
            "start_dev": round(max(abs(start[k] - START_POSE[k]) for k in START_POSE), 1)}  # how far from the start pose
    marks = None
    cv2.imwrite(str(folder / "frame0.jpg"), cv2.cvtColor(frame0, cv2.COLOR_RGB2BGR))
    if pol.cfg["rings"]:
        small, saved = pol.cfg.get("pointer"), pol.cfg.get("saved_marks")
        if not saved:
            win.show(frame0, win.panel(head, f"Asking {small or 'Claude'} for marks...",
                                       footer="(1 attempt)" if small else "(up to 3 attempts)"), 1)
        try:
            if saved:
                marks = saved_marks(saved, L["layout_id"])
            else:
                marks = pol.point(frame0, L["instruction"]) if small else M.get_marks(frame0, L["instruction"], api)
        except M.NoMarks as e:
            info.update(ended_by="no_marks", duration_s=round(time.time() - t0, 1), note=str(e)[:300])
            return info, start, frame0
        info.update(marks_grasp=marks["grasp"], marks_release=marks["release"],
                    marks_attempts=marks["attempts"], marks_latency_s=marks["latency_s"], marks_model=marks["model"])
        cv2.imwrite(str(folder / "frame0_marked.jpg"), cv2.cvtColor(draw_rings(pol.cfg, frame0, marks), cv2.COLOR_RGB2BGR))
    _, _, o_proc = make_default_processors()
    video, log = (VideoWriter(folder) if opts.video else None), open(folder / "steps.jsonl", "w")
    late, ticks, stall_ticks, ended_by, view = 0, 0, 0, "time", frame0
    moved_away, recent = False, []  # recent: (time, joint vector) over the last AUTO_END_WINDOW_S
    try:
        while True:
            tick = time.perf_counter()
            obs = observe(robot)
            if marks:
                obs["scene"] = draw_rings(pol.cfg, obs["scene"], marks)
            if pol.wants_frame():
                pol.give_frame(build_dataset_frame(features, o_proc(obs), prefix=OBS_STR),
                               L["instruction"], robot.name)
            action, stall_ms = pol.next_action()
            stall_ticks += stall_ms > 0
            robot.send_action(action)
            if video:
                video.add(obs["scene"], obs["wrist"])
            el = time.time() - t0
            log.write(json.dumps({"t": round(el, 3), "tick": pol.tick, "stall_ms": round(stall_ms, 1), "queued": len(pol.queue),
                                  "state": joints(obs), "action": {k: round(float(v), 3) for k, v in action.items()}}) + "\n")
            view, ticks = obs["scene"], ticks + 1
            key = -1
            if ticks % opts.view_every == 0:
                p = win.panel(head, f"Running   {el:5.1f} s", lines=[(t, 0.6, BLACK, 1) for t in wrap(L["instruction"], 30)],
                              footer="e end now   x void (setup problem)")
                key = win.show(view, p) & 0xFF
            if key == ord("e"):
                ended_by = "key"
                break
            if key == ord("x"):
                ended_by, info["void"] = "void", True
                break
            q = {k: float(obs[k]) for k in start}
            moved_away = moved_away or any(abs(q[k] - start[k]) >= AUTO_END_AWAY for k in AUTO_END_AWAY_JOINTS)
            recent = [(tt, v) for tt, v in recent if el - tt <= AUTO_END_WINDOW_S] + [(el, q)]
            if moved_away and el >= AUTO_END_MIN_S and el - recent[0][0] >= AUTO_END_WINDOW_S - 0.1:
                def settled(k, near, still):
                    vals = [v[k] for _, v in recent]
                    return max(abs(x - start[k]) for x in vals) <= near and max(vals) - min(vals) <= still
                if (all(settled(k, AUTO_END_NEAR, AUTO_END_STILL) for k in AUTO_END_REST_JOINTS)
                        and settled("shoulder_pan.pos", AUTO_END_PAN_NEAR, AUTO_END_PAN_STILL)):
                    ended_by = "auto_rest"
                    break
            if el >= LIMIT_S:
                break
            spare = 1 / FPS - (time.perf_counter() - tick)
            if spare < 0:
                late += 1
            precise_sleep(max(spare, 0))
    finally:
        if video:
            video.close()
        log.close()
        pol.finish()
        json.dump(pol.chunks, open(folder / "chunks.json", "w"), indent=1)
    ms = [c["ms"] for c in pol.chunks]
    skipped = [c["skipped"] for c in pol.chunks[1:]]
    info.update(ended_by=ended_by, duration_s=round(time.time() - t0, 1), ticks=ticks, late_ticks=late,
                infer_ms_median=round(statistics.median(ms), 1) if ms else "",
                infer_ms_max=round(max(ms), 1) if ms else "", chunks=len(pol.chunks),
                skipped_median=statistics.median(skipped) if skipped else "", stall_ticks=stall_ticks,
                stall_ms_total=round(sum(c["stall_ms"] for c in pol.chunks), 1))
    return info, start, view


def score(win, head, final, info, ask_first=False):
    """The scoring screens. Returns (progress, reason, note, first_choice); first_choice is '' unless
    ask_first (Study 2's G1 and G2 layouts), when it is asked first."""
    first = ""
    if info.get("ended_by") == "no_marks":
        prog, reason, note = 0, "no_marks", info.get("note", "")
        stage, first = 2, ("none" if ask_first else "")
    else:
        prog, reason, note, stage = None, None, "", (-1 if ask_first else 0)
    while True:
        if stage == -1:
            p = win.panel(head, "What did it go for first?", "its first approach, whatever came later", FIRST,
                          sel=first or None, footer="press a key or click")
            key = win.show(final, p, 0) & 0xFF
            if ord("1") <= key < ord("1") + len(FIRST):
                first, stage = FIRST[key - ord("1")][0], 0
        elif stage == 0:
            p = win.panel(head, "How far did it get?", "the furthest step it reached", PROGRESS_OPTS,
                          sel=None if prog is None else str(prog), footer="press a key or click")
            key = win.show(final, p, 0) & 0xFF
            if key in (8, 127) and ask_first:
                stage = -1
            elif ord("0") <= key <= ord("4"):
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
            kv = ([("First went for", dict((k, l) for k, l, _ in FIRST)[first])] if first else []) + \
                [("Progress", f"{prog}  {PROGRESS[prog][1].split('  =')[0]}"), ("Success", "yes" if prog == 4 else "no")]
            if prog < 4:
                kv.append(("Went wrong", "no marks from Claude" if reason == "no_marks" else label))
            if note:
                kv.append(("Note", note[:28]))
            p = win.panel(head, "Save this score?", kv=kv, footer="Enter: save and next   |   Backspace: change")
            key = win.show(final, p, 0) & 0xFF
            if key in (13, 10):
                return prog, reason or "", note, first
            if key in (8, 127) and reason != "no_marks":
                stage = 0 if prog == 4 else 1


# ---------------------------------------------------------------- session

def done_trials():
    if not RESULTS.exists():
        return []
    return list(csv.DictReader(open(RESULTS)))


def append(row):
    new = not RESULTS.exists()
    if not new:  # an older file with fewer columns: rewrite it once with the current columns
        with open(RESULTS) as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            rows = list(csv.DictReader(open(RESULTS)))
            with open(RESULTS, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="comma-separated: B, C, C-ACT, C-Q, B-R, C-0, B-R1 (C-Q needs --server)")
    ap.add_argument("--checkpoint", required=True, help="training step for every arm (20000), or per arm (B=20000,C-ACT=30000)")
    ap.add_argument("--server", help="host[:port] of scripts/policy_server.py; every arm's model then runs there")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true", help="the 5 smoke layouts (layouts/smoke.json, set 'smoke'; retired ones are skipped)")
    g.add_argument("--eval", action="store_true", help="the 30 evaluation layouts, scored")
    g.add_argument("--study2", action="store_true", help="Study 2's layouts (layouts/study2.json), scored as kind 'study2'")
    g.add_argument("--study3", action="store_true", help="Study 2's layouts again, arms B-R and C-0, scored as kind 'study3'")
    g.add_argument("--layouts", help="comma-separated layout ids (kind 'dev': not part of any result)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--scale", type=float, default=1.4, help="window size")
    ap.add_argument("--view-every", type=int, default=2, help="refresh the window every N control ticks while running")
    ap.add_argument("--no-video", dest="video", action="store_false", help="do not record scene/wrist videos (diagnostics only)")
    ap.add_argument("--follower-port", default="/dev/tty.usbmodem5B141148491")
    ap.add_argument("--scene-cam", type=int, default=0)
    ap.add_argument("--wrist-cam", type=int, default=1)
    args = ap.parse_args()
    os.chdir(REPO)

    arms = [a.strip() for a in args.arms.split(",")]
    assert all(a in ARMS for a in arms), f"arms must be among {list(ARMS)}"
    assert args.server or not any(ARMS[a].get("pointer") for a in arms), "C-Q's pointer runs on the model server: add --server"
    steps = parse_checkpoints(args.checkpoint, arms)
    main_layouts = json.load(open("layouts/layouts.json"))
    base = cv2.imread(main_layouts["meta"]["base_image"])
    if args.smoke:
        kind, layouts = "smoke", [L for L in json.load(open("layouts/smoke.json"))["layouts"] if L["set"] == "smoke"]
    else:
        every = {L["layout_id"]: L for L in main_layouts["layouts"]}
        for extra in ("layouts/smoke.json", "layouts/same_spot.json", "layouts/pilot.json", "layouts/study2.json"):  # dev runs may use these too
            if os.path.exists(extra):
                every.update({L["layout_id"]: L for L in json.load(open(extra))["layouts"]})
        if args.eval:
            kind, layouts = "scored", [L for L in main_layouts["layouts"] if L["set"] == "eval"]
        elif args.study2:
            kind, layouts = "study2", [L for L in json.load(open("layouts/study2.json"))["layouts"] if L["set"] == "study2"]
        elif args.study3:  # same layouts and order; B-R takes B's place in Study 2's arm_order, C-0 takes C-Q's
            kind = "study3"
            layouts = [dict(L, arm_order=[{"B": "B-R", "C-Q": "C-0"}[a] for a in L["arm_order"]])
                       for L in json.load(open("layouts/study2.json"))["layouts"] if L["set"] == "study2"]
        else:
            kind, layouts = "dev", [every[x.strip()] for x in args.layouts.split(",")]
    # arms added after the preregistration (C-Q) are not in a layout's arm_order: they run after the others
    plan = [(L, a) for L in layouts for a in ((L["arm_order"] + [x for x in arms if x not in L["arm_order"]])
                                              if (args.eval or args.study2 or args.study3) else arms) if a in arms]
    have = {(r["layout_id"], r["arm"]) for r in done_trials()
            if r["kind"] == kind and r["checkpoint"] == str(steps[r["arm"]] if r["arm"] in steps else "") and r["void"] != "True"
            and r.get("model_repo") == ARMS.get(r["arm"], {}).get("repo")}  # rows of the first models (no model_repo) never count
    todo = plan if kind == "dev" else [(L, a) for L, a in plan if (L["layout_id"], a) not in have]
    print(f"{kind}: {len(plan)} trials planned, {len(plan) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    robot = connect_robot(args)  # not connected yet: the features only need its configuration
    features = dataset_features(robot)
    policies = {a: Policy(a, steps[a], args.device, features, args.server) for a in arms}
    api = M.client() if any(ARMS[a]["rings"] and not ARMS[a].get("pointer") and not ARMS[a].get("saved_marks")
                            for a in arms) else None
    robot.connect()
    _, _, o_proc = make_default_processors()
    print("moving the arm to the start pose (calib/start_pose_demos.json)...")
    return_to(robot, START_POSE)
    obs = observe(robot)
    for a, pol in policies.items():
        pol.warm_up(build_dataset_frame(features, o_proc(obs), prefix=OBS_STR), "warm up", robot.name)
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
            while (RUNS / f"{kind}_{arm}_{L['layout_id']}_ck{steps[arm] // 1000}k_{n}").exists():
                n += 1
            trial_id = f"{kind}_{arm}_{L['layout_id']}_ck{steps[arm] // 1000}k_{n}"
            folder = RUNS / trial_id
            folder.mkdir(parents=True)
            info, start, final = run(win, robot, policies[arm], L, head, features, api, folder, state, args)
            cv2.imwrite(str(folder / "final.jpg"), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
            win.show(final, win.panel(head, "Returning to the start pose...", footer=""), 1)
            return_to(robot, START_POSE, release=True)
            state.clear()
            row = {"trial_id": trial_id, "kind": kind, "arm": arm, "checkpoint": steps[arm], "model_on": args.server and "server" or "local",
                   "model_repo": ARMS[arm]["repo"],
                   "layout_id": L["layout_id"], "condition": L["condition"], "instruction": L["instruction"], **info}
            if info["void"]:
                append(row)
                print(f"{trial_id}: void; it will be run again")
                continue  # same (layout, arm) again
            prog, reason, note, first = score(win, head, final, info, ask_first=L.get("condition") in ("G1", "G2"))
            step = "" if prog == 4 else {"wrong_piece": "perception", "froze": "freeze", "no_marks": "perception"}.get(reason, FAILED_STEP[prog])
            row.update(success=prog == 4, progress=prog, reason=reason, failed_step=step, note=note or info.get("note", ""),
                       first_choice=first)
            append(row)
            json.dump(row, open(folder / "summary.json", "w"), indent=1, default=str)
            print(f"{trial_id}: progress {prog}{' (success)' if prog == 4 else ', ' + reason}"
                  f", {info.get('duration_s')} s, inference median {info.get('infer_ms_median')} ms"
                  f" max {info.get('infer_ms_max')} ms over {info.get('chunks')} chunks, stalls {info.get('stall_ticks')}"
                  f" ({info.get('stall_ms_total')} ms), late ticks {info.get('late_ticks')}/{info.get('ticks')}")
            k += 1
    finally:
        if state.get("start"):  # interrupted mid-trial (Ctrl-C or an error): fold the arm before torque goes
            print("returning the arm to the start pose before disconnecting...")
            try:
                return_to(robot, state["start"], release=True)
            except Exception as e:
                print(f"could not return the arm: {e}")
        cv2.destroyAllWindows()
        robot.disconnect()
        for pol in policies.values():
            pol.close()
    print(f"results: {RESULTS.relative_to(REPO)}")


if __name__ == "__main__":
    main()
