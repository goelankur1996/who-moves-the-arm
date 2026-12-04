"""Retrain data (PREREG deviation 12): the 80 demonstrations with the still frames at the start and
end cut off, built in one pass from ankurcw/wmta_demos_v2:

    ankurcw/wmta_demos_v3          for B       (plain scene video)
    ankurcw/wmta_demos_v3_marked   for C, C-ACT (scene video with arm C's approved rings)

Trim rule, the same for every episode: an episode starts TRIM_KEEP frames before the first frame
whose action differs from the episode's first action by more than TRIM_UNITS on any joint, and ends
TRIM_KEEP frames after the last frame whose action differs from its last action by more than
TRIM_UNITS. Nothing else changes: same joint data and instructions for the kept frames, same
cameras, same rings (results/marks_demos.json, drawn by arm_c.marks.draw as in the trials).
Both datasets are written by LeRobot's own writer (LeRobotDataset.create / add_frame /
save_episode, AV1 as in v2), so both scene videos are now decoded from v2 and encoded once more:
B's and C's data go through the same number of compression steps (before, only C's had two).
Each dataset gets its own statistics, computed by LeRobot from the kept frames.

    python scripts/build_trimmed.py --which plain           # one dataset per process; run both
    python scripts/build_trimmed.py --which marked          #   at once on a machine with spare CPUs
    python scripts/build_trimmed.py --which plain --push    # upload once built (needs HF write access)
    python scripts/build_trimmed.py --report                # only print the trim per episode
    python scripts/build_trimmed.py --which plain --episodes 2 --out /tmp/x   # quick test
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_c import marks as M  # noqa: E402

SRC = "ankurcw/wmta_demos_v2"
OUT = {"plain": "ankurcw/wmta_demos_v3", "marked": "ankurcw/wmta_demos_v3_marked"}
SCENE, WRIST = "observation.images.scene", "observation.images.wrist"
FPS = 30
TRIM_UNITS = 3.0   # joint units (degrees for the arm joints); the arm's resting noise is about 2
TRIM_KEEP = 3      # frames (0.1 s) kept on each side of the movement
REPO = Path(__file__).resolve().parent.parent
MARKS = REPO / "results" / "marks_demos.json"
REPORT = REPO / "results" / "trim_v3.csv"
DEFAULT_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def source_root():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(SRC, repo_type="dataset"))


def episode_rows(root):
    rows = []
    for f in sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        t = pq.read_table(f).to_pydict()
        for i, ep in enumerate(t["episode_index"]):
            r = {"episode": ep, "length": t["length"][i], "task": t["tasks"][i][0]}
            for key in (SCENE, WRIST):
                r[key] = (root / "videos" / key / f"chunk-{t[f'videos/{key}/chunk_index'][i]:03d}"
                          / f"file-{t[f'videos/{key}/file_index'][i]:03d}.mp4",
                          round(t[f"videos/{key}/from_timestamp"][i] * FPS))
            rows.append(r)
    rows.sort(key=lambda r: r["episode"])
    assert [r["episode"] for r in rows] == list(range(len(rows)))
    return rows


def joint_data(root):
    cols = ["episode_index", "frame_index", "observation.state", "action"]
    parts = [pq.read_table(f, columns=cols).to_pandas() for f in sorted((root / "data").glob("chunk-*/file-*.parquet"))]
    import pandas as pd
    df = pd.concat(parts).sort_values(["episode_index", "frame_index"])
    return {e: (np.stack(g["observation.state"].values).astype(np.float32),
                np.stack(g["action"].values).astype(np.float32)) for e, g in df.groupby("episode_index")}


def keep_range(actions):
    """[first, last] frame indices kept by the trim rule."""
    n = len(actions)
    moved_from_start = np.abs(actions - actions[0]).max(1) > TRIM_UNITS
    moved_from_end = np.abs(actions - actions[-1]).max(1) > TRIM_UNITS
    assert moved_from_start.any() and moved_from_end.any(), "an episode in which the arm never moves; stop"
    onset = int(np.argmax(moved_from_start))
    settle = n - 1 - int(np.argmax(moved_from_end[::-1]))
    return max(0, onset - TRIM_KEEP), min(n - 1, settle + TRIM_KEEP)


class Frames:
    """Frames of one camera, episode by episode, decoded in order across the video files."""

    def __init__(self, rows, key):
        self.order = sorted(((r[key][0], r[key][1], r["episode"], r["length"]) for r in rows), key=lambda x: (str(x[0]), x[1]))
        self.key, self.file, self.gen, self.pos = key, None, None, 0

    def episode(self, video, first, length):
        if video != self.file:
            self.file, self.gen, self.pos = video, self._decode(video), 0
        while self.pos < first:  # frames of episodes not asked for (only in --episodes tests)
            next(self.gen); self.pos += 1
        out = [next(self.gen) for _ in range(length)]
        self.pos += length
        return out

    @staticmethod
    def _decode(video):
        with av.open(str(video)) as c:
            for fr in c.decode(c.streams.video[0]):
                yield fr.to_ndarray(format="rgb24")


def trims(rows, joints):
    out = []
    for r in rows:
        s, a = joints[r["episode"]]
        assert len(a) == r["length"], f"episode {r['episode']}: joint data and metadata disagree; stop"
        lo, hi = keep_range(a)
        out.append({"episode": r["episode"], "frames": r["length"], "first_kept": lo, "last_kept": hi,
                    "cut_start": lo, "cut_end": r["length"] - 1 - hi, "kept": hi - lo + 1})
    return out


def report(tr):
    tot, kept = sum(t["frames"] for t in tr), sum(t["kept"] for t in tr)
    cs, ce = sum(t["cut_start"] for t in tr), sum(t["cut_end"] for t in tr)
    print(f"{len(tr)} episodes, {tot} frames: cut {cs} at the start ({cs / tot:.1%}) and {ce} at the end "
          f"({ce / tot:.1%}); {kept} kept ({kept / tot:.1%})")
    with open(REPORT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tr[0]))
        w.writeheader(); w.writerows(tr)
    print(f"per episode: {REPORT.relative_to(REPO)}")


def build(which, root, rows, joints, tr, out_root, n_eps):
    from lerobot.datasets import LeRobotDataset
    info = json.load(open(root / "meta" / "info.json"))
    features = {k: {kk: vv for kk, vv in v.items() if kk != "info"} for k, v in info["features"].items() if k not in DEFAULT_KEYS}
    marks = None
    if which == "marked":
        done = json.load(open(MARKS))
        marks = {int(e): next(c for c in d["candidates"] if c.get("decision") == "approved") for e, d in done.items()}
        assert all(r["episode"] in marks for r in rows), "an episode without approved marks; stop"
    if out_root.exists():
        shutil.rmtree(out_root)
    ds = LeRobotDataset.create(OUT[which], FPS, root=out_root, features=features, robot_type=info.get("robot_type"),
                               use_videos=True, image_writer_threads=4, streaming_encoding=False)
    cams = {key: Frames(rows, key) for key in (SCENE, WRIST)}
    for r, t in zip(rows[:n_eps], tr[:n_eps]):
        imgs = {key: cams[key].episode(r[key][0], r[key][1], r["length"]) for key in (SCENE, WRIST)}
        s, a = joints[r["episode"]]
        for i in range(t["first_kept"], t["last_kept"] + 1):
            scene = imgs[SCENE][i]
            if marks is not None:
                scene = M.draw(scene, marks[r["episode"]])
            ds.add_frame({"observation.state": s[i], "action": a[i], SCENE: scene, WRIST: imgs[WRIST][i], "task": r["task"]})
        ds.save_episode()
        print(f"  {which}: episode {r['episode']}: frames {t['first_kept']}-{t['last_kept']} of {r['length']} kept", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()
    return ds


def check(which, out_root, rows, tr, n_eps):
    """The written dataset has the kept frames, in order, with the source's joint data and tasks."""
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(OUT[which], root=out_root)
    assert ds.num_episodes == n_eps, f"{ds.num_episodes} episodes written, {n_eps} expected; stop"
    assert ds.num_frames == sum(t["kept"] for t in tr[:n_eps]), "frame count differs from the trim; stop"
    for e in (0, n_eps - 1):
        item = ds[int(ds.meta.episodes["dataset_from_index"][e])]
        assert item["task"] == rows[e]["task"], f"episode {e}: task differs; stop"
        for key in (SCENE, WRIST):
            assert tuple(item[key].shape) == (3, M.H, M.W), f"episode {e} {key}: shape {tuple(item[key].shape)}; stop"
    print(f"  {which}: checked {ds.num_episodes} episodes, {ds.num_frames} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=list(OUT))
    ap.add_argument("--report", action="store_true", help="only print and save the trim per episode")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--episodes", type=int, help="only the first N episodes (tests)")
    ap.add_argument("--out", help="output folder (default: LeRobot's cache folder for the repo id)")
    args = ap.parse_args()
    root = source_root()
    rows, joints = episode_rows(root), joint_data(root)
    tr = trims(rows, joints)
    report(tr)
    if args.report:
        return
    assert args.which, "--which plain or --which marked"
    from lerobot.utils.constants import HF_LEROBOT_HOME
    out_root = Path(args.out) if args.out else HF_LEROBOT_HOME / OUT[args.which]
    n = args.episodes or len(rows)
    build(args.which, root, rows, joints, tr, out_root, n)
    check(args.which, out_root, rows, tr, n)
    if args.push:
        assert n == len(rows), "push only a complete dataset; stop"
        from lerobot.datasets import LeRobotDataset
        LeRobotDataset(OUT[args.which], root=out_root).push_to_hub(private=False)
        print(f"pushed: https://huggingface.co/datasets/{OUT[args.which]}")


if __name__ == "__main__":
    main()
