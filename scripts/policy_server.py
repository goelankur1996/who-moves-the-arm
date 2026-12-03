"""Model server: runs the trained policies on a GPU machine for scripts/run_trials.py.

The Mac next to the robot keeps the cameras, the arm, Claude's marks, the rings and scoring; only
the model's computation runs here. Same code as a local run (run_trials.LocalPolicy); the camera
frames arrive JPEG-compressed (quality 95) and the returned actions are what the policy outputs.

On the GPU machine, inside tmux:
    export WMTA_KEY=...        # the same key as on the Mac (~/.config/who-moves-the-arm/server_key)
    python scripts/policy_server.py --checkpoints B=20000,C=20000,C-ACT=30000

Listens on port 8765 (open it only to your own IP). One connection per arm; requests for the GPU
are served one at a time. Ctrl-C stops it.
"""
import argparse
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_trials import SERVER_PORT, LocalPolicy, parse_checkpoints, server_key, unpack_frame  # noqa: E402


def serve(conn, pols, lock, peer):
    try:
        _, arm, step, features = conn.recv()
        if arm not in pols or pols[arm].step != step:
            have = {a: p.step for a, p in pols.items()}
            conn.send(("error", f"asked for {arm} at {step}; this server has {have}"))
            return
        conn.send(("ready", f"{arm} {step} on {pols[arm].device}"))
        print(f"{peer}: {arm} connected")
        pol = pols[arm]
        while True:
            msg = conn.recv()
            if msg[0] == "infer":
                frame = unpack_frame(msg[1])
                with lock:
                    out = pol.infer(frame, msg[2], features, msg[3])
                conn.send(("acts", out))
            elif msg[0] == "reset":
                with lock:
                    pol.reset()
                conn.send(("ok", None))
            else:
                break
    except (EOFError, ConnectionError, OSError):
        pass
    finally:
        conn.close()
        print(f"{peer}: disconnected")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", required=True, help="e.g. B=20000,C=20000,C-ACT=30000")
    ap.add_argument("--port", type=int, default=SERVER_PORT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    steps = parse_checkpoints(args.checkpoints, [])
    pols = {a: LocalPolicy(a, s, args.device) for a, s in steps.items()}
    lock = threading.Lock()
    listener = Listener(("0.0.0.0", args.port), authkey=server_key())
    print(f"serving {', '.join(f'{a}@{s}' for a, s in steps.items())} on port {args.port}  ({time.strftime('%H:%M:%S')})")
    while True:
        try:
            conn = listener.accept()
        except Exception as e:  # a wrong key or a stray connection: refuse it and keep serving
            print(f"refused a connection: {e}")
            continue
        peer = listener.last_accepted
        threading.Thread(target=serve, args=(conn, pols, lock, peer), daemon=True).start()


if __name__ == "__main__":
    main()
