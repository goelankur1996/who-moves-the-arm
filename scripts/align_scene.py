"""Live scene-camera view for matching the table to the demo-era scene.

Keys: 1 = live with the reference's edges drawn in blue, 2 = 50/50 blend,
3 = live and reference side by side, s = save a snapshot, q = quit.
"""
import argparse, time
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--ref", default="calib/layout_base_v2.jpg")
args = ap.parse_args()

ref = cv2.resize(cv2.imread(args.ref), (640, 480))
edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(ref, (5, 5), 0), 40, 120), np.ones((2, 2), np.uint8)) > 0
cap = cv2.VideoCapture(args.cam)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
mode = 1
cv2.namedWindow("align", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("align", cv2.WND_PROP_TOPMOST, 1)
while True:
    ok, f = cap.read()
    if not ok:
        time.sleep(0.05); continue
    f = cv2.resize(f, (640, 480))
    if mode == 1:
        out = f.copy(); out[edges] = (255, 110, 0)
    elif mode == 2:
        out = cv2.addWeighted(f, 0.5, ref, 0.5, 0)
    else:
        out = np.hstack([f, ref])
    cv2.putText(out, "1 edges  2 blend  3 side-by-side  s save  q quit", (8, 22), 0, 0.55, (0, 0, 255), 2)
    cv2.imshow("align", out)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("1"), ord("2"), ord("3")): mode = k - ord("0")
    elif k == ord("s"):
        cv2.imwrite("runs/align_now.jpg", f); print("saved runs/align_now.jpg")
    elif k == ord("q"): break
cap.release(); cv2.destroyAllWindows()
