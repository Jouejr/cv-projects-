"""Click points on the first frame to get coordinates for config.yaml.

    python scripts/pick_points.py --video data/junction.mp4 --width 960

Click 2 points for the counting line, or 4 points (road rectangle corners) for the
speed homography. Press any key to finish; points are printed in YAML form.
"""
import argparse
import cv2

pts = []


def on_click(event, x, y, flags, img):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append([x, y])
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img, str(len(pts)), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.line(img, tuple(pts[-2]), tuple(pts[-1]), (0, 255, 255), 2)
        cv2.imshow("pick points", img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, f = cap.read()
    if not ok:
        raise SystemExit("cannot read frame")
    h, w = f.shape[:2]
    f = cv2.resize(f, (a.width, int(h * a.width / w)))
    cv2.imshow("pick points", f)
    cv2.setMouseCallback("pick points", on_click, f)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print(f"points: {pts}")


if __name__ == "__main__":
    main()
