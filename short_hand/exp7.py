# pip install opencv-python numpy
import cv2
import numpy as np
ACTIONS = {0: "STOP", 1: "FORWARD", 2: "BACKWARD",
           3: "LEFT", 4: "RIGHT", 5: "STOP"}
def count_fingers(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 3000:
        return 0
    hull = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull)
    gaps = 0
    if defects is not None:
        for s, e, f, depth in defects.reshape(-1, 4):
            a, b, p = c[s][0], c[e][0], c[f][0]
            u, v = a - p, b - p
            cos = np.dot(u, v) / (np.linalg.norm(u)*np.linalg.norm(v) + 1e-6)
            if cos > 0 and depth/256 > 20:   # angle < 90 deg and deep
                gaps += 1
    return min(gaps + 1, 5) if gaps else 0   # one finger reads as 0
def main():
    cam = cv2.VideoCapture(0)
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        roi = frame[50:350, 300:600]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 30, 60), (20, 170, 255))   # skin
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        n = count_fingers(mask)
        cv2.rectangle(frame, (300, 50), (600, 350), (0, 255, 0), 2)
        cv2.putText(frame, f"{n}: {ACTIONS[n]}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Gesture control (q to quit)", frame)
        cv2.imshow("Mask", mask)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    main()
