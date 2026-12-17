# pip install torch torchvision opencv-python
import cv2, torch
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor
weights = detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
model = detection.ssdlite320_mobilenet_v3_large(weights=weights).eval()
names = weights.meta["categories"]
cam = cv2.VideoCapture(0)                 # or a video file path
while True:
    ok, frame = cam.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        out = model([to_tensor(rgb)])[0]
    for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
        if score < 0.5:
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{names[int(label)]} {score:.2f}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Detection (q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cam.release()
cv2.destroyAllWindows()
