import cv2
from ultralytics import YOLO

# Load models
detector = YOLO("yolov8n.pt")
pose_model = YOLO("yolov8n-pose.pt")

IMAGE_PATH = "C:/Users/thakr/OneDrive/Desktop/yolo/tripple.jpg"

# Read image
img = cv2.imread(IMAGE_PATH)

# Detect motorcycles
det_results = detector(img, verbose=False)[0]

# Detect poses
pose_results = pose_model(img, verbose=False)[0]

motorcycles = []

# COCO class 3 = motorcycle
for box in det_results.boxes:
    if int(box.cls[0]) == 3:
        motorcycles.append(box.xyxy[0].cpu().numpy())

# Keypoints to use
ANCHOR_POINTS = [5, 6, 11, 12]  # shoulders + hips

# Draw skeletons
output = pose_results.plot()

if pose_results.keypoints is not None:
    kps = pose_results.keypoints.xy.cpu().numpy()
    confs = pose_results.keypoints.conf.cpu().numpy()

    for bike in motorcycles:
        x1, y1, x2, y2 = bike
        riders = 0

        # Check every detected person
        for person_kps, person_conf in zip(kps, confs):

            attached = False

            for idx in ANCHOR_POINTS:
                if person_conf[idx] < 0.5:
                    continue

                x, y = person_kps[idx]

                if x1 <= x <= x2 and y1 <= y <= y2:
                    attached = True
                    break

            if attached:
                riders += 1

        # Violation check
        violation = riders >= 3

        color = (0, 0, 255) if violation else (0, 255, 0)
        label = f"Riders: {riders}"

        cv2.rectangle(
            output,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            3
        )

        cv2.putText(
            output,
            label,
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

# Save result
cv2.imwrite("result.jpg", output)

print("Saved as result.jpg")