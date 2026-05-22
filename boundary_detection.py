from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO(r"C:\Projects\Animal-Monitoring-Detection-AI-\runs\detect\zoo_training4\weights\best.pt")

# Use webcam (change to video file if needed)
cap = cv2.VideoCapture("elephant.mp4")

# Define boundary line position
boundary_y = 200

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for stable performance
    frame = cv2.resize(frame, (640, 480))

    # Draw boundary line
    cv2.line(frame, (0, boundary_y), (640, boundary_y), (0, 0, 255), 2)

    # Run detection
    results = model(frame)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            # Ignore weak detections
            if conf < 0.5:
                continue

            # Calculate center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

            # --------- BOUNDARY LOGIC ---------

            # Animal crosses into upper zone
            if label == "animal" and center_y < boundary_y:
                cv2.putText(frame, "Animal in Human Zone!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3)

            # Human crosses into lower zone
            if label == "person" and center_y > boundary_y:
                cv2.putText(frame, "Human in Animal Zone!",
                            (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3)

    cv2.imshow("Zoo Without Walls - Boundary System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
