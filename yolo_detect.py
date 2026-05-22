from ultralytics import YOLO
import cv2
import time

# Load trained model
model = YOLO(r"C:\Projects\Animal-Monitoring-Detection-AI-\runs\detect\zoo_training4\weights\best.pt")

cap = cv2.VideoCapture(0)

boundary_y = 300
boundary_enabled = True

warning_range = 100
danger_range = 30

# console reporting interval
last_report_time = 0
report_interval = 8

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame,(640,480))

    boundary_color = (0,0,255)
    boundary_thickness = 2

    detected_data = None

    results = model(frame, verbose=False)

    for r in results:
        for box in r.boxes:

            x1,y1,x2,y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            if conf < 0.5:
                continue

            center_x = (x1+x2)//2
            center_y = (y1+y2)//2

            # Draw bounding box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            text = f"{label} {conf:.2f}"
            cv2.putText(frame,text,(x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

            cv2.circle(frame,(center_x,center_y),5,(255,0,0),-1)

            zone_status = "SAFE"

            if boundary_enabled:

                distance = abs(center_y-boundary_y)

                if distance < danger_range:

                    zone_status = "DANGER"

                    boundary_color = (0,0,255)
                    boundary_thickness = 6

                    cv2.putText(frame,
                                "DANGER: ANIMAL AT BOUNDARY",
                                (120,440),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9,(0,0,255),3)

                elif distance < warning_range:

                    zone_status = "WARNING"

                    boundary_color = (0,255,255)
                    boundary_thickness = 4

                    cv2.putText(frame,
                                "WARNING: ANIMAL APPROACHING",
                                (120,440),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.9,(0,255,255),3)

            detected_data = {
                "animal": label,
                "confidence": round(conf,2),
                "x": center_x,
                "y": center_y,
                "distance": abs(center_y-boundary_y),
                "zone": zone_status
            }

    # draw boundary
    if boundary_enabled:
        cv2.line(frame,(0,boundary_y),(640,boundary_y),
                 boundary_color,boundary_thickness)

    # boundary indicator
    if boundary_enabled:
        cv2.putText(frame,
                    "Boundary Monitoring: ON",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,(0,255,0),2)
    else:
        cv2.putText(frame,
                    "Boundary Monitoring: OFF",
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,(0,0,255),2)

    # red flash for danger
    if detected_data and detected_data["zone"] == "DANGER":

        overlay = frame.copy()
        cv2.rectangle(overlay,(0,0),(640,480),(0,0,255),-1)

        alpha = 0.15
        frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    # -------- periodic console report --------

    current_time = time.time()

    if detected_data and current_time - last_report_time > report_interval:

        print("\n----- Detection Report -----")
        print(f"Animal: {detected_data['animal']}")
        print(f"Confidence: {detected_data['confidence']}")
        print(f"Location: (x={detected_data['x']}, y={detected_data['y']})")
        print(f"Distance from boundary: {detected_data['distance']} px")
        print(f"Zone Status: {detected_data['zone']}")
        print("----------------------------")

        last_report_time = current_time

    cv2.imshow("Smart Animal Monitoring System",frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('b'):
        boundary_enabled = not boundary_enabled

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()