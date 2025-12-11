# import cv2
# import numpy as np
# from model_loader import load_model, classify_frame

# # Load PyTorch model
# model, device, transform = load_model("red_classifier.pth")

# cap = cv2.VideoCapture(0)

# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # Convert for classifier
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#     # Classification using PyTorch model
#     class_name = classify_frame(model, device, transform, rgb)

#     # --- HSV detection for bounding box ---
#     HSV = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#     lower1 = np.array([0, 120, 70])
#     upper1 = np.array([10, 255, 255])
#     lower2 = np.array([170, 120, 70])
#     upper2 = np.array([180, 255, 255])

#     mask = cv2.bitwise_or(
#         cv2.inRange(HSV, lower1, upper1),
#         cv2.inRange(HSV, lower2, upper2)
#     )

#     contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

#     position = "N/A"

#     if contours:
#         largest = max(contours, key=cv2.contourArea)
#         if cv2.contourArea(largest) > 300:
#             x, y, w, h = cv2.boundingRect(largest)
#             cx = x + w // 2
#             frame_center = frame.shape[1] // 2

#             cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

#             if cx < frame_center * 0.4:
#                 position = "Left"
#             elif cx > frame_center * 1.6:
#                 position = "Right"
#             else:
#                 position = "Center"

#     # Draw text on screen
#     cv2.putText(frame, f"{class_name}", (10, 40),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

#     cv2.putText(frame, f"Position: {position}", (10, 80),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

#     cv2.imshow("Webcam Red Detector", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
from model_loader import load_model, classify_frame

# Load PyTorch model
model, device, transform = load_model("red_classifier.pth")

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to RGB for classifier
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Default class is red_negative
    class_name = "red_negative"
    position = "N/A"

    # --- HSV detection for bounding box ---
    HSV = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 120, 70])
    upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 120, 70])
    upper2 = np.array([180, 255, 255])

    mask = cv2.bitwise_or(
        cv2.inRange(HSV, lower1, upper1),
        cv2.inRange(HSV, lower2, upper2)
    )

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    frame_width = frame.shape[1]

    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 300:
            x, y, w, h = cv2.boundingRect(largest)
            cx = x + w // 2

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # Determine position using improved thresholds
            left_thresh = 0.4
            right_thresh = 0.6

            if cx < frame_width * left_thresh:
                position = "Left"
            elif cx > frame_width * right_thresh:
                position = "Right"
            else:
                position = "Center"

            # Red object detected → update class_name
            class_name = "red_positive"

    # Draw text on screen
    cv2.putText(frame, f"Class: {class_name}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Position: {position}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Webcam Red Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
