
import cv2
import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# Load emotion recognition model
recognizer = EmotiEffLibRecognizer(
    engine="onnx",
    device="cpu",
    model_name="enet_b0_8_best_vgaf"
)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not working")
    exit()

printed = False

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    # Improve face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(100, 100),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    cv2.putText(
        frame,
        f"Faces detected: {len(faces)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    if len(faces) > 0:

        # Select largest face
        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        # Add padding around face
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.20)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        face = frame[y1:y2, x1:x2]

        try:

            labels, scores = recognizer.predict_emotions(
                face,
                logits=False
            )

            if not printed:
                print("LABELS:", repr(labels))
                print("SCORES:", repr(scores))
                printed = True

            emotion = labels[0]
            confidence = float(np.max(scores[0])) * 100

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # Emotion label
            label = f"{emotion.upper()} - {confidence:.1f}%"

            label_y = max(25, y1 - 10)

            cv2.putText(
                frame,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        except Exception as e:
            print("Prediction error:", e)

    else:

        cv2.putText(
            frame,
            "No face detected",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # Display output
    cv2.imshow(
        "Real-Time Facial Emotion Recognition",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
