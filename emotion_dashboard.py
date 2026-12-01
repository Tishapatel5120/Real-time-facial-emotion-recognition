
import cv2
import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# Load working ONNX emotion model
recognizer = EmotiEffLibRecognizer(
    engine="onnx",
    device="cpu",
    model_name="enet_b0_8_best_vgaf"
)

# Emotion names in the model's output order
emotion_names = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise"
]

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not working")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera")
        break

    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(100, 100)
    )

    # Create dashboard
    panel = np.zeros((height, 340, 3), dtype=np.uint8)

    cv2.putText(
        panel,
        "EMOTION DASHBOARD",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        "LIVE EMOTION SCORES",
        (15, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1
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

        # Add padding
        px = int(w * 0.15)
        py = int(h * 0.20)

        x1 = max(0, x - px)
        y1 = max(0, y - py)
        x2 = min(width, x + w + px)
        y2 = min(height, y + h + py)

        face = frame[y1:y2, x1:x2]

        try:

            # Predict emotions
            labels, scores = recognizer.predict_emotions(
                face,
                logits=False
            )

            # Get the eight emotion scores
            emotion_scores = np.asarray(
                scores[0]
            ).flatten()

            if len(emotion_scores) != len(emotion_names):
                raise ValueError(
                    f"Expected 8 scores, got {len(emotion_scores)}"
                )

            # Get predicted emotion
            best_emotion = labels[0]
            confidence = float(
                np.max(emotion_scores)
            ) * 100

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # Display predicted emotion
            label = f"{best_emotion.upper()} {confidence:.1f}%"

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Draw all emotion bars
            for i, (name, score) in enumerate(
                zip(emotion_names, emotion_scores)
            ):

                percentage = max(
                    0,
                    min(100, float(score) * 100)
                )

                bar_y = 115 + i * 44

                # Emotion name and percentage
                cv2.putText(
                    panel,
                    f"{name}: {percentage:.1f}%",
                    (15, bar_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1
                )

                # Background bar
                cv2.rectangle(
                    panel,
                    (15, bar_y + 8),
                    (315, bar_y + 19),
                    (65, 65, 65),
                    -1
                )

                # Score bar
                bar_length = int(
                    300 * percentage / 100
                )

                cv2.rectangle(
                    panel,
                    (15, bar_y + 8),
                    (15 + bar_length, bar_y + 19),
                    (0, 200, 0),
                    -1
                )

        except Exception as e:

            print("Prediction error:", e)

            cv2.putText(
                panel,
                "Prediction error",
                (15, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    else:

        cv2.putText(
            panel,
            "No face detected",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    # Combine webcam and dashboard
    output = np.hstack((frame, panel))

    cv2.imshow(
        "Facial Emotion Recognition Dashboard",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
