
import cv2
import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# Load emotion model
recognizer = EmotiEffLibRecognizer(
    engine="onnx",
    device="cpu",
    model_name="enet_b0_8_best_vgaf"
)

# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:

        # Crop only the face
        face = frame[y:y+h, x:x+w]

        try:
            labels, scores = recognizer.predict_emotions(
                face,
                logits=False
            )

            emotion = labels[0]
            confidence = float(np.max(scores[0])) * 100

            label = f"{emotion}: {confidence:.1f}%"

            cv2.rectangle(
                frame, (x, y), (x+w, y+h), (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                label,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        except Exception as e:
            print("Prediction error:", e)

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()