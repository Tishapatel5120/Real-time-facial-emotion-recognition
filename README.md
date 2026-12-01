\# Real-Time Facial Emotion Recognition



\## Project Overview

This project is a real-time Facial Emotion Recognition system built using Python and computer vision. It uses a webcam to detect human faces and predict facial emotions from live video frames.



The system displays the detected face with a bounding box and shows the predicted emotion along with confidence scores.



\## Features

\- Real-time face detection using OpenCV.

\- Emotion recognition using the EmotiEffLib deep learning model.

\- Webcam-based live video processing.

\- Displays predicted emotions and confidence scores.

\- Visual dashboard showing emotion scores.



\## Technologies Used

\- Python

\- OpenCV

\- EmotiEffLib

\- ONNX Runtime

\- NumPy



\## Emotions Detected

The model predicts eight emotion categories:

\- Anger

\- Contempt

\- Disgust

\- Fear

\- Happiness

\- Neutral

\- Sadness

\- Surprise



\## Project Files

\- `emotion\_dashboard.py` – Displays the webcam feed and emotion score dashboard.

\- `emotion\_detection.py` – Main emotion detection script.

\- `test\_emotion.py` – Script for testing real-time emotion recognition.



\## Installation and Setup



1\. Clone this repository:



&#x20;  ```bash

&#x20;  git clone https://github.com/Tishapatel5120/Real-time-facial-emotion-recognition.git

&#x20;  ```



2\. Open the project folder:



&#x20;  ```bash

&#x20;  cd Real-time-facial-emotion-recognition

&#x20;  ```



3\. Create a virtual environment:



&#x20;  ```bash

&#x20;  python -m venv venv

&#x20;  ```



4\. Activate the virtual environment on Windows:



&#x20;  ```bash

&#x20;  venv\\Scripts\\activate

&#x20;  ```



5\. Install the required libraries:



&#x20;  ```bash

&#x20;  pip install opencv-python==4.10.0.84 emotiefflib==1.1.1 onnxruntime==1.32.0 numpy

&#x20;  ```



\## How to Run



Run the dashboard:



```bash

python emotion\_dashboard.py

```



Or run the basic emotion detection script:



```bash

python test\_emotion.py

```



Make sure your webcam is connected and allow camera access when prompted.



\## How It Works

1\. The webcam captures live video frames.

2\. OpenCV detects faces in each frame.

3\. The detected face is extracted and processed.

4\. The EmotiEffLib model predicts the emotion.

5\. The system displays the predicted emotion and its confidence score.



\## Future Improvements

\- Improve prediction stability and reduce fluctuations.

\- Enhance face detection under different lighting conditions.

\- Improve emotion classification accuracy.

\- Support multiple face detection.



\## Author

Tisha Patel



B.Tech Computer Science Engineering

