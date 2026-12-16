import cv2
import numpy as np
from tensorflow.keras.models import load_model

def MarvellousEmotionDetector():
    # 1) Load trained CNN model
    model = load_model("emotion.keras", compile=False)

    # 2) Load Haar Cascade face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # 3) Define emotion categories
    emotions = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]

    # 4) Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame.")
            break

        # 5) Convert BGR image into grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 6) Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(48, 48)
        )

        for (x, y, w, h) in faces:

            # 7) Extract face from frame
            face = gray[y:y+h, x:x+w]

            # 8) Resize and preprocess face
            face_resized = cv2.resize(face, (48, 48))
            face_input = face_resized.astype(np.float32)

            face_input = np.expand_dims(face_input, axis=0)
            face_input = np.expand_dims(face_input, axis=-1)

            # Normalization is performed inside the trained model

            # 9) Predict emotion using CNN
            preds = model.predict(face_input, verbose=0)

            emotion_index = np.argmax(preds[0])
            emotion = emotions[emotion_index]
            confidence = np.max(preds[0]) * 100

            label = f"{emotion}: {confidence:.1f}%"

            # 10) Draw bounding box around face
            cv2.rectangle(frame, (x, y), (x+w, y+h),
                          (0, 255, 0), 2)

            # 11) Display predicted emotion
            cv2.putText(frame, label, (x, max(25, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # 12) Display live webcam
        cv2.imshow("Marvellous Real-time Emotion Detection", frame)

        # 13) Exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 14) Cleanup
    cap.release()
    cv2.destroyAllWindows()


def main():
    MarvellousEmotionDetector()


if __name__ == "__main__":
    main()