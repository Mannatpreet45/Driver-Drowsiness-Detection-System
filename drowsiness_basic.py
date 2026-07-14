import cv2
import winsound
import time

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml")

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml")

# Start Webcam
cap = cv2.VideoCapture(0)

# Counters
closed_eyes_count = 0
no_eye_count = 0

# Thresholds
eye_threshold = 12
mask_threshold = 20

last_beep_time = 0
beep_interval = 1   # seconds

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    current_time = time.time()

    # ❗ If face not detected
    if len(faces) == 0:

        cv2.putText(frame,
                    "NO FACE DETECTED",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

        closed_eyes_count = 0
        no_eye_count = 0

    else:

        for (x, y, w, h) in faces:

            # Draw face box
            cv2.rectangle(frame,
                          (x, y),
                          (x + w, y + h),
                          (255, 0, 0),
                          2)

            # Detect only upper face (mask safe)
            roi_gray = gray[
                y:y + int(h / 2),
                x:x + w
            ]

            roi_color = frame[
                y:y + int(h / 2),
                x:x + w
            ]

            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=4
            )

            # Draw eyes
            for (ex, ey, ew, eh) in eyes:

                cv2.rectangle(roi_color,
                              (ex, ey),
                              (ex + ew, ey + eh),
                              (0, 255, 0),
                              2)

            # ❗ If eyes not detected
            if len(eyes) == 0:

                no_eye_count += 1

                # If long time no eyes → assume mask
                if no_eye_count > mask_threshold:

                    cv2.putText(frame,
                                "FACE COVERED",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (255, 0, 0),
                                3)

                    closed_eyes_count = 0

                else:

                    closed_eyes_count += 1

                    # ❗ Drowsiness Alert
                    if closed_eyes_count > eye_threshold:

                        cv2.putText(frame,
                                    "DROWSINESS ALERT!",
                                    (50, 100),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1,
                                    (0, 0, 255),
                                    3)

                        if current_time - last_beep_time > beep_interval:

                            winsound.Beep(1000, 400)
                            last_beep_time = current_time

            else:

                closed_eyes_count = 0
                no_eye_count = 0

    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
