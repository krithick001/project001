import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import pygame
import os
import wave
import struct
import math


if not os.path.exists("alarm.wav"):
    framerate = 44100
    duration = 2
    frequency = 1000

    wav = wave.open("alarm.wav", 'w')
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(framerate)

    for i in range(int(duration * framerate)):
        value = int(32767 * math.sin(2 * math.pi * frequency * i / framerate))
        wav.writeframesraw(struct.pack('<h', value))

    wav.close()

pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")


def EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

EAR_THRESHOLD = 0.25
FRAME_LIMIT = 20
counter = 0

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    if len(faces) > 0:
        for face in faces:
            shape = predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]

            ear = (EAR(leftEye) + EAR(rightEye)) / 2.0

            # UI Panel
            cv2.rectangle(frame, (10, 10), (260, 120), (0, 0, 0), -1)
            cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if ear < EAR_THRESHOLD:
                counter += 1
                status = "DROWSY"
            else:
                counter = 0
                status = "ALERT"
                pygame.mixer.music.stop()

            cv2.putText(frame, f"Frames: {counter}/{FRAME_LIMIT}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            color = (0, 255, 0) if status == "ALERT" else (0, 0, 255)
            cv2.putText(frame, f"STATUS: {status}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if counter >= FRAME_LIMIT:
                cv2.putText(frame, "WAKE UP DRIVER!", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play(-1)

    else:
        cv2.putText(frame, "NO FACE DETECTED", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()