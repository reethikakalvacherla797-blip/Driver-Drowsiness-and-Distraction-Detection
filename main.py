"""
Driver Drowsiness and Distraction Detection
Educational webcam prototype using OpenCV + MediaPipe Face Mesh.

Run:
    python main.py

Press Q to quit.
Note: This is a prototype, not a certified driver-safety system.
"""

import math
import cv2
import mediapipe as mp

# MediaPipe Face Mesh landmark groups
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.22
CLOSED_FRAMES_LIMIT = 20
# Face-turn threshold is only a rough heuristic; calibrate for your camera.
TURN_THRESHOLD = 0.08


def euclidean_distance(point_a, point_b):
    return math.dist(point_a, point_b)


def eye_aspect_ratio(landmarks, eye_indices, frame_width, frame_height):
    points = []
    for index in eye_indices:
        landmark = landmarks[index]
        points.append((
            int(landmark.x * frame_width),
            int(landmark.y * frame_height)
        ))

    vertical_one = euclidean_distance(points[1], points[5])
    vertical_two = euclidean_distance(points[2], points[4])
    horizontal = euclidean_distance(points[0], points[3])

    if horizontal == 0:
        return 0.0

    return (vertical_one + vertical_two) / (2.0 * horizontal)


def main():
    mp_face_mesh = mp.solutions.face_mesh
    closed_frames = 0

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera permissions or try camera index 1."
        )

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        print("Driver monitoring started. Press Q in the video window to quit.")

        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the webcam.")
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            status = "STATUS: Driver Alert"
            color = (0, 200, 0)
            ear_value = None

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(
                    landmarks, LEFT_EYE, width, height
                )
                right_ear = eye_aspect_ratio(
                    landmarks, RIGHT_EYE, width, height
                )
                ear_value = (left_ear + right_ear) / 2.0

                if ear_value < EAR_THRESHOLD:
                    closed_frames += 1
                else:
                    closed_frames = 0

                # Face orientation approximation using nose position relative
                # to the midpoint of the left and right face landmarks.
                nose = landmarks[1]
                left_face_side = landmarks[234]
                right_face_side = landmarks[454]
                face_midpoint_x = (
                    left_face_side.x + right_face_side.x
                ) / 2.0
                nose_offset = nose.x - face_midpoint_x

                if closed_frames >= CLOSED_FRAMES_LIMIT:
                    status = "WARNING: Possible Drowsiness"
                    color = (0, 0, 255)
                elif abs(nose_offset) > TURN_THRESHOLD:
                    status = "WARNING: Possible Distraction"
                    color = (0, 165, 255)

                cv2.putText(
                    frame,
                    f"EAR: {ear_value:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )
            else:
                closed_frames = 0
                status = "WARNING: Face Not Detected"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                status,
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )
            cv2.imshow("Driver Drowsiness and Distraction Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
