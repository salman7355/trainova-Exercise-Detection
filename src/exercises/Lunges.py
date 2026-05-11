import cv2
import mediapipe as mp
import numpy as np
from collections import deque

from src.ThreadedCamera import ThreadedCamera
from src.exercises.Exercise import Exercise
from src.utils import rescale_frame

mp_drawing = mp.solutions.drawing_utils
mp_pose   = mp.solutions.pose


def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(np.degrees(radians))
    return 360 - angle if angle > 180 else angle

def smooth(buf, val):
    buf.append(val)
    return np.mean(buf)

def draw_feedback(image, feedback_list, start_y=170):
    for i, (msg, color) in enumerate(feedback_list):
        y = start_y + i * 42
        (w, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(image, (44, y-22), (54+w, y+8), (0,0,0), -1)
        cv2.putText(image, msg, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

def draw_angle_badge(image, label, value, pos, color=(200,200,200)):
    cv2.putText(image, f"{label}: {int(value)} deg", pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)

def draw_camera_tip(image, tip):
    h, w = image.shape[:2]
    (tw, _), _ = cv2.getTextSize(tip, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(image, (0, h-30), (tw+12, h), (0,0,0), -1)
    cv2.putText(image, tip, (6, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,220,255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# FEEDBACK ENGINE  — Lunges
# ─────────────────────────────────────────────
# Camera: SIDE view, full body visible
# Key angles:
#   front_knee = hip → front_knee → front_ankle   (target ~90° at bottom)
#   torso      = shoulder → hip → front_knee      (upright = ~80-90°)
#   back_knee  = back_hip → back_knee → back_ankle (should not touch floor)

def get_feedback(front_knee_angle, torso_angle, phase):
    feedback = []

    # ── FRONT KNEE DEPTH ────────────────────────────────────────────────
    if phase == "down":
        if front_knee_angle > 120:
            feedback.append(("Lunge deeper — bend front knee",      (0, 0, 255)))
        elif front_knee_angle < 70:
            feedback.append(("Too deep — knee past toes",            (0, 165, 255)))
        else:
            feedback.append(("Good lunge depth!",                    (0, 200, 0)))
    else:
        if front_knee_angle < 160:
            feedback.append(("Stand fully upright between reps",     (0, 0, 255)))
        else:
            feedback.append(("Good — fully extended",                (0, 200, 0)))

    # ── TORSO UPRIGHT ────────────────────────────────────────────────────
    if torso_angle < 60:
        feedback.append(("Chest up — don't lean forward",            (0, 0, 255)))
    elif torso_angle > 100:
        feedback.append(("Slight forward lean is fine",              (0, 165, 255)))
    else:
        feedback.append(("Torso upright — nice",                     (0, 200, 0)))

    return feedback


CAMERA_TIP = "Camera tip: SIDE view, 1.5-2m away, full body visible"

class Lunges(Exercise):

    def __init__(self):
        self.scount      = 0
        self.phase       = "up"
        self._kbuf       = deque(maxlen=6)
        self._tbuf       = deque(maxlen=6)
        self._debounce   = 0
        self._DEBOUNCE_N = 15

    def exercise(self, source):
        pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        cam  = ThreadedCamera(source)

        while True:
            success, image = cam.show_frame()
            if not success or image is None:
                continue

            image        = cv2.flip(image, 1)
            h_img, w_img = image.shape[:2]
            rgb          = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results      = pose.process(rgb)
            image        = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            lm       = results.pose_landmarks.landmark if results.pose_landmarks else []
            feedback = []

            if self._debounce > 0:
                self._debounce -= 1

            try:
                # Use the more visible hip side as "front leg"
                use_left = lm[23].visibility >= lm[24].visibility

                if use_left:
                    shoulder = lm[11]
                    hip      = lm[23]
                    knee     = lm[25]
                    ankle    = lm[27]
                else:
                    shoulder = lm[12]
                    hip      = lm[24]
                    knee     = lm[26]
                    ankle    = lm[28]

                raw_knee  = calculate_angle(hip,      knee,  ankle)
                raw_torso = calculate_angle(shoulder, hip,   knee)

                front_knee_angle = smooth(self._kbuf, raw_knee)
                torso_angle      = smooth(self._tbuf, raw_torso)

                # Phase detection
                if front_knee_angle < 115 and self.phase == "up":
                    self.phase = "down"

                if front_knee_angle > 160 and self.phase == "down" and self._debounce == 0:
                    self.phase     = "up"
                    self.scount   += 1
                    self._debounce = self._DEBOUNCE_N

                feedback = get_feedback(front_knee_angle, torso_angle, self.phase)

                draw_angle_badge(image, "Knee ",  front_knee_angle, (w_img-210, 45))
                draw_angle_badge(image, "Torso",  torso_angle,      (w_img-210, 75))

            except (IndexError, AttributeError):
                feedback = [("Get into frame — full side view needed", (0,220,255))]

            cv2.putText(image, f"Reps: {self.scount}",
                        (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,255,0), 3, cv2.LINE_AA)

            phase_color = (0,200,255) if self.phase == "down" else (255,200,0)
            cv2.putText(image, self.phase.upper(),
                        (50,105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, phase_color, 2, cv2.LINE_AA)

            draw_feedback(image, feedback, start_y=155)
            draw_camera_tip(image, CAMERA_TIP)

            cv2.imshow("GymLytics — Lunges", rescale_frame(image, 100))
            if cv2.waitKey(1) & 0xFF == 27:
                break

        pose.close()