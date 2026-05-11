import cv2
import mediapipe as mp
import numpy as np
from collections import deque

from src.ThreadedCamera import ThreadedCamera
from src.exercises.Exercise import Exercise
from src.utils import rescale_frame


mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def calculate_angle(a, b, c):
    """Angle at joint b given landmarks a, b, c."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(np.degrees(radians))
    return 360 - angle if angle > 180 else angle


def smooth(buffer, value, maxlen=5):
    """Rolling average to reduce landmark noise."""
    buffer.append(value)
    return np.mean(buffer)


def draw_feedback(image, feedback_list, start_y=170):
    """Draw a semi-transparent background behind each feedback line."""
    for i, (msg, color) in enumerate(feedback_list):
        y = start_y + i * 42
        # dark backing for readability
        (w, h_text), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(image, (44, y - 22), (54 + w, y + 8), (0, 0, 0), -1)
        cv2.putText(image, msg, (50, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)


def draw_angle_badge(image, label, value, pos, color=(255, 255, 255)):
    cv2.putText(image, f"{label}: {int(value)}°", pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


# ─────────────────────────────────────────────
# FEEDBACK ENGINE
# ─────────────────────────────────────────────

def get_feedback(elbow_angle, hip_angle, phase, min_elbow):
    """
    Context-aware feedback based on phase and calibrated min elbow.
    min_elbow: the lowest elbow angle reached so far this set
               (used to tell if depth is improving or stuck).
    """
    feedback = []

    # ── DEPTH (elbow) ────────────────────────────────────────────────────
    if phase == "down":
        if elbow_angle > 110:
            feedback.append(("Go lower — bend elbows more", (0, 0, 255)))
        elif elbow_angle < 55:
            feedback.append(("Too deep — stop at 90 deg",  (0, 165, 255)))
        else:
            feedback.append(("Good depth!",                (0, 200, 0)))
    else:  # up
        if elbow_angle < 155:
            feedback.append(("Push all the way up",        (0, 0, 255)))
        else:
            feedback.append(("Full lockout — nice",        (0, 200, 0)))

    # ── BODY ALIGNMENT (hip) ─────────────────────────────────────────────
    # Side view: shoulder → hip → ankle gives body-line angle
    # ~170-185° = flat plank position (good)
    if hip_angle < 155:
        feedback.append(("Hips sagging — squeeze glutes",  (0, 0, 255)))
    elif hip_angle > 200:
        feedback.append(("Hips too high — lower them",     (0, 165, 255)))
    else:
        feedback.append(("Body line straight — good",      (0, 200, 0)))

    return feedback


# ─────────────────────────────────────────────
# CAMERA PLACEMENT OVERLAY
# ─────────────────────────────────────────────

CAMERA_TIP = "Camera tip: place to your SIDE, at floor level, 1.5-2m away"

def draw_camera_tip(image):
    h, w = image.shape[:2]
    (tw, th), _ = cv2.getTextSize(CAMERA_TIP, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(image, (0, h - 30), (tw + 12, h), (0, 0, 0), -1)
    cv2.putText(image, CAMERA_TIP, (6, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
# PUSHUP CLASS
# ─────────────────────────────────────────────

class Pushup(Exercise):

    def __init__(self):
        self.scount         = 0
        self.phase          = "up"      # "up" | "down"
        self.going_down     = False     # true once we start descending

        # smoothing buffers
        self._ebuf = deque(maxlen=6)    # elbow angle buffer
        self._hbuf = deque(maxlen=6)    # hip angle buffer

        # calibration: lowest elbow reached this set
        self._min_elbow = 180.0

        # debounce: ignore count triggers for N frames after a count
        self._debounce   = 0
        self._DEBOUNCE_N = 15           # frames to ignore after counting

    def exercise(self, source):

        pose = mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        cam = ThreadedCamera(source)

        while True:
            success, image = cam.show_frame()
            if not success or image is None:
                continue

            image = cv2.flip(image, 1)
            h_img, w_img = image.shape[:2]

            rgb     = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image   = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )

            lm       = results.pose_landmarks.landmark if results.pose_landmarks else []
            feedback = []

            if self._debounce > 0:
                self._debounce -= 1

            try:
                # ── Side selection ────────────────────────────────────────
                use_left = lm[11].visibility >= lm[12].visibility

                if use_left:
                    shoulder, elbow, wrist = lm[11], lm[13], lm[15]
                    hip,      ankle        = lm[23], lm[27]
                else:
                    shoulder, elbow, wrist = lm[12], lm[14], lm[16]
                    hip,      ankle        = lm[24], lm[28]

                # ── Angles ────────────────────────────────────────────────
                raw_elbow = calculate_angle(shoulder, elbow, wrist)
                # body-line: shoulder → hip → ankle (side view plank check)
                raw_hip   = calculate_angle(shoulder, hip, ankle)

                elbow_angle = smooth(self._ebuf, raw_elbow)
                hip_angle   = smooth(self._hbuf, raw_hip)

                # track lowest elbow this set
                if elbow_angle < self._min_elbow:
                    self._min_elbow = elbow_angle

                # ── Phase & count logic ───────────────────────────────────
                # Use adaptive threshold:
                #   DOWN when elbow drops 30° below its starting ~170°
                #   UP   when elbow returns above 155°
                if elbow_angle < 115 and self.phase == "up":
                    self.phase     = "down"
                    self.going_down = True

                if elbow_angle > 155 and self.phase == "down" and self._debounce == 0:
                    self.phase      = "up"
                    self.going_down = False
                    self.scount    += 1
                    self._debounce  = self._DEBOUNCE_N
                    self._min_elbow = 180.0   # reset for next rep

                # ── Feedback ─────────────────────────────────────────────
                feedback = get_feedback(elbow_angle, hip_angle,
                                        self.phase, self._min_elbow)

                # ── Angle badges (top-right) ──────────────────────────────
                draw_angle_badge(image, "Elbow", elbow_angle,
                                 (w_img - 200, 45),  (200, 200, 200))
                draw_angle_badge(image, "Body ",  hip_angle,
                                 (w_img - 200, 75),  (200, 200, 200))

            except (IndexError, AttributeError):
                feedback = [("Get into frame — full side view needed",
                             (0, 220, 255))]

            # ── Rep counter ───────────────────────────────────────────────
            cv2.putText(image, f"Reps: {self.scount}",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, (0, 255, 0), 3, cv2.LINE_AA)

            # ── Phase badge ───────────────────────────────────────────────
            phase_color = (0, 200, 255) if self.phase == "down" else (255, 200, 0)
            cv2.putText(image, self.phase.upper(),
                        (50, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, phase_color, 2, cv2.LINE_AA)

            # ── Feedback lines ────────────────────────────────────────────
            draw_feedback(image, feedback, start_y=160)

            # ── Camera tip (bottom bar) ───────────────────────────────────
            draw_camera_tip(image)

            cv2.imshow("GymLytics — Push-ups", rescale_frame(image, 100))

            if cv2.waitKey(1) & 0xFF == 27:
                break

        pose.close()