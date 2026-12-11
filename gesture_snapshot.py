"""
Gesture Snapshot
----------------
Opens your webcam, tracks your hand, and saves a photo when you hold an
OPEN PALM (all 5 fingers up) steady for about 1 second.

Install:   pip install opencv-python mediapipe
Run:       python gesture_snapshot.py
Controls:  show open palm -> snapshot | press 'q' -> quit
"""

import os
import time
from datetime import datetime

import cv2                      # OpenCV: webcam capture, drawing, saving images
import mediapipe as mp          # MediaPipe: ready-made hand landmark detector
from mediapipe.tasks.python import BaseOptions, vision

# ---------- Settings you can tweak ----------
HOLD_SECONDS = 1.0              # how long the gesture must be held
COOLDOWN_SECONDS = 3.0          # wait time after a snapshot (avoids spam)
SAVE_DIR = "snapshots"          # folder where photos are saved
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
# --------------------------------------------

# MediaPipe gives 21 landmarks per hand, each numbered 0-20.
# The ones we need: the tip of each finger and the joint below the tip.
FINGER_TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky fingertips
FINGER_PIPS = [6, 10, 14, 18]   # the middle joint of those same fingers
THUMB_TIP, THUMB_IP = 4, 3      # thumb tip and the joint below it


def count_fingers(hand_landmarks, handedness_label):
    """Return how many fingers are extended (0 to 5)."""
    lm = hand_landmarks
    count = 0

    # Four fingers: image y grows DOWNWARD, so a finger that is "up" has its
    # tip with a SMALLER y than its middle joint.
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip].y < lm[pip].y:
            count += 1

    # Thumb moves sideways, so compare x instead of y. Which direction counts
    # as "extended" depends on left/right hand. (Frame is mirrored below, so
    # MediaPipe's label is already flipped to match what you see.)
    if handedness_label == "Right":
        if lm[THUMB_TIP].x < lm[THUMB_IP].x:
            count += 1
    else:
        if lm[THUMB_TIP].x > lm[THUMB_IP].x:
            count += 1

    return count


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)   # 0 = default webcam
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    hold_start = None           # when the current gesture began
    last_snap = 0.0             # time of the last saved snapshot
    flash_until = 0.0           # for a brief white "flash" effect
    last_ts_ms = 0

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,                        # one hand is enough and faster
        min_hand_detection_confidence=0.7,  # how sure it must be to detect a hand
        min_tracking_confidence=0.6,        # how sure to keep following it
    )

    # Context manager ensures the detector is released properly on exit.
    with vision.HandLandmarker.create_from_options(options) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)                  # mirror like a selfie
            clean_frame = frame.copy()                  # keep an unannotated copy for saving
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            last_ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
            result = hands.detect_for_video(mp_image, last_ts_ms)

            now = time.time()
            gesture_active = False

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                label = (
                    result.handedness[0][0].category_name
                    if result.handedness and result.handedness[0]
                    else "Right"
                )
                vision.drawing_utils.draw_landmarks(
                    frame,
                    hand,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    vision.drawing_styles.get_default_hand_landmarks_style(),
                    vision.drawing_styles.get_default_hand_connections_style(),
                )

                fingers = count_fingers(hand, label)
                cv2.putText(frame, f"Fingers: {fingers}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # Gesture = open palm, and we're not in cooldown
                if fingers == 5 and now - last_snap > COOLDOWN_SECONDS:
                    gesture_active = True

            if gesture_active:
                if hold_start is None:
                    hold_start = now                    # gesture just started
                held = now - hold_start

                # Progress bar showing how close we are to the snapshot
                progress = min(held / HOLD_SECONDS, 1.0)
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (10, h - 30), (10 + int(200 * progress), h - 10),
                              (0, 255, 255), -1)
                cv2.rectangle(frame, (10, h - 30), (210, h - 10), (255, 255, 255), 2)

                if held >= HOLD_SECONDS:
                    # Save the CLEAN frame (before text/landmarks were drawn)
                    name = datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg")
                    path = os.path.join(SAVE_DIR, name)
                    cv2.imwrite(path, clean_frame)
                    print("Saved", path)
                    last_snap = now
                    flash_until = now + 0.15
                    hold_start = None
            else:
                hold_start = None                       # gesture broken: reset

            # Brief white flash for feedback
            if now < flash_until:
                frame[:] = (255, 255, 255)

            cv2.imshow("Gesture Snapshot (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()