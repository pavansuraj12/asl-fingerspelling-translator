"""
live_inference.py
-----------------
Real-time ASL fingerspelling translator using webcam.
Loads trained MLP model and runs live inference.

Controls:
    SPACE  →  Add space to sentence
    ENTER  →  New line / confirm word
    C      →  Clear sentence
    B      →  Backspace (remove last character)
    Q      →  Quit

Usage:
    python live_inference.py
"""

import cv2
import numpy as np
import mediapipe as mp
import pickle
import time
from collections import deque

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading model ...")
with open("static_model.pkl",   "rb") as f: model   = pickle.load(f)
with open("label_encoder.pkl",  "rb") as f: le      = pickle.load(f)
with open("scaler.pkl",         "rb") as f: scaler  = pickle.load(f)
print(f"Model loaded. Classes: {list(le.classes_)}")

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(
    static_image_mode        = False,
    max_num_hands            = 1,
    min_detection_confidence = 0.7,
    min_tracking_confidence  = 0.6
)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD  = 0.75     # Minimum confidence to accept prediction
PREDICTION_BUFFER     = 10       # Frames to buffer for stability
DEBOUNCE_TIME         = 1.5      # Seconds before same letter accepted again
MAX_SENTENCE_LEN      = 100      # Max characters in sentence buffer

# ── Colors (BGR) ──────────────────────────────────────────────────────────────
COLOR_GREEN   = (0,   220,  80)
COLOR_BLUE    = (255, 140,   0)
COLOR_WHITE   = (255, 255, 255)
COLOR_BLACK   = (0,     0,   0)
COLOR_RED     = (0,    50, 220)
COLOR_GRAY    = (160, 160, 160)
COLOR_YELLOW  = (0,   220, 220)
COLOR_BG      = (20,   20,  20)


def extract_landmarks(hand_landmarks):
    """Extract normalized landmarks from MediaPipe result."""
    wrist = hand_landmarks.landmark[0]
    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])
    return np.array(landmarks, dtype=np.float32)


def draw_rounded_rect(img, x, y, w, h, r, color, thickness=-1):
    """Draw a rounded rectangle."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x+r, y), (x+w-r, y+h), color, thickness)
    cv2.rectangle(overlay, (x, y+r), (x+w, y+h-r), color, thickness)
    cv2.circle(overlay, (x+r,   y+r),   r, color, thickness)
    cv2.circle(overlay, (x+w-r, y+r),   r, color, thickness)
    cv2.circle(overlay, (x+r,   y+h-r), r, color, thickness)
    cv2.circle(overlay, (x+w-r, y+h-r), r, color, thickness)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)


def draw_ui(frame, prediction, confidence, sentence, last_added, fps):
    """Draw the full UI overlay on the frame."""
    h, w = frame.shape[:2]

    # ── Top bar ───────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 70), COLOR_BG, -1)
    cv2.putText(frame, "ASL Fingerspelling Translator",
                (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_WHITE, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w-110, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GREEN, 2)

    # ── Prediction box ────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 70), (w, 160), (30, 30, 30), -1)

    if prediction:
        conf_color = COLOR_GREEN if confidence >= CONFIDENCE_THRESHOLD else COLOR_GRAY
        cv2.putText(frame, f"Sign: {prediction.upper()}",
                    (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.6, conf_color, 3)
        # Confidence bar
        bar_w = int((w - 30) * confidence)
        cv2.rectangle(frame, (15, 140), (w-15, 155), (60, 60, 60), -1)
        cv2.rectangle(frame, (15, 140), (15+bar_w, 155), conf_color, -1)
        cv2.putText(frame, f"{confidence*100:.1f}%",
                    (w-80, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1)
    else:
        cv2.putText(frame, "No hand detected",
                    (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_GRAY, 2)

    # ── Last added indicator ──────────────────────────────────────────────────
    if last_added:
        cv2.putText(frame, f"Added: {last_added.upper()}",
                    (15, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_YELLOW, 2)

    # ── Sentence box ──────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, h-130), (w, h), (25, 25, 25), -1)
    cv2.line(frame, (0, h-130), (w, h-130), COLOR_BLUE, 2)
    cv2.putText(frame, "Sentence:",
                (15, h-105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GRAY, 1)

    # Word wrap sentence if too long
    display_sentence = sentence[-60:] if len(sentence) > 60 else sentence
    cv2.putText(frame, display_sentence + "|",
                (15, h-65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_WHITE, 2)

    # ── Controls ──────────────────────────────────────────────────────────────
    cv2.putText(frame, "[SPACE] Space  [B] Backspace  [C] Clear  [Q] Quit",
                (15, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRAY, 1)

    return frame


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Try index 1 or 2.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── State ─────────────────────────────────────────────────────────────────
    prediction_buffer = deque(maxlen=PREDICTION_BUFFER)
    sentence          = ""
    last_added_letter = ""
    last_added_time   = 0
    last_added_display= ""
    fps_counter       = deque(maxlen=30)

    print("\nWebcam started. Sign ASL letters to begin!\n")
    print("Controls: SPACE=space, B=backspace, C=clear, Q=quit\n")

    while True:
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        current_prediction  = None
        current_confidence  = 0.0
        stable_prediction   = None

        if results.multi_hand_landmarks:
            hand_lm = results.multi_hand_landmarks[0]

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=COLOR_GREEN,  thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=COLOR_BLUE,   thickness=2)
            )

            # Extract + predict
            landmarks = extract_landmarks(hand_lm)
            landmarks_scaled = scaler.transform([landmarks])
            proba    = model.predict_proba(landmarks_scaled)[0]
            pred_idx = np.argmax(proba)
            conf     = proba[pred_idx]
            label    = le.classes_[pred_idx]

            current_prediction = label
            current_confidence = conf

            # Buffer for stability
            if conf >= CONFIDENCE_THRESHOLD:
                prediction_buffer.append(label)
            else:
                prediction_buffer.clear()

            # Stable prediction = same label for most of buffer
            if len(prediction_buffer) == PREDICTION_BUFFER:
                from collections import Counter
                most_common, count = Counter(prediction_buffer).most_common(1)[0]
                if count >= PREDICTION_BUFFER * 0.8:
                    stable_prediction = most_common

        # ── Auto-add stable letter ────────────────────────────────────────────
        if stable_prediction:
            now = time.time()
            if (stable_prediction != last_added_letter or
                    now - last_added_time > DEBOUNCE_TIME):
                if len(sentence) < MAX_SENTENCE_LEN:
                    sentence          += stable_prediction.upper()
                    last_added_letter  = stable_prediction
                    last_added_time    = now
                    last_added_display = stable_prediction.upper()
                    prediction_buffer.clear()

        # ── Keyboard controls ─────────────────────────────────────────────────
        fps_counter.append(time.time() - t_start)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter)) if fps_counter else 0

        frame = draw_ui(
            frame,
            current_prediction,
            current_confidence,
            sentence,
            last_added_display,
            fps
        )

        cv2.imshow("ASL Fingerspelling Translator", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            sentence           = ""
            last_added_letter  = ""
            last_added_display = ""
            prediction_buffer.clear()
        elif key == ord('b'):
            sentence = sentence[:-1]
        elif key == 32:  # SPACE
            sentence          += " "
            last_added_letter  = ""
        elif key == 13:  # ENTER
            sentence          += "\n"
            last_added_letter  = ""

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"\nFinal sentence: {sentence}")


if __name__ == "__main__":
    main()
