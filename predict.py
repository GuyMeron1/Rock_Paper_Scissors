import cv2
import mediapipe as mp
import pickle
from collections import deque


PICKLE_DIR = "pickle files"

# ----------------------------- LOAD SCALER AND MODEL -----------------------------
with open(f"{PICKLE_DIR}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open(f"{PICKLE_DIR}/best_model.pkl", "rb") as f:
    model = pickle.load(f)


# ----------------------------- MEDIA PIPE SETUP -----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,  # better for live video
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ----------------------------- VIDEO CAPTURE -----------------------------
cap = cv2.VideoCapture(0)

# Gesture mapping
gesture_map = {0: "rock", 1: "paper", 2: "scissors"}

# Prediction smoothing
smooth_window = 5
pred_queue = deque(maxlen=smooth_window)

# ----------------------------- MAIN LOOP -----------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for mirror view and convert to RGB
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process hand landmarks
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmarks in the correct order: x0,y0,z0,x1,y1,z1,...
            data = []
            for lm in hand_landmarks.landmark:
                data.extend([lm.x, lm.y, lm.z])

            # Scale and predict
            X = scaler.transform([data])
            pred = model.predict(X)[0]
            pred_queue.append(pred)

            # Smooth prediction: most frequent in last N frames
            gesture = gesture_map[max(set(pred_queue), key=pred_queue.count)]

            # Display prediction
            cv2.putText(frame, f"Prediction: {gesture}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        cv2.imshow("Hand Gesture Recognition", frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
