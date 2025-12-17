import cv2
import cvzone
from cvzone.HandTrackingModule import HandDetector
import pickle
from collections import deque
import time

GESTURE_MAP = {0: "rock", 1: "paper", 2: "scissors"}

# HELPER FUNCTIONS
def get_rule_based_player_action(hand):
    if "fingers" not in hand:
        return None

    fingers = hand["fingers"]

    ROCK_PATTERN = [0, 0, 0, 0, 0]  # Rock - All fingers closed
    PAPER_PATTERN = [1, 1, 1, 1, 1]  # Paper - All fingers open
    SCISSORS_PATTERN = [0, 1, 1, 0, 0]  # Scissors - Index and Middle open, rest closed

    if fingers == ROCK_PATTERN:
        return 0
    elif fingers == PAPER_PATTERN:
        return 1
    elif fingers == SCISSORS_PATTERN:
        return 2
    else:
        return None
def determine_winner(player_move_key, ai_move_key):
    if player_move_key == ai_move_key:
        return "Tie"
    elif (player_move_key - ai_move_key) % 3 == 1:
        return "Player"
    else:
        return "AI"

# INITIALIZATION:

# LOAD SCALER AND MODEL
PICKLE_DIR = "pickle files"
with open(f"{PICKLE_DIR}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open(f"{PICKLE_DIR}/best_model.pkl", "rb") as f:
    model = pickle.load(f)

# VIDEO AND BACKGROUND SETUP
cap = cv2.VideoCapture(0)
imgBG = cv2.imread("Resources/BG.jpg")

# Player box coordinates (Top-Left and Dimensions)
player_box_x, player_box_y = 1427, 418
player_box_width = 2143 - player_box_x
player_box_height = 1170 - player_box_y

cv2.namedWindow("BG", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("BG", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# CAMERA SCALING CALCULATION
success, img = cap.read()
if success:
    cam_height, cam_width = img.shape[:2]
    scale_factor = player_box_height / cam_height
    scaled_width = int(cam_width * scale_factor)
    crop_start = (scaled_width - player_box_width) // 2
    crop_end = crop_start + player_box_width
else:
    # Handle case where camera read fails
    cam_height, cam_width = 0, 0
    scale_factor, scaled_width, crop_start, crop_end = 1, 0, 0, 0

# HAND DETECTOR AND STATE
detector = HandDetector(maxHands=1)
pred_queue = deque(maxlen=5)  # Smoothing for the ML model

startGame = False
stateResult = False
initialTime = 0
timer = 0
scores = [0, 0]  # [AI Score, Player Score]

# MAIN LOOP:

while True:
    success, img = cap.read()
    if not success:
        break

    imgDisplay = imgBG.copy()

    # Resize and crop camera image for display
    imgScaled = cv2.resize(img, (0, 0), None, scale_factor, scale_factor)
    imgScaled = imgScaled[:, crop_start:crop_end]

    # Detect hands
    hands_list, imgScaled = detector.findHands(imgScaled, draw=True)

    # GAME TIMING & LOGIC
    if startGame:

        if not stateResult:
            # Update timer
            timer = time.time() - initialTime

            # Draw countdown timer
            cv2.putText(imgDisplay, str(int(timer)), (1095, 775),
                        cv2.FONT_HERSHEY_PLAIN, 10, (255, 0, 255), 4)

            # End of countdown
            if timer > 3:
                stateResult = True
                timer = 0

                if hands_list:
                    hand = hands_list[0]

                    # 1. GET ML PREDICTION (For fallback and display)
                    lm_list = hand["lmList"]
                    data = []
                    for lm in lm_list:
                        data.extend([lm[0] / imgScaled.shape[1],
                                     lm[1] / imgScaled.shape[0],
                                     lm[2] / 200])
                    X = scaler.transform([data])
                    ml_prediction = model.predict(X)[0]
                    pred_queue.append(ml_prediction)

                    # 2. DETERMINE PLAYER MOVE
                    # Explicitly calculate finger status (fixes KeyError)
                    finger_status_array = detector.fingersUp(hand)
                    hand['fingers'] = finger_status_array

                    # Try rule-based first
                    rule_based_key = get_rule_based_player_action(hand)

                    # If rule-based fails (None), fall back to ML model prediction
                    if rule_based_key is None:
                        player_move_key = ml_prediction
                        print(f"Move by Rule-Based (Mediapipe): None | Fallback to ML: {GESTURE_MAP[player_move_key]}")
                    else:
                        player_move_key = rule_based_key
                        print(f"Move by Rule-Based (Mediapipe): {GESTURE_MAP[player_move_key]}")

                    # 3. DETERMINE AI MOVE (Guaranteed Win Logic)
                    # AI picks the move that beats the player's final move: (Player + 1) % 3
                    ai_move_key = (player_move_key + 1) % 3

                    # 4. DISPLAY AI MOVE & DETERMINE WINNER
                    ai_gesture_name = GESTURE_MAP.get(ai_move_key)
                    print("AI Wining Move: " + str(ai_gesture_name))

                    # Overwrite background with AI image
                    imgAI = cv2.imread(f"Resources/{ai_gesture_name}.png", cv2.IMREAD_UNCHANGED)
                    imgAI = cv2.resize(imgAI, (0, 0), None, fx=1.3, fy=1.3)
                    if imgAI is None:
                        print(f"Error: Could not find or load image at Resources/{ai_gesture_name}.png")
                    imgBG = cvzone.overlayPNG(imgBG, imgAI, (230, 510))

                    # Since AI move is designed to win, the result should reflect the comparison.
                    winner = determine_winner(player_move_key, ai_move_key)
                    print("RESULT - " + winner)

                    # 5. UPDATE SCORE
                    if winner == "AI":
                        scores[0] += 1
                    elif winner == "Player":
                        scores[1] += 1

    # DISPLAY ELEMENTS:

    # Insert camera feed
    imgDisplay[player_box_y:player_box_y + player_box_height, player_box_x:player_box_x + player_box_width] = imgScaled

    # Display Scores (AI Score, Player Score)
    cv2.putText(imgDisplay, str(scores[0]), (735, 390), cv2.FONT_HERSHEY_PLAIN, 8, (255, 255, 255), 10)
    cv2.putText(imgDisplay, str(scores[1]), (2005, 390), cv2.FONT_HERSHEY_PLAIN, 8, (255, 255, 255), 10)

    # SHOW FRAME & INPUT
    cv2.imshow("BG", imgDisplay)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        startGame = True
        stateResult = False
        initialTime = time.time()
        pred_queue.clear()
        imgBG = cv2.imread("Resources/BG.jpg")

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()