import time
import collections
import cv2
import mediapipe as mp
import keyboard  # For media keys
import pyautogui  # Fallback for apps like YouTube/VLC

# ---------- Media control function ----------
def send_media_key(action: str):
    try:
        if action == "play_pause":
            keyboard.send("media_play_pause")
        elif action == "next":
            keyboard.send("media_next")
        elif action == "prev":
            keyboard.send("media_previous")
        elif action == "vol_up":
            keyboard.send("volume up")
        elif action == "vol_down":
            keyboard.send("volume down")
        elif action == "mute":
            keyboard.send("volume mute")
        return True
    except Exception:
        # Fallback using pyautogui
        if action == "play_pause":
            pyautogui.press("space")
        elif action == "next":
            pyautogui.press("n")
        elif action == "prev":
            pyautogui.press("p")
        elif action == "vol_up":
            pyautogui.press("volumeup")
        elif action == "vol_down":
            pyautogui.press("volumedown")
        elif action == "mute":
            pyautogui.press("volumemute")
        return False

# ---------- MediaPipe Hands ----------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------- Gesture detection ----------
TIP_IDS = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
PIP_IDS = [6, 10, 14, 18]

def fingers_up(lm):
    """Return list: 1 if finger is up, 0 if down"""
    fingers = []
    for tip, pip in zip(TIP_IDS, PIP_IDS):
        if lm[tip].y < lm[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def classify_gesture(fingers):
    if fingers == [1,1,1,1]:
        return "open_palm"
    elif fingers == [0,0,0,0]:
        return "fist"
    elif fingers == [1,0,0,0]:
        return "pointing"
    else:
        return "unknown"

# ---------- Optional: thumb up/down for volume ----------
THUMB_TIP = 4
THUMB_IP = 3
WRIST = 0

def thumb_gesture(lm):
    thumb_extended = abs(lm[THUMB_TIP].x - lm[THUMB_IP].x) > 0.05
    fingers = fingers_up(lm)
    others_down = sum(fingers) <= 1
    if thumb_extended and others_down:
        if lm[THUMB_TIP].y < lm[WRIST].y:
            return "thumbs_up"
        elif lm[THUMB_TIP].y > lm[WRIST].y:
            return "thumbs_down"
    return None

# ---------- Smoothing / debouncing ----------
WINDOW = 5
COOLDOWN = 0.8
history = collections.deque(maxlen=WINDOW)
last_action = None
last_time = 0

def majority_vote(lst):
    if not lst:
        return None
    return max(set(lst), key=lst.count)

# ---------- Webcam ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not detected!")
    exit()

print("Open palm = Play/Pause | Fist = Next | Pointing = Previous | Thumbs Up/Down = Volume +/-")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    gesture = "unknown"

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        fingers = fingers_up(lm)
        gesture = classify_gesture(fingers)

        thumb_g = thumb_gesture(lm)
        if thumb_g:
            gesture = thumb_g

        mp_draw.draw_landmarks(frame, result.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

    history.append(gesture)
    smooth_gesture = majority_vote(list(history))

    now = time.time()
    action_text = ""

    if smooth_gesture and smooth_gesture != "unknown":
        if smooth_gesture != last_action or (now - last_time > COOLDOWN):
            if smooth_gesture == "open_palm":
                send_media_key("play_pause")
                action_text = "Play/Pause"
            elif smooth_gesture == "fist":
                send_media_key("next")
                action_text = "Next"
            elif smooth_gesture == "pointing":
                send_media_key("prev")
                action_text = "Previous"
            elif smooth_gesture == "thumbs_up":
                send_media_key("vol_up")
                action_text = "Volume +"
            elif smooth_gesture == "thumbs_down":
                send_media_key("vol_down")
                action_text = "Volume -"

            last_action = smooth_gesture
            last_time = now

    # Overlay
    cv2.putText(frame, f"Gesture: {smooth_gesture}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    if action_text:
        cv2.putText(frame, f"Action: {action_text}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255), 2)
    cv2.putText(frame, "Press q to quit", (10, frame.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),1)

    cv2.imshow("Gesture Controlled Media Player", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
