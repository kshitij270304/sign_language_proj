import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle

# ----------------------------
# Load model
# ----------------------------
model_dict = pickle.load(open("model.p", "rb"))
model = model_dict["model"]

# ----------------------------
# Mediapipe setup
# ----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

st.title("Sign Language Alphabet Detector")

# ----------------------------
# Layout
# ----------------------------
col1, col2 = st.columns([3,1])

with col1:
    FRAME_WINDOW = st.image([])

with col2:
    start = st.button("Start Camera")

    st.subheader("Predicted Letter")
    letter_display = st.empty()

# ----------------------------
# Session memory
# ----------------------------
if "current_letter" not in st.session_state:
    st.session_state.current_letter = ""

# ----------------------------
# Label dictionary
# ----------------------------
labels_dict = {
    0:'A',1:'B',2:'C',3:'D',4:'E',5:'F',6:'G',
    7:'H',8:'I',9:'J',10:'K',11:'L',12:'M',
    13:'N',14:'O',15:'P',16:'Q',17:'R',
    18:'S',19:'T',20:'U',21:'V',22:'W',
    23:'X',24:'Y',25:'Z'
}

letter_display.markdown(f"# {st.session_state.current_letter}")

# ----------------------------
# Camera
# ----------------------------
if start:

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        H, W, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            x_ = []
            y_ = []
            data_aux = []

            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)

            min_x, min_y = min(x_), min(y_)
            max_x, max_y = max(x_), max(y_)

            width = max_x - min_x if (max_x - min_x) > 0 else 1
            height = max_y - min_y if (max_y - min_y) > 0 else 1

            for lm in hand_landmarks.landmark:
                data_aux.append((lm.x - min_x) / width)
                data_aux.append((lm.y - min_y) / height)

            x1 = int(min_x * W) - 10
            y1 = int(min_y * H) - 10
            x2 = int(max_x * W) + 10
            y2 = int(max_y * H) + 10

            # Ensure correct feature length
            if len(data_aux) == 42:

                prediction = model.predict(np.array(data_aux).reshape(1, -1))
                predicted_character = labels_dict[int(prediction[0])]

                st.session_state.current_letter = predicted_character

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,0),3)

                cv2.putText(
                    frame,
                    predicted_character,
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0,255,0),
                    3
                )

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        letter_display.markdown(f"# {st.session_state.current_letter}")

        FRAME_WINDOW.image(frame, channels="BGR")

    cap.release()