import cv2, mediapipe as mp, numpy as np, torch
import pandas as pd
from pathlib import Path
import torch.nn as nn
from collections import deque

# Model Definition
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x): 
        return self.net(x)

# Load Model 
if not Path('best_mlp.pth').exists():
    raise SystemExit('❌ best_mlp.pth not found. Run train_mlp.py first.')

ckpt = torch.load('best_mlp.pth', map_location='cpu', weights_only=False)

classes = ckpt.get('label_classes', None)
if classes is None:
    if Path('landmarks.csv').exists():
        df = pd.read_csv('landmarks.csv')
        classes = sorted(df['label'].unique())
    else:
        raise SystemExit('❌ No class info found. Provide landmarks.csv or include label_classes in checkpoint.')

model = MLP(63, len(classes))
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

print(f"✅ Model loaded successfully with {len(classes)} classes.")

#  MediaPipe Setup 
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

#  Webcam Setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit('❌ Cannot open webcam.')
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

history = deque(maxlen=6)

# Realtime Loop 
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)

        if res.multi_hand_landmarks:
            handLms = res.multi_hand_landmarks[0]
            lm_list = []
            for lm in handLms.landmark:
                lm_list += [lm.x, lm.y, lm.z]

            x = np.array(lm_list, dtype=np.float32)[None, :]
            with torch.no_grad():
                out = model(torch.from_numpy(x))
                probs = torch.nn.functional.softmax(out, dim=1).numpy()[0]
                cls = probs.argmax()
                conf = probs.max()

            history.append((cls, conf))
            most = max(set([h[0] for h in history]), key=[h[0] for h in history].count)
            confs = [h[1] for h in history if h[0] == most]
            avg_conf = sum(confs) / len(confs) if confs else conf
            label = f"Prediction: {classes[most]}  |  Confidence: {avg_conf*100:.1f}%"

            cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
        else:
            history.clear()

        cv2.imshow("Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
