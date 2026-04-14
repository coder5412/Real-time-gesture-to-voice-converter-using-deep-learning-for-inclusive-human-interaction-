import cv2, mediapipe as mp, os, csv
from pathlib import Path

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

dataset_path = r"C:\Users\STAR GAMERZ\OneDrive\Desktop\sign_language_fyp (1)\sign_language_fyp\dataset"   # each subfolder = class; put your Kaggle images into this folder
output_csv = "landmarks.csv"

header = []
for i in range(21):
    header += [f"x{i}", f"y{i}", f"z{i}"]
header += ["label"]

Path(dataset_path).mkdir(parents=True, exist_ok=True)

with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    for label in sorted(os.listdir(dataset_path)):
        class_folder = os.path.join(dataset_path, label)
        if not os.path.isdir(class_folder): continue

        for img_file in sorted(os.listdir(class_folder)):
            img_path = os.path.join(class_folder, img_file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Skipping (can't read): {img_path}")
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            result = hands.process(img_rgb)
            if result.multi_hand_landmarks:
                landmarks = result.multi_hand_landmarks[0]
                row = []
                for lm in landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                row.append(label)
                writer.writerow(row)
            else:
                # If no hand is detected, file is skipped.
                print("No hand found in:", img_path)

print("✅ Landmark extraction complete! File saved as", output_csv)
