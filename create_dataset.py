import os
import pickle
import cv2
import mediapipe as mp
import numpy as np

DATA_DIR = './data'
output_file = './data.pickle'

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

data = []
labels = []

# Iterate through each class folder
for class_num in range(26):
    class_dir = os.path.join(DATA_DIR, str(class_num))
    
    if not os.path.exists(class_dir):
        print(f'Class {class_num} folder not found')
        continue
    
    print(f'Processing class {class_num}...')
    
    # Iterate through each image in the class
    for img_file in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_file)
        
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if not results.multi_hand_landmarks:
                continue
            
            # Process first hand only
            hand_landmarks = results.multi_hand_landmarks[0]
            
            x_ = []
            y_ = []
            data_aux = []
            
            # Extract coordinates
            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)
            
            # Normalize by bounding box size (scale-invariant)
            min_x, min_y = min(x_), min(y_)
            max_x, max_y = max(x_), max(y_)
            
            width = max_x - min_x if (max_x - min_x) > 0 else 1
            height = max_y - min_y if (max_y - min_y) > 0 else 1
            
            for i in range(len(x_)):
                data_aux.append((x_[i] - min_x) / width)
                data_aux.append((y_[i] - min_y) / height)
            
            if len(data_aux) == 42:
                data.append(data_aux)
                labels.append(class_num)
        
        except Exception as e:
            print(f'Error processing {img_path}: {e}')
            continue

# Save to pickle file
with open(output_file, 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f'Dataset saved to {output_file}')
print(f'Total samples: {len(data)}')
