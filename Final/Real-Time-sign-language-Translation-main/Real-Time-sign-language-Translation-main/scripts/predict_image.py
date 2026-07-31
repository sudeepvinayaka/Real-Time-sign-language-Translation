import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("Model/keras_model.h5", compile=False)

# Load labels
with open("Model/labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Load one test image (change path if needed)
img_path = "ASL_kaggle/test/a/hand2_a_bot_seg_2_cropped.jpeg"

img = cv2.imread(img_path)

if img is None:
    print("Image not found:", img_path)
    exit()

# Preprocess exactly like test.py
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224, 224))
img = (img.astype(np.float32) / 127.5) - 1.0
img = np.expand_dims(img, axis=0)

# Predict
pred = model.predict(img, verbose=0)[0]

# Top 5 predictions
top5 = np.argsort(pred)[::-1][:5]

print("\nPrediction Results")
print("------------------------")

for i in top5:
    print(f"{labels[i]} : {pred[i]*100:.2f}%")

print("\nPredicted Letter :", labels[np.argmax(pred)])
print("Confidence       :", f"{pred[np.argmax(pred)]*100:.2f}%")