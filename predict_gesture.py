import cv2
import joblib
import numpy as np

model = joblib.load("gesture_model.pkl")

img_path = input("Enter image path: ")

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

img = cv2.resize(img, (64, 64))
img = img / 255.0

img = img.flatten().reshape(1, -1)

prediction = model.predict(img)

print("Predicted Gesture:", prediction[0])

with open("output.txt", "a") as f:
    f.write(f"\nPredicted Gesture: {prediction[0]}")