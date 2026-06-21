import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

data = []
labels = []

dataset_path = "leapGestRecog"

# Read dataset
for user_folder in os.listdir(dataset_path):
    user_path = os.path.join(dataset_path, user_folder)

    if os.path.isdir(user_path):
        for gesture_folder in os.listdir(user_path):
            gesture_path = os.path.join(user_path, gesture_folder)

            label = gesture_folder.split("_")[1]   # palm, fist, thumb...

            for img_file in os.listdir(gesture_path)[:100]:
                img_path = os.path.join(gesture_path, img_file)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (64, 64))
                img = img / 255.0

                data.append(img.flatten())
                labels.append(label)

X = np.array(data)
y = np.array(labels)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = SVC(kernel="rbf", C=10)

print("Training model...")
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print(report)

# Save model
joblib.dump(model, "gesture_model.pkl")

# Save output
with open("output.txt", "w") as f:
    f.write(f"Accuracy: {accuracy}\n\n")
    f.write(report)

print("Model saved as gesture_model.pkl")
print("Results saved in output.txt")