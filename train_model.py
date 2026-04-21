import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

DATASET_PATH = "dataset"

X = []
y = []

labels = os.listdir(DATASET_PATH)

for label in labels:
    folder = os.path.join(DATASET_PATH, label)

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path)
        img = cv2.resize(img,(64,64))
        img = img.flatten()

        X.append(img)
        y.append(label)

print("Total samples:",len(X))

model = RandomForestClassifier()
model.fit(X,y)

pickle.dump(model,open("sign_model.pkl","wb"))

print("✅ Model trained and saved")