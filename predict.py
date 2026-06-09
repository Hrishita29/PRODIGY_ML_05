import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("food_model.h5")

# Class names (IMPORTANT: must match training folder order)
classes = ["burger", "ice_cream", "pizza", "greek_salad", "sushi"]

# Calories mapping
calories = {
    "pizza": "285 kcal",
    "burger": "295 kcal",
    "ice_cream": "207 kcal",
    "greek_salad": "150 kcal",
    "sushi": "200 kcal"
}

# Load image
img_path = "test.jpg"
img = cv2.imread(img_path)

# Preprocess image
img = cv2.resize(img, (128, 128))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Prediction
prediction = model.predict(img)
predicted_index = np.argmax(prediction)

food = classes[predicted_index]

# Output
print("\nPredicted Food:", food)
print("Estimated Calories:", calories[food])