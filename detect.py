import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

MODEL_PATH = "plant_disease_efficientnet.keras"
CLASS_NAMES_PATH = "class_names.txt"


def load_class_names():
    class_names = {}

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if ":" in line:
                index, name = line.split(":", 1)
                class_names[int(index.strip())] = name.strip()

    return class_names


def main():
    if not os.path.exists(MODEL_PATH):
        print("Model file not found:", MODEL_PATH)
        return

    if not os.path.exists(CLASS_NAMES_PATH):
        print("Class names file not found:", CLASS_NAMES_PATH)
        return

    image_path = input(
        "Enter leaf image path (example: leaf.jpg): "
    ).strip().strip('"')

    if not os.path.exists(image_path):
        print("Image file not found:", image_path)
        return

    print("Loading AI model...")

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = load_class_names()

    img = image.load_img(image_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)[0]

    top_indices = np.argsort(predictions)[::-1][:5]

    print("\nTop predictions:")
    for index in top_indices:
        name = class_names.get(int(index), f"Class {index}")
        confidence = float(predictions[index]) * 100
        print(f"{name}: {confidence:.2f}%")

    print(
        "\nNote: These are model estimates, not a confirmed diagnosis."
    )


if __name__ == "__main__":
    main()