import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the trained model
model = load_model("models/cnn_model.keras")

# Labels
classes = ["NORMAL", "PNEUMONIA"]


def predict_image(image_path):
    # Load image
    img = image.load_img(image_path, target_size=(224, 224))

    # Convert to array
    img_array = image.img_to_array(img)

    # Normalize
    img_array = img_array / 255.0

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)

    probability = float(prediction[0][0])

    if probability >= 0.5:
        predicted_class = "PNEUMONIA"
        confidence = probability * 100
    else:
        predicted_class = "NORMAL"
        confidence = (1 - probability) * 100

    print(f"\nPrediction : {predicted_class}")
    print(f"Confidence : {confidence:.2f}%")

    return predicted_class, confidence


if __name__ == "__main__":
    image_path = input("Enter image path: ")
    predict_image(image_path)