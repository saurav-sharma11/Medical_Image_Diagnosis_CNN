from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.optimizers import Adam


def build_cnn_model():

    model = Sequential(name="Medical_Image_Diagnosis_CNN")

    # Input Layer
    model.add(Input(shape=(224, 224, 3)))

    # ==========================
    # First Convolution Block
    # ==========================
    model.add(Conv2D(32, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # ==========================
    # Second Convolution Block
    # ==========================
    model.add(Conv2D(64, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # ==========================
    # Third Convolution Block
    # ==========================
    model.add(Conv2D(128, (3, 3), activation="relu", padding="same"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # ==========================
    # Fully Connected Layers
    # ==========================
    model.add(Flatten())

    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.5))

    model.add(Dense(1, activation="sigmoid"))

    # ==========================
    # Compile Model
    # ==========================
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ======================================
# Test Model
# ======================================

if __name__ == "__main__":

    cnn_model = build_cnn_model()

    cnn_model.summary()