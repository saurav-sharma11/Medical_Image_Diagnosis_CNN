import os
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from model import build_cnn_model

# ==========================================
# Project Configuration
# ==========================================

TRAIN_DIR = "dataset/chest_xray/train"
VAL_DIR = "dataset/chest_xray/val"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ==========================================
# Check Dataset
# ==========================================

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

if not os.path.exists(VAL_DIR):
    raise FileNotFoundError(f"Validation folder not found: {VAL_DIR}")

# ==========================================
# Image Data Generators
# ==========================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

# ==========================================
# Load Dataset
# ==========================================

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

validation_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# ==========================================
# Build Model
# ==========================================

model = build_cnn_model()

print("\nCNN Model Created Successfully!\n")

model.summary()

# ==========================================
# Callbacks
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath="models/cnn_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ==========================================
# Train Model
# ==========================================

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[early_stopping, checkpoint]
)

print("\nTraining Completed Successfully!")

# ==========================================
# Plot Accuracy
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.grid(True)

plt.show()

# ==========================================
# Plot Loss
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.grid(True)

plt.show()