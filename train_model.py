

import os
import cv2
import csv
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Lambda,
    Cropping2D,
    Conv2D,
    Dense,
    Flatten,
    Dropout
)

# ==========================================================
# 1. Load driving log
# ==========================================================

CSV_PATH = 'data/driving_log_fixed.csv'   # adjust if needed

# Your CSV has no header row, so we specify column names
column_names = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']

print(f"Loading driving log from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH, header=None, names=column_names)

print("First few rows of the log:")
print(df.head())

# Optional: if you moved images into a local folder, normalize paths here.
# For now, we assume the absolute paths in the CSV are valid on this machine.


# ==========================================================
# 2. Build list of samples
# ==========================================================

# Convert DataFrame rows to list of lists
samples = df.values.tolist()
print(f"Total samples found in CSV: {len(samples)}")

train_samples, validation_samples = train_test_split(
    samples, test_size=0.2, random_state=42
)
print(f"Training samples: {len(train_samples)}")
print(f"Validation samples: {len(validation_samples)}")


# ==========================================================
# 3. Data generator with augmentation
# ==========================================================

def load_image(path):
    """
    Reads an image from disk and converts BGR (cv2 default) to RGB.
    Returns None if loading fails.
    """
    if path is None or (isinstance(path, float) and np.isnan(path)):
        return None

    path = str(path).strip().replace('\\', '\\')  # normalize a bit
    if not os.path.isfile(path):
        # Print once in a while if paths are wrong
        # print(f"Warning: file not found: {path}")
        return None

    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def generator(samples, batch_size=32):
    """
    Yields batches of (images, steering angles) with augmentation:
      - center image + flipped
      - left & right images with steering correction
    """
    num_samples = len(samples)
    correction = 0.2  # steering correction for left/right cameras

    while True:  # loop forever for Keras
        shuffle(samples)
        for offset in range(0, num_samples, batch_size):
            batch_samples = samples[offset:offset + batch_size]

            images = []
            angles = []

            for line in batch_samples:
                center_path, left_path, right_path, steering, throttle, brake, speed = line
                steering = float(steering)

                # ----- center image -----
                center_image = load_image(center_path)
                if center_image is not None:
                    images.append(center_image)
                    angles.append(steering)

                    # flipped center
                    flipped = cv2.flip(center_image, 1)
                    images.append(flipped)
                    angles.append(-steering)

                # ----- left image -----
                left_image = load_image(left_path)
                if left_image is not None:
                    images.append(left_image)
                    angles.append(steering + correction)

                # ----- right image -----
                right_image = load_image(right_path)
                if right_image is not None:
                    images.append(right_image)
                    angles.append(steering - correction)

            if len(images) == 0:
                continue  # avoid yielding empty batch

            X = np.array(images)
            y = np.array(angles)
  
            yield shuffle(X, y)


batch_size = 32
train_generator = generator(train_samples, batch_size=batch_size)
validation_generator = generator(validation_samples, batch_size=batch_size)


# ==========================================================
# 4. Define Nvidia-style model
#    (matches Udacity expectations: 160x320x3 input)
# ==========================================================

def build_model():
    model = Sequential()

    # Normalization: 0-255 -> -0.5 to +0.5
    model.add(Lambda(lambda x: x / 255.0 - 0.5, input_shape=(160, 320, 3)))

    # Crop out sky / hood: keep center of road
    # Top 70, bottom 25 rows cropping is common (160 - 70 - 25 = 65)
    model.add(Cropping2D(cropping=((70, 25), (0, 0))))

    # Nvidia architecture
    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))

    model.add(Flatten())
    model.add(Dropout(0.5))

    model.add(Dense(100, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(50, activation='relu'))
    model.add(Dense(10, activation='relu'))
    model.add(Dense(1))  # steering angle

    model.compile(loss='mse', optimizer='adam')
    return model


model = build_model()
model.summary()


# ==========================================================
# 5. Train
# ==========================================================

epochs = 5  # start with 5–10, then adjust

steps_per_epoch = len(train_samples) * 4 // batch_size
val_steps = len(validation_samples) * 4 // batch_size
# *4 is a rough multiplier for augmentations (center+flip+left+right)

print("Starting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=validation_generator,
    validation_steps=val_steps,
    epochs=epochs,
    verbose=1
)

print("Training complete. Saving model...")
model.save('model.h5')
print("Saved model as model.h5")


final_val_mse = history.history["val_loss"][-1]
final_val_rmse = np.sqrt(final_val_mse)

print(f"Final Validation MSE  (val_loss): {final_val_mse:.8f}")
print(f"Final Validation RMSE: {final_val_rmse:.8f}")

import matplotlib.pyplot as plt

# Extract loss values
train_loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(1, len(train_loss) + 1)

# Plot
plt.figure(figsize=(8,5))
plt.plot(epochs, train_loss, 'b-', label='Training MSE')
plt.plot(epochs, val_loss, 'r-', label='Validation MSE')

plt.title('Training vs Validation Loss (MSE)')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.grid(True)

plt.show()


