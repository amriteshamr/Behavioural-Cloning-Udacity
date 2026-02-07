import cv2
import numpy as np
import random

# Final network input size
IMG_HEIGHT = 66
IMG_WIDTH = 200
IMG_CHANNELS = 3  # keep RGB

def crop(img):
    # Remove sky & car hood (tweak if needed)
    h, w, _ = img.shape
    return img[int(h * 0.35):int(h * 0.9), :, :]

def resize(img):
    return cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

def normalize(img):
    # Scale to [-1, 1]
    return img.astype(np.float32) / 127.5 - 1.0

def preprocess(img):
    """Basic preprocessing: crop, resize, normalize."""
    img = crop(img)
    img = resize(img)
    img = normalize(img)
    return img

# --------- Data augmentation helpers ----------

def random_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    factor = 0.5 + np.random.uniform()  # [0.5, 1.5)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

def random_pan(img):
    h, w, _ = img.shape
    x_shift = int(w * 0.1 * (np.random.rand() - 0.5))
    y_shift = int(h * 0.1 * (np.random.rand() - 0.5))
    M = np.float32([[1, 0, x_shift], [0, 1, y_shift]])
    return cv2.warpAffine(img, M, (w, h))

def random_zoom(img):
    h, w, _ = img.shape
    zoom = 1 + (np.random.rand() * 0.3)   # up to 30% zoom
    nh, nw = int(h * zoom), int(w * zoom)
    img = cv2.resize(img, (nw, nh))
    x_start = (nw - w) // 2
    y_start = (nh - h) // 2
    return img[y_start:y_start + h, x_start:x_start + w]

def random_flip(img, steering):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering
    return img, steering

def augment(img, steering):
    # Apply a random subset of augmentations
    if np.random.rand() < 0.5:
        img = random_brightness(img)
    if np.random.rand() < 0.5:
        img = random_pan(img)
    if np.random.rand() < 0.5:
        img = random_zoom(img)
    img, steering = random_flip(img, steering)
    return img, steering
