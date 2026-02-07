import argparse
import numpy as np
import cv2
import tensorflow as tf

# --------- PREPROCESSING (must match your drive.py) ----------
def img_preprocess(img):
    # img is RGB (H,W,3) in your training/drive pipeline
    img = img[60:135, :, :]                 # crop
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))        # resize to Nvidia style
    img = img / 255.0
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model.h5", help="Path to model.h5")
    parser.add_argument("--image", required=True, help="Path to an image file")
    args = parser.parse_args()

    # Load model
    model = tf.keras.models.load_model(args.model)

    # Load image (OpenCV loads BGR) -> convert to RGB
    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Preprocess and predict
    x = img_preprocess(rgb)
    x = np.expand_dims(x, axis=0)  # (1, 66, 200, 3)

    steering = float(model.predict(x, verbose=0)[0])
    print(f"Predicted steering angle: {steering:.6f}")

if __name__ == "__main__":
    main()
