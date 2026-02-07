import base64
from io import BytesIO

import eventlet
import numpy as np
from PIL import Image
from flask import Flask
import socketio
from keras.models import load_model

# --- Socket.IO + Flask setup ---
sio = socketio.Server()
app = Flask(__name__)

# --- Load model ---
print("Loading model...")
model = load_model("model.h5")
print("Model loaded.")

# for steering smoothing
prev_steering = 0.0


def preprocess(image):
    """
    Preprocess simulator image for the GitHub model:

    - image: RGB numpy array, shape (160, 320, 3)
    - crop: remove top 60px (sky) and bottom 25px (hood) → (75, 320, 3)
    - resize: to (200, 66)
    - normalize: [0, 255] → [0, 1]
    """
    # crop sky + hood
    image = image[60:-25, :, :]  # now ~75x320x3

    # resize to (200, 66)  -> (width, height)
    image = Image.fromarray(image)
    image = image.resize((200, 66))
    image = np.asarray(image)

    # normalize
    image = image.astype(np.float32) / 255.0

    return image


@sio.on("telemetry")
def telemetry(sid, data):
    global prev_steering

    if data:
        # read simulator data
        speed = float(data["speed"])
        img_str = data["image"]

        # decode base64 → PIL → numpy
        image_bytes = base64.b64decode(img_str)
        image = Image.open(BytesIO(image_bytes))
        image = image.convert("RGB")
        image = np.asarray(image)  # (160, 320, 3)

        # preprocess to (66, 200, 3) with normalization
        image = preprocess(image)
        image = np.expand_dims(image, axis=0)  # (1, 66, 200, 3)

        # predict steering
        steering = float(model.predict(image, verbose=0)[0])

        # smoothing
        alpha = 0.2  # 0 = very smooth, 1 = no smoothing
        steering = alpha * steering + (1.0 - alpha) * prev_steering
        prev_steering = steering

        # throttle logic
        max_throttle = 0.35
        min_throttle = 0.15
        # more steering → slower
        throttle = max(min_throttle, max_throttle * (1 - abs(steering) * 2))

        print(f"SEND: steering={steering:.4f}, throttle={throttle:.4f}, speed={speed:.2f}")
        send_control(steering, throttle)
    else:
        # manual mode / no data
        send_control(0.0, 0.0)


@sio.on("connect")
def connect(sid, environ):
    print("Simulator connected:", sid)
    send_control(0.0, 0.0)


def send_control(steering_angle, throttle):
    sio.emit(
        "steer",
        data={"steering_angle": str(steering_angle), "throttle": str(throttle)},
        skip_sid=True,
    )


if __name__ == "__main__":
    # wrap Flask app with Socket.IO
    app = socketio.WSGIApp(sio, app)
    print("Starting eventlet Socket.IO server on port 4567...")
    eventlet.wsgi.server(eventlet.listen(("", 4567)), app)
