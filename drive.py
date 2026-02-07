import socketio
import eventlet
import numpy as np
from flask import Flask
from keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import cv2

sio = socketio.Server()
app = Flask(__name__)

speed_limit = 10


def img_preprocess(img):
    """
    IMPORTANT:
    This version keeps the image at 160x320x3 because your model expects that.
    Do NOT crop/resize here if the model has Cropping2D/Lambda inside it.
    """
    # Optional: convert color space ONLY if your model was trained that way.
    # If unsure, comment this out and keep RGB.
    # img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)

    img = img.astype(np.float32) / 255.0
    return img


@sio.on('telemetry')
def telemetry(sid, data):
    speed = float(data['speed'])

    # Decode image from simulator (RGB)
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)  # (160, 320, 3)

    # Preprocess (keep shape 160x320x3)
    image = img_preprocess(image)
    image = np.expand_dims(image, axis=0)  # (1, 160, 320, 3)

    # Predict steering
    steering_angle = float(model.predict(image, verbose=0)[0])

    # Simple throttle control
    throttle = 1.0 - speed / speed_limit
    throttle = max(0.1, min(throttle, 0.35))  # keep within a safe range

    print(f"{steering_angle:.4f} {throttle:.4f} {speed:.2f}")
    send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })


if __name__ == '__main__':
    model = load_model('model.h5')
    print("Model input shape:", model.input_shape)  # should show (None, 160, 320, 3)

    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)

    