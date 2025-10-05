# command-line argument parsing
import argparse
# decode images from base64
import base64
# timestamps for saving frames
from datetime import datetime
# filesystem operations
import os
# high-level file operations
import shutil
# numerical computations
import numpy as np
# real-time server
import socketio
# concurrent networking
import eventlet
# WSGI server for Flask
import eventlet.wsgi
# image processing
from PIL import Image
# web framework
from flask import Flask
# input/output stream handling
from io import BytesIO

# load saved Keras model
from keras.models import load_model

# custom preprocessing and helpers
import utils

# initialize socket server
sio = socketio.Server()
# Flask app
app = Flask(__name__)
# global variables for model and last image
model = None
prev_image_array = None

# autonomous car speed limits
MAX_SPEED = 25
MIN_SPEED = 10
speed_limit = MAX_SPEED  # current speed limit


@sio.on('telemetry')
def telemetry(sid, data):
    if data:
        # read current telemetry values
        steering_angle = float(data["steering_angle"])
        throttle = float(data["throttle"])
        speed = float(data["speed"])
        # decode center camera image
        image = Image.open(BytesIO(base64.b64decode(data["image"])))
        try:
            image = np.asarray(image)       # convert to numpy array
            image = utils.preprocess(image) # apply preprocessing
            image = np.array([image])       # model expects batch dimension

            # predict steering angle
            steering_angle = float(model.predict(image, batch_size=1))

            # adjust throttle based on speed and speed limit
            global speed_limit
            if speed > speed_limit:
                speed_limit = MIN_SPEED  # slow down if exceeding limit
            else:
                speed_limit = MAX_SPEED
            throttle = 1.0 - steering_angle**2 - (speed/speed_limit)**2

            # print current control values
            print('{} {} {}'.format(steering_angle, throttle, speed))
            send_control(steering_angle, throttle)
        except Exception as e:
            print(e)

        # optionally save current frame
        if args.image_folder != '':
            timestamp = datetime.utcnow().strftime('%Y_%m_%d_%H_%M_%S_%f')[:-3]
            image_filename = os.path.join(args.image_folder, timestamp)
            image.save('{}.jpg'.format(image_filename))
    else:
        # if no data, switch to manual control
        sio.emit('manual', data={}, skip_sid=True)


@sio.on('connect')
def connect(sid, environ):
    # new client connected
    print("connect ", sid)
    send_control(0, 0)  # initialize control


def send_control(steering_angle, throttle):
    """Send steering and throttle commands to the simulator."""
    sio.emit(
        "steer",
        data={
            'steering_angle': str(steering_angle),
            'throttle': str(throttle)
        },
        skip_sid=True
    )


if __name__ == '__main__':
    # parse command-line arguments
    parser = argparse.ArgumentParser(description='Remote Driving')
    parser.add_argument(
        'model',
        type=str,
        help='Path to model h5 file. Model should be on the same path.'
    )
    parser.add_argument(
        'image_folder',
        type=str,
        nargs='?',
        default='',
        help='Folder to save run images.'
    )
    args = parser.parse_args()

    # load trained model
    model = load_model(args.model)

    # setup image folder if recording
    if args.image_folder != '':
        print("Creating image folder at {}".format(args.image_folder))
        if not os.path.exists(args.image_folder):
            os.makedirs(args.image_folder)
        else:
            shutil.rmtree(args.image_folder)
            os.makedirs(args.image_folder)
        print("RECORDING THIS RUN ...")
    else:
        print("NOT RECORDING THIS RUN ...")

    # wrap Flask app with SocketIO middleware
    app = socketio.Middleware(sio, app)

    # start server
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
