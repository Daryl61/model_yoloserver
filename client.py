import os
import socket
import struct
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

app = Flask(__name__)

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 9999


def receive_frames():
    """Sürekli olarak birleşik (ham+model) JPEG frame'leri al ve tarayıcıya gönder."""
    while True:
        try:
            client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket.connect((SERVER_HOST, SERVER_PORT))
            print("Server bağlandı")

            data = b""
            payload_size = struct.calcsize("!I")

            while True:
                while len(data) < payload_size:
                    packet = client_socket.recv(131072)
                    if not packet:
                        raise ConnectionError
                    data += packet

                packed_size = data[:payload_size]
                data = data[payload_size:]
                msg_size = struct.unpack("!I", packed_size)[0]

                while len(data) < msg_size:
                    chunk = client_socket.recv(131072)
                    if not chunk:
                        raise ConnectionError
                    data += chunk

                frame_data = data[:msg_size]
                data = data[msg_size:]

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_data + b"\r\n"
                )

        except Exception as e:
            print("Server bağlantısı kesildi, yeniden bağlanıyor...", e)
            time.sleep(2)


def receive_one_frame() -> bytes:

    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect((SERVER_HOST, SERVER_PORT))

    data = b""
    payload_size = struct.calcsize("!I")

    # header
    while len(data) < payload_size:
        packet = client_socket.recv(131072)
        if not packet:
            client_socket.close()
            raise ConnectionError("Sunucudan veri alınamadı")
        data += packet

    packed_size = data[:payload_size]
    data = data[payload_size:]
    msg_size = struct.unpack("!I", packed_size)[0]

    
    while len(data) < msg_size:
        packet = client_socket.recv(131072)
        if not packet:
            client_socket.close()
            raise ConnectionError("Frame tamamlanamadı")
        data += packet

    frame_data = data[:msg_size]
    client_socket.close()
    return frame_data


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/captures", methods=["POST"])
def take_capture():
    
        jpeg_bytes = receive_one_frame()
        np_arr = np.frombuffer(jpeg_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


        h, w, _ = img.shape
        mid = w // 2
        raw = img[:, :mid] 

        os.makedirs("captures", exist_ok=True)
        filename = datetime.now().strftime("capture_%Y%m%d_%H%M%S.jpg")
        path = os.path.join("captures", filename)
        cv2.imwrite(path, raw)

        return jsonify({"ok": True, "filename": filename})
 
@app.route("/video_feed")
def video_feed():
    return Response(
        receive_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


if __name__ == "__main__":
    print("Flask client başladı")
    app.run(host="0.0.0.0", port=5000, threaded=True)