import cv2
import socket
import struct
import numpy as np
import threading
import queue
import time
from ultralytics import YOLO
import torch


class YOLOStreamServer:
    def __init__(self, rtsp_url, host='0.0.0.0', port=9999):
        self.rtsp_url = rtsp_url
        self.host = host
        self.port = port
        self.running = False
        # Always keep only the newest frame to minimize latency.
        self.frame_queue = queue.Queue(maxsize=1)
        self.clients = []
        self.clients_lock = threading.Lock()
        self.frame_count = 0
        self.fps = 0.0
        self.send_fps = 0.0
        self.yolo_ms = 0.0
        self.read_ms = 0.0
        self.pipe_ms = 0.0
        self.encode_ms = 0.0
        self.send_ms = 0.0
        self.stream_size = (640, 480)   # output/overlay size
        self.yolo_stride = 2            # run YOLO every N frames (>=1)
        self.yolo_imgsz = 416           # smaller -> faster (trade accuracy)
        self.jpeg_quality = 60          # smaller -> faster/less bandwidth
        self.show_raw_processed = True # True = slower (np.hstack + divider)

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.use_half = bool(torch.cuda.is_available())
        if self.device != "cpu":
            torch.backends.cudnn.benchmark = True

        print(f"Model yükleniyor... (device={self.device})")
        self.model = YOLO('yolov8n.pt')
        try:
            self.model.fuse()
        except Exception:
            pass
        print("Model hazır!")



 
    def apply_yolo(self, frame):
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            verbose=False,
            conf=0.5,
            device=self.device,
            half=self.use_half,
            imgsz=self.yolo_imgsz,
        )[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.yolo_ms = (self.yolo_ms * 0.9) + (dt_ms * 0.1)

        for box in results.boxes:        
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)


        return frame

    def capture_and_process(self):
        print(f"RTSP bağlantısı kuruluyor: {self.rtsp_url}")
        cap = cv2.VideoCapture(self.rtsp_url)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if not cap.isOpened():
            print("RTSP bağlantısı kurulamadı!")
            self.running = False
            return
      
        print("RTSP bağlantısı başarılı!")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps and src_fps > 1:
            print(f"Kaynak FPS (raporlanan): {src_fps:.1f}")

        last_fps_time = time.time()
        last_fps_frame = 0

        while self.running:
            t_read0 = time.perf_counter()
            ret, frame = cap.read()
            read_ms = (time.perf_counter() - t_read0) * 1000.0
            self.read_ms = (self.read_ms * 0.9) + (read_ms * 0.1)
            if not ret:
                print("Frame alınamadı, yeniden bağlanıyor...")
                cap.release()
                time.sleep(2)
                cap = cv2.VideoCapture(self.rtsp_url)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                continue

            self.frame_count += 1
            t_pipe0 = time.perf_counter()

            now = time.time()
            if now - last_fps_time >= 1.0:
                dt = now - last_fps_time
                df = self.frame_count - last_fps_frame
                self.fps = (df / dt) if dt > 0 else 0.0
                last_fps_time = now
                last_fps_frame = self.frame_count

            frame = cv2.resize(frame, self.stream_size)

            raw_frame = frame.copy()

            processed_frame = frame
            if self.yolo_stride <= 1 or (self.frame_count % self.yolo_stride == 0):
                processed_frame = self.apply_yolo(processed_frame)

            if self.show_raw_processed:
                frame = np.hstack((raw_frame, processed_frame))
                h, w, _ = frame.shape
                mid = w // 2
                cv2.line(frame, (mid, 0), (mid, h - 1), (0, 0, 255), 2)
            else:
                frame = processed_frame

            pipe_ms = (time.perf_counter() - t_pipe0) * 1000.0
            self.pipe_ms = (self.pipe_ms * 0.9) + (pipe_ms * 0.1)

            line1 = f"FPS: {self.fps:.1f} | SEND: {self.send_fps:.1f}"
            line2 = f"YOLO: {self.yolo_ms:.0f}ms | ENC: {self.encode_ms:.0f}ms"

            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.8
            thickness = 2

            (w1, h1), _ = cv2.getTextSize(line1, font, scale, thickness)
            (w2, h2), _ = cv2.getTextSize(line2, font, scale, thickness)
            w = max(w1, w2)
            h = h1 + h2 + 16

            x, y = 10, 10
            cv2.rectangle(frame, (x, y), (x + w + 16, y + h), (0, 0, 0), -1)

            cv2.putText(frame, line1, (x + 8, y + h1 + 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            cv2.putText(frame, line2, (x + 8, y + h1 + h2 + 14), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"READ: {self.read_ms:.0f}ms | PIPE: {self.pipe_ms:.0f}ms",
                (x + 8, y + h1 + h2 + 42),
                font,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
                                                                                                                                   
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                break
          
            # keep only newest frame
            while not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass
        cap.release()

    def broadcast_frames(self):
        last_send_time = time.time()
        last_send_count = 0
        send_count = 0

        while self.running:
            try:
                frame = self.frame_queue.get(timeout=2)
            except queue.Empty:
                continue

            if frame is None or frame.size == 0:
                continue

            t_enc0 = time.perf_counter()
            ok, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if not ok:
                continue
            enc_ms = (time.perf_counter() - t_enc0) * 1000.0
            self.encode_ms = (self.encode_ms * 0.9) + (enc_ms * 0.1)

            data = buffer.tobytes()

            packed_size = struct.pack("!I", len(data))
            message = packed_size + data

            with self.clients_lock:
                disconnected = []
                for client in self.clients:
                    try:
                        t_send0 = time.perf_counter()
                        client.sendall(message)
                        send_ms = (time.perf_counter() - t_send0) * 1000.0
                        self.send_ms = (self.send_ms * 0.9) + (send_ms * 0.1)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        disconnected.append(client)
                        print("Bir istemci bağlantısı kesildi")

                for client in disconnected:
                    self.clients.remove(client)

            send_count += 1
            now = time.time()
            if now - last_send_time >= 1.0:
                dt = now - last_send_time
                df = send_count - last_send_count
                self.send_fps = (df / dt) if dt > 0 else 0.0
                last_send_time = now
                last_send_count = send_count
   

    def accept_clients(self, server_socket):
        while self.running:
            try:
                client_socket, addr = server_socket.accept()
                with self.clients_lock:
                    self.clients.append(client_socket)
                print(f"Yeni istemci bağlandı: {addr}")
            except OSError:
                break

    def start(self):
        self.running = True

        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((self.host, self.port))
        server_socket.listen(5)
        print(f"Sunucu başladı → Port: {self.port}")
                                                                                                                                                                                    
        threading.Thread(target=self.capture_and_process, daemon=True).start()
        threading.Thread(target=self.broadcast_frames, daemon=True).start()
        threading.Thread(target=self.accept_clients, args=(server_socket,), daemon=True).start()

        print("Durdurmak için CTRL+C")
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Sunucu kapatılıyor...")
            self.running = False
            server_socket.close()

    

if __name__ == "__main__":
    RTSP_URL = "http://10.0.0.31:4747/video"

    server = YOLOStreamServer(
        rtsp_url=RTSP_URL,
        host='0.0.0.0',
        port=9999
    )
    server.start()
