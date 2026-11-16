import os
import cv2
import numpy as np
import time
import threading
import queue
from typing import List, Dict, Any, Tuple

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

# Real-world estimated heights for common obstacle classes in meters
KNOWN_HEIGHTS = {
    "person": 1.70,
    "chair": 0.85,
    "bottle": 0.25,
    "cup": 0.12,
    "cell phone": 0.15,
    "book": 0.22,
    "remote": 0.18,
    "mouse": 0.10,
    "keyboard": 0.15,
    "backpack": 0.45,
    "handbag": 0.35,
    "suitcase": 0.60,
    "laptop": 0.28,
    "tv": 0.60,
    "car": 1.50,
    "bicycle": 1.00,
    "motorcycle": 1.10,
    "dog": 0.50,
    "cat": 0.30,
    "dining table": 0.75,
    "couch": 0.85,
    "bed": 0.60,
    "potted plant": 0.50,
    "box": 0.40,
    "umbrella": 0.70,
    "refrigerator": 1.70,
    "obstacle": 0.50
}

# Empirical camera focal length factor (pixel height at 1 meter distance for 480p/720p frame)
FOCAL_LENGTH_PIXELS = 650.0

class VoiceSpeaker:
    """Non-blocking background voice synthesis queue using pyttsx3."""
    def __init__(self):
        self.queue = queue.Queue(maxsize=3)
        self.last_spoken_time = 0.0
        self.last_spoken_text = ""
        self.enabled = pyttsx3 is not None
        if self.enabled:
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()

    def _worker(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)  # slightly faster, natural speech
            engine.setProperty("volume", 0.9)
            while True:
                text = self.queue.get()
                if text:
                    try:
                        engine.say(text)
                        engine.runAndWait()
                    except Exception as e:
                        print(f"[VoiceSpeaker] Error speaking: {e}")
                self.queue.task_done()
        except Exception as e:
            print(f"[VoiceSpeaker] Could not initialize engine in thread: {e}")

    def speak(self, text: str, min_interval_sec: float = 2.5):
        if not self.enabled or not text:
            return
        current_time = time.time()
        time_since_last = current_time - self.last_spoken_time

        # Idle messages shouldn't repeat incessantly
        is_idle_text = "path clear" in text.lower() or "center clear" in text.lower()
        if is_idle_text:
            if text == self.last_spoken_text and time_since_last < 15.0:
                return
            if time_since_last < 3.0:
                return
        else:
            # Active obstacle alert
            if text == self.last_spoken_text and time_since_last < min_interval_sec:
                return

        self.last_spoken_time = current_time
        self.last_spoken_text = text
        try:
            # Clear pending queue so we only speak the freshest guidance
            while not self.queue.empty():
                self.queue.get_nowait()
                self.queue.task_done()
        except Exception:
            pass
        try:
            self.queue.put_nowait(text)
        except queue.Full:
            pass

class VisionDetector:
    def __init__(self, model_name: str = "yolov8n.onnx", enable_voice: bool = True):
        self.model_name = model_name
        self.model = None
        self.speaker = VoiceSpeaker() if enable_voice else None
        self._load_model()

    def _load_model(self):
        if YOLO is not None:
            try:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                onnx_path = os.path.join(base_dir, "yolov8n.onnx")
                pt_path = os.path.join(base_dir, "yolov8n.pt")

                if os.path.exists(onnx_path):
                    print(f"[VisionDetector] Loading High-Speed ONNX Runtime CPU Model: {onnx_path}...")
                    self.model = YOLO(onnx_path, task="detect")
                    self.model_name = "yolov8n.onnx"
                    print("[VisionDetector] ONNX CPU Execution Provider active! (~20-25 FPS without GPU).")
                elif os.path.exists(pt_path):
                    print(f"[VisionDetector] Loading PyTorch Model on CPU: {pt_path}...")
                    self.model = YOLO(pt_path)
                    self.model_name = "yolov8n.pt"
                    print("[VisionDetector] PyTorch model loaded successfully.")
                else:
                    self.model = YOLO(self.model_name)
            except Exception as e:
                print(f"[VisionDetector] Warning: Could not load YOLO model: {e}")
                self.model = None
        else:
            print("[VisionDetector] ultralytics package not installed yet.")

    def estimate_distance(self, object_class: str, box_height_px: float) -> float:
        if box_height_px <= 0:
            return 9.9
        real_height = KNOWN_HEIGHTS.get(object_class.lower(), 0.9)
        # Distance = (Focal_length * Real_height) / Pixel_height
        distance = (FOCAL_LENGTH_PIXELS * real_height) / box_height_px
        return round(float(np.clip(distance, 0.3, 15.0)), 1)

    def determine_zone(self, cx: int, frame_width: int) -> str:
        """Determines if obstacle is in LEFT, CENTER, or RIGHT corridor zone."""
        left_bound = frame_width * 0.33
        right_bound = frame_width * 0.67
        if cx < left_bound:
            return "LEFT"
        elif cx > right_bound:
            return "RIGHT"
        else:
            return "CENTER"

    def analyze_navigation(self, detections: List[Dict[str, Any]], primary: Dict[str, Any] | None) -> Dict[str, Any]:
        """
        Evaluates Left, Center, and Right zones and decides best navigation action:
        - FORWARD: Path is clear.
        - TURN RIGHT: Obstacle ahead, right side has more clearance.
        - TURN LEFT: Obstacle ahead, left side has more clearance.
        - BACKWARD: Obstacle is dangerously close (<1.1m) or front path completely blocked.
        """
        if not detections or primary is None:
            return {
                "action": "FORWARD",
                "instruction": "Path is clear. Move Forward.",
                "voice_text": "Path clear. Move forward.",
                "arrow": "^ FORWARD ^",
                "color": (34, 197, 94)  # Green
            }

        left_clearance = min([d["distance_m"] for d in detections if d["zone"] == "LEFT"], default=99.0)
        center_clearance = min([d["distance_m"] for d in detections if d["zone"] == "CENTER"], default=99.0)
        right_clearance = min([d["distance_m"] for d in detections if d["zone"] == "RIGHT"], default=99.0)
        min_distance = min(left_clearance, center_clearance, right_clearance)

        obj_name = primary["class"].capitalize()
        dist = primary["distance_m"]

        # 1. EMERGENCY STOP & MOVE BACKWARD:
        # If any object is dangerously close right in front (< 1.1m), or if all 3 directions are blocked (< 1.8m)
        if center_clearance < 1.1 or (center_clearance < 1.8 and left_clearance < 1.8 and right_clearance < 1.8):
            return {
                "action": "BACKWARD",
                "instruction": f"DANGER: {obj_name} too close ({dist}m)! Move Backward.",
                "voice_text": f"Warning! {obj_name} too close at {dist} meters. Move backward.",
                "arrow": "v BACKWARD v",
                "color": (0, 0, 239)  # Red
            }

        # 2. CENTER OBSTACLE AVOIDANCE:
        # Center has an obstacle within 2.5 meters:
        if center_clearance < 2.5:
            # Check which side is clearer
            if right_clearance >= 1.8 and right_clearance >= left_clearance:
                return {
                    "action": "TURN RIGHT",
                    "instruction": f"{obj_name} ahead ({dist}m). Turn Right.",
                    "voice_text": f"{obj_name} ahead at {dist} meters. Turn right.",
                    "arrow": ">>> TURN RIGHT >>>",
                    "color": (0, 165, 255)  # Orange
                }
            elif left_clearance >= 1.8:
                return {
                    "action": "TURN LEFT",
                    "instruction": f"{obj_name} ahead ({dist}m). Turn Left.",
                    "voice_text": f"{obj_name} ahead at {dist} meters. Turn left.",
                    "arrow": "<<< TURN LEFT <<<",
                    "color": (0, 165, 255)  # Orange
                }
            else:
                return {
                    "action": "BACKWARD",
                    "instruction": f"Path blocked by {obj_name} ({dist}m). Move Backward.",
                    "voice_text": f"Path blocked. Obstacle at {dist} meters. Move backward.",
                    "arrow": "v MOVE BACKWARD v",
                    "color": (0, 0, 239)  # Red
                }

        # 3. SIDE OBSTACLES (Center is clear, but Left or Right has a close obstacle):
        if left_clearance < 1.5:
            left_obj = next((d["class"].capitalize() for d in detections if d["zone"] == "LEFT"), "Obstacle")
            return {
                "action": "TURN RIGHT",
                "instruction": f"{left_obj} on Left ({left_clearance}m). Steer Right.",
                "voice_text": f"{left_obj} on left. Steer right.",
                "arrow": ">>> KEEP RIGHT >>>",
                "color": (0, 165, 255)  # Orange
            }

        if right_clearance < 1.5:
            right_obj = next((d["class"].capitalize() for d in detections if d["zone"] == "RIGHT"), "Obstacle")
            return {
                "action": "TURN LEFT",
                "instruction": f"{right_obj} on Right ({right_clearance}m). Steer Left.",
                "voice_text": f"{right_obj} on right. Steer left.",
                "arrow": "<<< KEEP LEFT <<<",
                "color": (0, 165, 255)  # Orange
            }

        # 4. If all obstacles are further than 2.5m:
        if min_distance < 3.5:
            return {
                "action": "FORWARD",
                "instruction": f"{obj_name} visible at {dist}m. Proceed with caution.",
                "voice_text": f"{obj_name} ahead at {dist} meters. Proceed.",
                "arrow": "^ CAUTION FORWARD ^",
                "color": (0, 165, 255)  # Orange
            }

        # 5. Completely clear
        return {
            "action": "FORWARD",
            "instruction": "Path is clear. Move Forward.",
            "voice_text": "Path clear. Move forward.",
            "arrow": "^ FORWARD ^",
            "color": (34, 197, 94)  # Green
        }

    def process_frame(self, frame: np.ndarray, source_label: str = "MOBILE CAM · HD", trigger_voice: bool = True) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Runs YOLOv8 detection on input OpenCV frame.
        Calculates obstacle distance, corridor zone, and recommends direction.
        Draws bounding boxes, distance tags, zone guidelines, and HUD banner.
        Returns: (annotated_frame, detections_list, summary_status)
        """
        h, w = frame.shape[:2]
        detections = []
        closest_distance = 999.0
        primary_obstacle = None

        if self.model is not None:
            # Sensitive obstacle detection: conf=0.25 detects everyday objects reliably
            results = self.model.predict(frame, imgsz=320, verbose=False, conf=0.25, max_det=10)
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = self.model.names[cls_id]
                    conf = float(box.conf[0].item())
                    conf_pct = int(round(conf * 100))

                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, xyxy)
                    box_h = y2 - y1

                    dist = self.estimate_distance(cls_name, box_h)
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    zone = self.determine_zone(cx, w)

                    det_info = {
                        "class": cls_name,
                        "confidence_pct": conf_pct,
                        "distance_m": dist,
                        "zone": zone,
                        "bbox": [x1, y1, x2, y2],
                        "center": [cx, cy]
                    }
                    detections.append(det_info)

                    # Prioritize closest obstacle in center/path
                    if dist < closest_distance:
                        closest_distance = dist
                        primary_obstacle = det_info

                    # Bounding Box Color
                    color = (34, 197, 94)  # Green
                    if dist < 1.8:
                        color = (0, 0, 239)  # Red for danger
                    elif dist < 3.0:
                        color = (0, 165, 255) # Orange for caution

                    # Box and targeting crosshairs
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cross_size = 10
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), color, 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), color, 2)

                    # Box Badge Label: e.g. "Person 94% | 2.4m [CENTER]"
                    label = f"{cls_name.capitalize()} {conf_pct}% | {dist}m [{zone}]"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
                    tag_y1 = max(0, y1 - th - 8)
                    cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 12, y1), color, -1)
                    cv2.putText(frame, label, (x1 + 6, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "VTRC AI Vision Stream Ready", (20, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Subtle corridor guidelines (Left 33% & Right 67%)
        l_x = int(w * 0.33)
        r_x = int(w * 0.67)
        for y_dash in range(40, h - 45, 20):
            cv2.line(frame, (l_x, y_dash), (l_x, y_dash + 10), (100, 116, 139), 1)
            cv2.line(frame, (r_x, y_dash), (r_x, y_dash + 10), (100, 116, 139), 1)

        # Analyze navigation direction (Forward, Left, Right, Backward)
        nav_decision = self.analyze_navigation(detections, primary_obstacle)

        # Speak voice instruction asynchronously
        if trigger_voice and self.speaker:
            self.speaker.speak(nav_decision["voice_text"])

        # HUD Overlay 1: Top Left - LIVE FEED
        cv2.rectangle(frame, (10, 10), (120, 36), (15, 23, 42), -1)
        cv2.circle(frame, (22, 23), 5, (0, 0, 255), -1)
        cv2.putText(frame, "LIVE FEED", (32, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        # HUD Overlay 2: Top Right - Source label
        (stw, _), _ = cv2.getTextSize(source_label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(frame, (w - stw - 24, 10), (w - 10, 36), (15, 23, 42), -1)
        cv2.putText(frame, source_label, (w - stw - 18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        # HUD Overlay 3: Bottom Navigation Direction Guidance Banner
        banner_h = 36
        cv2.rectangle(frame, (0, h - banner_h), (w, h), (15, 23, 42), -1)
        action_text = f"ACTION: {nav_decision['arrow']}  |  {nav_decision['instruction']}"
        cv2.putText(frame, action_text, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, nav_decision["color"], 2, cv2.LINE_AA)

        # Safety status definition
        safety_status = "CLEAR"
        if primary_obstacle:
            if primary_obstacle["distance_m"] < 1.8:
                safety_status = "DANGER"
            elif primary_obstacle["distance_m"] < 3.0:
                safety_status = f"CAUTION ({primary_obstacle['distance_m']} m)"

        summary = {
            "total_obstacles": len(detections),
            "primary": primary_obstacle,
            "safety_status": safety_status,
            "closest_distance_m": closest_distance if primary_obstacle else None,
            "recommended_action": nav_decision["action"],
            "instruction": nav_decision["instruction"],
            "voice_text": nav_decision["voice_text"],
            "arrow": nav_decision["arrow"]
        }

        return frame, detections, summary
