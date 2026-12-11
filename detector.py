import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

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
    "obstacle": 0.50,
}

# Empirical camera focal length factor (pixel height at 1 meter distance for 480p/720p frame)
FOCAL_LENGTH_PIXELS = 650.0


class VisionDetector:
    def __init__(self, model_name: str = "yolov8n.onnx"):
        self.model_name = model_name
        self.model = None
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

    def analyze_navigation(
        self, detections: List[Dict[str, Any]], primary: Dict[str, Any] | None
    ) -> Dict[str, Any]:
        """
        Evaluates Left, Center, and Right zones and decides best navigation action:
        - MOVE FORWARD: Path is clear.
        - MOVE RIGHT: Obstacle on Left or Center, right side has more clearance.
        - MOVE LEFT: Obstacle on Right or Center, left side has more clearance.
        - MOVE BACKWARD: Obstacle dangerously close (<0.9m) or all directions blocked.
        """
        if not detections or primary is None:
            return {
                "action": "MOVE FORWARD",
                "instruction": "Path is clear. Move Forward.",
                "arrow": "^ MOVE FORWARD ^",
                "color": (34, 197, 94),  # Green
            }

        left_clearance = min(
            [d["distance_m"] for d in detections if d["zone"] == "LEFT"], default=99.0
        )
        center_clearance = min(
            [d["distance_m"] for d in detections if d["zone"] == "CENTER"], default=99.0
        )
        right_clearance = min(
            [d["distance_m"] for d in detections if d["zone"] == "RIGHT"], default=99.0
        )
        min_distance = min(left_clearance, center_clearance, right_clearance)

        obj_name = primary["class"].capitalize()
        dist = primary["distance_m"]

        # 1. CRITICAL CLOSE-RANGE OBSTACLE OR ALL PATHS BLOCKED -> MOVE BACKWARD
        if center_clearance < 0.9 or (
            center_clearance < 1.6 and left_clearance < 1.6 and right_clearance < 1.6
        ):
            return {
                "action": "MOVE BACKWARD",
                "instruction": f"Stop & Move Backward — {obj_name} too close ({dist}m)!",
                "arrow": "v MOVE BACKWARD v",
                "color": (0, 0, 239),  # Red
            }

        # 2. CENTER OBSTACLE AVOIDANCE -> DECIDE MOVE LEFT OR MOVE RIGHT
        if center_clearance < 2.6:
            if right_clearance >= 1.5 and right_clearance >= left_clearance:
                return {
                    "action": "MOVE RIGHT",
                    "instruction": f"Move Right — {obj_name} ahead ({dist}m)",
                    "arrow": ">>> MOVE RIGHT >>>",
                    "color": (0, 165, 255),  # Orange
                }
            elif left_clearance >= 1.5:
                return {
                    "action": "MOVE LEFT",
                    "instruction": f"Move Left — {obj_name} ahead ({dist}m)",
                    "arrow": "<<< MOVE LEFT <<<",
                    "color": (0, 165, 255),  # Orange
                }
            else:
                return {
                    "action": "MOVE BACKWARD",
                    "instruction": f"Move Backward — Path blocked by {obj_name} ({dist}m)",
                    "arrow": "v MOVE BACKWARD v",
                    "color": (0, 0, 239),  # Red
                }

        # 3. SIDE OBSTACLE AVOIDANCE -> STEER TO CLEAR SIDE
        if left_clearance < 1.8 and right_clearance >= left_clearance:
            left_obj = next(
                (d["class"].capitalize() for d in detections if d["zone"] == "LEFT"),
                "Obstacle",
            )
            return {
                "action": "MOVE RIGHT",
                "instruction": f"Move Right — {left_obj} on Left ({left_clearance}m)",
                "arrow": ">>> MOVE RIGHT >>>",
                "color": (0, 165, 255),  # Orange
            }

        if right_clearance < 1.8:
            right_obj = next(
                (d["class"].capitalize() for d in detections if d["zone"] == "RIGHT"),
                "Obstacle",
            )
            return {
                "action": "MOVE LEFT",
                "instruction": f"Move Left — {right_obj} on Right ({right_clearance}m)",
                "arrow": "<<< MOVE LEFT <<<",
                "color": (0, 165, 255),  # Orange
            }

        # 4. DISTANT OBSTACLE DETECTED -> MOVE FORWARD WITH CAUTION
        if min_distance < 3.5:
            return {
                "action": "MOVE FORWARD",
                "instruction": f"Move Forward — {obj_name} at {dist}m",
                "arrow": "^ MOVE FORWARD ^",
                "color": (0, 165, 255),  # Orange
            }

        # 5. COMPLETELY CLEAR
        return {
            "action": "MOVE FORWARD",
            "instruction": "Path is clear. Move Forward.",
            "arrow": "^ MOVE FORWARD ^",
            "color": (34, 197, 94),  # Green
        }

    def process_frame(
        self, frame: np.ndarray, source_label: str = "WS LIVE · HD"
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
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
            results = self.model.predict(
                frame, imgsz=320, verbose=False, conf=0.25, max_det=10
            )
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
                        "center": [cx, cy],
                    }
                    detections.append(det_info)

                    if dist < closest_distance:
                        closest_distance = dist
                        primary_obstacle = det_info

                    color = (34, 197, 94)  # Green
                    if dist < 1.8:
                        color = (0, 0, 239)  # Red for danger
                    elif dist < 3.0:
                        color = (0, 165, 255)  # Orange for caution

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cross_size = 10
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), color, 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), color, 2)

                    label = f"{cls_name.capitalize()} {conf_pct}% | {dist}m [{zone}]"
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2
                    )
                    tag_y1 = max(0, y1 - th - 8)
                    cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 12, y1), color, -1)
                    cv2.putText(
                        frame,
                        label,
                        (x1 + 6, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
        else:
            cv2.putText(
                frame,
                "VTRC AI Vision Stream Ready",
                (20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Corridor guidelines (Left 33% & Right 67%)
        l_x = int(w * 0.33)
        r_x = int(w * 0.67)
        for y_dash in range(40, h - 45, 20):
            cv2.line(frame, (l_x, y_dash), (l_x, y_dash + 10), (100, 116, 139), 1)
            cv2.line(frame, (r_x, y_dash), (r_x, y_dash + 10), (100, 116, 139), 1)

        nav_decision = self.analyze_navigation(detections, primary_obstacle)

        # HUD Overlay 1: Top Left - LIVE FEED
        cv2.rectangle(frame, (10, 10), (120, 36), (15, 23, 42), -1)
        cv2.circle(frame, (22, 23), 5, (0, 0, 255), -1)
        cv2.putText(
            frame,
            "LIVE FEED",
            (32, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # HUD Overlay 2: Top Right - Source label
        (stw, _), _ = cv2.getTextSize(source_label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(frame, (w - stw - 24, 10), (w - 10, 36), (15, 23, 42), -1)
        cv2.putText(
            frame,
            source_label,
            (w - stw - 18, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # HUD Overlay 3: Bottom Navigation Direction Guidance Banner
        banner_h = 36
        cv2.rectangle(frame, (0, h - banner_h), (w, h), (15, 23, 42), -1)
        action_text = f"ACTION: {nav_decision['arrow']}  |  {nav_decision['instruction']}"
        cv2.putText(
            frame,
            action_text,
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            nav_decision["color"],
            2,
            cv2.LINE_AA,
        )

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
            "arrow": nav_decision["arrow"],
        }

        return frame, detections, summary
