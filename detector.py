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
# Active obstacle detection & avoidance range in meters
MAX_DETECTION_DISTANCE_M = 2.0


class VisionDetector:
    """Runs offline YOLOv8n obstacle detection, estimates distance within 2m, and suggests safe steering."""
    def __init__(self, model_name: str = "yolov8n.onnx"):
        """Initializes the detector and loads the ONNX/PyTorch YOLO model."""
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """Loads the local ONNX CPU model first (or falls back to PyTorch weights)."""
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
        """Estimates distance in meters using the object's real height and pixel height."""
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

    def get_safe_area_rect(self, frame_width: int, frame_height: int) -> Tuple[int, int, int, int]:
        """Returns [x1, y1, x2, y2] for the central driving Safe Area Bounding Box."""
        sx1 = int(frame_width * 0.25)
        sy1 = int(frame_height * 0.22)
        sx2 = int(frame_width * 0.75)
        sy2 = int(frame_height * 0.90)
        return sx1, sy1, sx2, sy2

    def check_in_safe_area(
        self, bbox: List[int], safe_rect: Tuple[int, int, int, int]
    ) -> bool:
        """True if an obstacle bounding box intrudes into the Safe Area Bounding Box."""
        x1, y1, x2, y2 = bbox
        sx1, sy1, sx2, sy2 = safe_rect
        ix1 = max(x1, sx1)
        iy1 = max(y1, sy1)
        ix2 = min(x2, sx2)
        iy2 = min(y2, sy2)
        if ix2 <= ix1 or iy2 <= iy1:
            return False

        inter_area = (ix2 - ix1) * (iy2 - iy1)
        obj_area = max(1, (x2 - x1) * (y2 - y1))
        safe_area = max(1, (sx2 - sx1) * (sy2 - sy1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        center_inside = (sx1 <= cx <= sx2) and (sy1 <= cy <= sy2)
        return center_inside or (inter_area / obj_area) >= 0.12 or (inter_area / safe_area) >= 0.03

    def _lane_overlap_ratio(
        self, bbox: List[int], lane_x1: float, lane_x2: float, safe_y1: int, safe_y2: int
    ) -> float:
        """Fraction of a horizontal escape lane blocked by bbox within the Safe Area vertical band."""
        x1, y1, x2, y2 = bbox
        if y2 < safe_y1 or y1 > safe_y2:
            return 0.0
        ox1 = max(float(x1), lane_x1)
        ox2 = min(float(x2), lane_x2)
        if ox2 <= ox1:
            return 0.0
        lane_w = max(1.0, lane_x2 - lane_x1)
        return (ox2 - ox1) / lane_w

    def analyze_navigation(
        self,
        detections: List[Dict[str, Any]],
        primary: Dict[str, Any] | None,
        frame_width: int = 640,
        frame_height: int = 480,
    ) -> Dict[str, Any]:
        """
        Evaluates objects inside the visible Safe Area Bounding Box [25%-75% W, 22%-90% H]
        plus left/center/right corridor clearance and suggests:
        - MOVE FORWARD: Safe Area Bounding Box is clear.
        - MOVE RIGHT: Object inside Safe Area blocks center/left; right side is open.
        - MOVE LEFT: Object inside Safe Area blocks center/right; left side is open.
        - STOP: Path is completely blocked (left, center & right blocked or imminent collision).
        """
        sx1, sy1, sx2, sy2 = self.get_safe_area_rect(frame_width, frame_height)
        safe_objs = [
            d for d in detections
            if d.get("in_safe_area") and d["distance_m"] <= MAX_DETECTION_DISTANCE_M
        ]

        if not detections or primary is None or not safe_objs:
            note = "Path clear. Move forward."
            if primary is not None and primary["distance_m"] <= MAX_DETECTION_DISTANCE_M:
                note = f"Safe zone clear ({primary['class'].capitalize()} at {primary['distance_m']}m). Move forward."
            return {
                "action": "MOVE FORWARD",
                "instruction": note,
                "arrow": "^ MOVE FORWARD ^",
                "color": (34, 197, 94),  # Green
                "safe_violated": False,
                "left_blocked": False,
                "center_blocked": False,
                "right_blocked": False,
            }

        # Analyze blockage across Left, Center, Right escape lanes (within 2.0m detection range)
        left_lane = (0.05 * frame_width, 0.36 * frame_width)
        center_lane = (0.34 * frame_width, 0.66 * frame_width)
        right_lane = (0.64 * frame_width, 0.95 * frame_width)

        left_blocked = False
        center_blocked = False
        right_blocked = False

        for d in detections:
            if d["distance_m"] > MAX_DETECTION_DISTANCE_M:
                continue
            bbox = d["bbox"]
            if self._lane_overlap_ratio(bbox, left_lane[0], left_lane[1], sy1, sy2) >= 0.35 or (
                d["zone"] == "LEFT" and d["distance_m"] <= MAX_DETECTION_DISTANCE_M
            ):
                left_blocked = True
            if self._lane_overlap_ratio(bbox, center_lane[0], center_lane[1], sy1, sy2) >= 0.25 or (
                d["zone"] == "CENTER" and d.get("in_safe_area")
            ):
                center_blocked = True
            if self._lane_overlap_ratio(bbox, right_lane[0], right_lane[1], sy1, sy2) >= 0.35 or (
                d["zone"] == "RIGHT" and d["distance_m"] <= MAX_DETECTION_DISTANCE_M
            ):
                right_blocked = True

        safe_primary = min(safe_objs, key=lambda d: d["distance_m"])
        obj_name = safe_primary["class"].capitalize()
        dist = safe_primary["distance_m"]
        cx_primary = safe_primary["center"][0]

        # 1. PATH COMPLETELY BLOCKED -> STOP
        if (left_blocked and center_blocked and right_blocked) or (
            dist < 0.75 and (sx2 - sx1) > 0 and (safe_primary["bbox"][2] - safe_primary["bbox"][0]) >= 0.65 * (sx2 - sx1)
        ):
            return {
                "action": "STOP",
                "instruction": f"Path blocked ({obj_name}, {dist}m). Stop.",
                "arrow": "[STOP] PATH BLOCKED",
                "color": (0, 0, 239),  # Red
                "safe_violated": True,
                "left_blocked": left_blocked,
                "center_blocked": center_blocked,
                "right_blocked": right_blocked,
            }

        # 2. OBJECT IN SAFE AREA -> STEER TOWARD CLEAR PATH (LEFT OR RIGHT)
        if not right_blocked and left_blocked:
            return {
                "action": "MOVE RIGHT",
                "instruction": f"{obj_name} in safe zone ({dist}m). Move right.",
                "arrow": ">>> MOVE RIGHT >>>",
                "color": (0, 165, 255),  # Orange
                "safe_violated": True,
                "left_blocked": left_blocked,
                "center_blocked": center_blocked,
                "right_blocked": right_blocked,
            }

        if not left_blocked and right_blocked:
            return {
                "action": "MOVE LEFT",
                "instruction": f"{obj_name} in safe zone ({dist}m). Move left.",
                "arrow": "<<< MOVE LEFT <<<",
                "color": (0, 165, 255),  # Orange
                "safe_violated": True,
                "left_blocked": left_blocked,
                "center_blocked": center_blocked,
                "right_blocked": right_blocked,
            }

        # Both sides appear free (obstacle mainly in center) or edge-only intrusion:
        # choose side with greater clearance relative to frame center
        if not right_blocked and not left_blocked:
            if cx_primary <= frame_width * 0.50:
                return {
                    "action": "MOVE RIGHT",
                    "instruction": f"{obj_name} in safe zone ({dist}m). Move right.",
                    "arrow": ">>> MOVE RIGHT >>>",
                    "color": (0, 165, 255),
                    "safe_violated": True,
                    "left_blocked": left_blocked,
                    "center_blocked": center_blocked,
                    "right_blocked": right_blocked,
                }
            else:
                return {
                    "action": "MOVE LEFT",
                    "instruction": f"{obj_name} in safe zone ({dist}m). Move left.",
                    "arrow": "<<< MOVE LEFT <<<",
                    "color": (0, 165, 255),
                    "safe_violated": True,
                    "left_blocked": left_blocked,
                    "center_blocked": center_blocked,
                    "right_blocked": right_blocked,
                }

        # Fallback if both sides are blocked while object is inside safe area -> STOP
        return {
            "action": "STOP",
            "instruction": f"Path blocked ({obj_name}, {dist}m). Stop.",
            "arrow": "[STOP] PATH BLOCKED",
            "color": (0, 0, 239),
            "safe_violated": True,
            "left_blocked": left_blocked,
            "center_blocked": center_blocked,
            "right_blocked": right_blocked,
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
        safe_rect = self.get_safe_area_rect(w, h)
        sx1, sy1, sx2, sy2 = safe_rect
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
                    # Only detect obstacles within 2.0 meters
                    if dist > MAX_DETECTION_DISTANCE_M:
                        continue

                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    zone = self.determine_zone(cx, w)
                    in_safe = self.check_in_safe_area([x1, y1, x2, y2], safe_rect)

                    det_info = {
                        "class": cls_name,
                        "confidence_pct": conf_pct,
                        "distance_m": dist,
                        "zone": zone,
                        "in_safe_area": in_safe,
                        "bbox": [x1, y1, x2, y2],
                        "center": [cx, cy],
                    }
                    detections.append(det_info)

                    if dist < closest_distance:
                        closest_distance = dist
                        primary_obstacle = det_info

                    color = (34, 197, 94)  # Green
                    if dist <= 1.2:
                        color = (0, 0, 239)  # Red for close danger
                    elif in_safe or dist <= MAX_DETECTION_DISTANCE_M:
                        color = (0, 165, 255)  # Orange within 2m safe/range

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cross_size = 10
                    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), color, 2)
                    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), color, 2)

                    safe_tag = " [SAFE BOX]" if in_safe else ""
                    label = f"{cls_name.capitalize()} {conf_pct}% | {dist}m [{zone}]{safe_tag}"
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

        nav_decision = self.analyze_navigation(detections, primary_obstacle, frame_width=w, frame_height=h)

        # Visible Safe Area Bounding Box (Green when clear, Orange when object intrudes, Red when blocked/STOP)
        safe_violated = bool(nav_decision.get("safe_violated", False))
        if nav_decision["action"] == "STOP":
            safe_color = (0, 0, 239)
            safe_label = "SAFE AREA · BLOCKED"
        elif safe_violated:
            safe_color = (0, 165, 255)
            safe_label = "SAFE AREA · OBSTACLE"
        else:
            safe_color = (34, 197, 94)
            safe_label = "SAFE AREA · CLEAR"

        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), safe_color, 2)
        cv2.putText(
            frame,
            safe_label,
            (sx1 + 8, max(20, sy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            safe_color,
            2,
            cv2.LINE_AA,
        )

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
        if nav_decision["action"] == "STOP":
            safety_status = "BLOCKED"
        elif safe_violated and primary_obstacle:
            safety_status = "DANGER" if primary_obstacle["distance_m"] <= 1.2 else f"CAUTION ({primary_obstacle['distance_m']} m)"
        elif primary_obstacle:
            if primary_obstacle["distance_m"] <= 1.2:
                safety_status = "DANGER"
            elif primary_obstacle["distance_m"] <= MAX_DETECTION_DISTANCE_M:
                safety_status = f"CAUTION ({primary_obstacle['distance_m']} m)"

        summary = {
            "total_obstacles": len(detections),
            "primary": primary_obstacle,
            "safety_status": safety_status,
            "closest_distance_m": closest_distance if primary_obstacle else None,
            "recommended_action": nav_decision["action"],
            "instruction": nav_decision["instruction"],
            "arrow": nav_decision["arrow"],
            "safe_area": {
                "bbox": [sx1, sy1, sx2, sy2],
                "norm_bbox": [0.25, 0.22, 0.75, 0.90],
                "violated": safe_violated,
                "left_blocked": bool(nav_decision.get("left_blocked", False)),
                "center_blocked": bool(nav_decision.get("center_blocked", False)),
                "right_blocked": bool(nav_decision.get("right_blocked", False)),
            },
        }

        return frame, detections, summary
