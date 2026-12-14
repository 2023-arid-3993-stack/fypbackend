import cv2
import time
import math
import json
import asyncio
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, Depends, HTTPException, Query, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
import numpy as np

from database import engine, get_db, Base, SessionLocal
from models import (
    Building, Floor, Location, LocationAdjacency,
    Robot, RobotSettings, Mission, MissionTrack,
    Detection, ControlSession
)
from detector import VisionDetector
from ocr_engine import LocationOCREngine
from navigation import CampusNavigator

# Initialize FastAPI app
app = FastAPI(
    title="Vision Tracking Robot Car (VTRC) Backend",
    description="REST & Streaming Backend for Autonomous Robot Car & Mobile Camera Obstacle Detection",
    version="2.0.0"
)

# Enable CORS for Flutter mobile app and web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Vision Detector (High-Speed CPU ONNX Runtime) & Offline OCR Engine
detector = VisionDetector(model_name="yolov8n.onnx")
ocr_engine = LocationOCREngine(min_interval_sec=0.7)

# Cached DB locations for fast real-time OCR matching
_locations_cache: Dict[str, Any] = {"items": [], "loaded_at": 0.0}


def get_cached_db_locations(db: Session, force_refresh: bool = False) -> List[Dict[str, Any]]:
    """Reads all saved locations from MySQL and caches them in memory for 5 seconds so OCR stays fast."""
    now = time.time()
    if force_refresh or not _locations_cache["items"] or (now - _locations_cache["loaded_at"]) >= 5.0:
        try:
            rows = db.query(Location).all()
            _locations_cache["items"] = [
                {
                    "location_id": loc.location_id,
                    "name": loc.name,
                    "location_type": loc.location_type,
                }
                for loc in rows
            ]
            _locations_cache["loaded_at"] = now
        except Exception as e:
            print(f"[LocationCache Warning] {e}")
    return _locations_cache["items"]


def is_door_ocr_enabled(robot_id: int, db: Session) -> bool:
    """Checks the robot_settings table to see if OCR door/sign reading is turned on."""
    try:
        s = db.query(RobotSettings).filter(RobotSettings.robot_id == robot_id).first()
        if s is not None:
            return bool(s.door_label_reading_enabled)
    except Exception:
        pass
    return True

# Global camera and video capture state
camera_source = 0  # Default webcam or phone IP Webcam URL: e.g. "http://192.168.1.50:8080/video"
cap = None
latest_frame = None
latest_detection_summary = {
    "total_obstacles": 0,
    "primary": None,
    "safety_status": "CLEAR",
    "closest_distance_m": None,
    "recommended_action": "MOVE FORWARD",
    "instruction": "Path is clear. Move Forward.",
    "arrow": "^ MOVE FORWARD ^"
}

# Real-time kinematics & indoor location tracker per robot_id
robot_live_state: Dict[int, Dict[str, Any]] = {}


def get_or_init_robot_state(robot_id: int, db: Session) -> Dict[str, Any]:
    """Gets the robot's live tracking state from memory, or loads its starting info from MySQL."""
    if robot_id not in robot_live_state:
        loc_id = None
        loc_name = "Unknown"
        try:
            robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
            if robot:
                loc_id = robot.current_location_id
                if robot.current_location:
                    loc_name = robot.current_location.name
        except Exception:
            pass
        robot_live_state[robot_id] = {
            "robot_id": robot_id,
            "x": 0.0,
            "y": 0.0,
            "heading_deg": 0,
            "distance_traveled_m": 0.0,
            "segment_distance_m": 0.0,
            "last_action": "MOVE FORWARD",
            "location_id": loc_id,
            "prev_location_id": None,
            "location_name": loc_name,
            "position_note": f"At {loc_name} · Ready",
            "ocr_matched": False,
            "ocr_detected_text": None,
            "last_ocr_match_ts": 0.0,
            "mission_id": None,
            "mission_pickup_id": None,
            "mission_drop_id": None,
            "mission_pickup_started": False,
            "mission_completed": False,
            "mission_status": None,
            "ocr_mission_event": None,
            "last_db_sync": 0.0,
            "last_det_log": 0.0,
            "last_ocr_log": 0.0,
        }
    return robot_live_state[robot_id]


def _latest_mission_track_id(mission_id: Optional[int], db: Session) -> Optional[int]:
    """Returns the latest mission_track ID for the active mission so detections link to it."""
    if mission_id is None:
        return None
    row = db.query(MissionTrack.track_id).filter(
        MissionTrack.mission_id == mission_id
    ).order_by(MissionTrack.track_id.desc()).first()
    return row[0] if row else None


def _close_mission_control_sessions(mission_id: Optional[int], db: Session, emergency_stop: bool = False):
    """Closes any open control_session row when a mission completes or is stopped."""
    if mission_id is None:
        return
    open_sessions = db.query(ControlSession).filter(
        ControlSession.mission_id == mission_id,
        ControlSession.ended_at.is_(None),
    ).all()
    for cs in open_sessions:
        cs.speed_mps = 0.0
        cs.emergency_stop = emergency_stop
        cs.ended_at = datetime.utcnow()


def apply_ocr_location_update(
    robot_id: int,
    ocr_match: Dict[str, Any],
    db: Session,
    mission_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Updates the robot's current location in live state & MySQL database
    when OCR detects a label matching a saved location in the `location` table.
    Also handles OCR-driven mission lifecycle:
    - Matching pickup_location_id -> verifies & starts mission tracking at start location
    - Matching drop_location_id -> stops robot & marks mission completed (SUCCESS)
    """
    state = get_or_init_robot_state(robot_id, db)
    matched_id = ocr_match["matched_location_id"]
    matched_name = ocr_match["matched_location_name"]
    conf_pct = ocr_match.get("confidence_pct", 90)
    raw_text = ocr_match.get("detected_text", matched_name)

    now = time.time()
    location_changed = state.get("location_id") != matched_id
    state["prev_location_id"] = state.get("location_id") if location_changed else state.get("prev_location_id")
    state["location_id"] = matched_id
    state["location_name"] = matched_name
    state["segment_distance_m"] = 0.0
    state["ocr_matched"] = True
    state["ocr_detected_text"] = raw_text
    state["last_ocr_match_ts"] = now
    state["position_note"] = f"OCR verified: {matched_name}"

    try:
        robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
        if robot and matched_id is not None:
            robot.current_location_id = matched_id
            robot.last_seen_at = datetime.utcnow()

        if mission_id is not None:
            mission = db.query(Mission).filter(Mission.mission_id == mission_id).first()
            if mission:
                state["mission_id"] = mission.mission_id
                state["mission_pickup_id"] = mission.pickup_location_id
                state["mission_drop_id"] = mission.drop_location_id

                if mission.status == "SUCCESS":
                    state["mission_completed"] = True
                    state["mission_status"] = "SUCCESS"
                    state["ocr_mission_event"] = "COMPLETED"
                    state["last_action"] = "STOP"
                    state["position_note"] = f"Mission Completed! Stopped at {matched_name}"
                elif mission.status == "IN_PROGRESS":
                    same_start_drop = (mission.pickup_location_id == mission.drop_location_id)
                    pickup_verified = bool(state.get("mission_pickup_started"))
                    can_complete_drop = (
                        matched_id == mission.drop_location_id
                        and pickup_verified
                        and (not same_start_drop or (now - state.get("pickup_started_ts", 0.0)) >= 2.0)
                    )

                    # 1. Drop OCR ONLY completes mission AFTER Pickup OCR has matched
                    if can_complete_drop:
                        mission.status = "SUCCESS"
                        mission.completed_at = datetime.utcnow()
                        if mission.started_at:
                            mission.duration_s = int((mission.completed_at - mission.started_at).total_seconds())
                        if robot:
                            robot.status = "AVAILABLE"
                            robot.current_location_id = matched_id

                        total_m = max(1, mission.distance_m or 50)
                        note = f"Arrived at {matched_name} · Mission completed"
                        state["mission_completed"] = True
                        state["mission_status"] = "SUCCESS"
                        state["ocr_mission_event"] = "COMPLETED"
                        state["last_action"] = "STOP"
                        state["position_note"] = note

                        drop_track = MissionTrack(
                            mission_id=mission_id,
                            location_id=matched_id,
                            position_note=note[:200],
                            distance_so_far_m=int(total_m),
                            speed_mps=0.0,
                            eta_seconds=0,
                        )
                        db.add(drop_track)
                        db.flush()
                        db.add(Detection(
                            robot_id=robot_id,
                            track_id=drop_track.track_id,
                            object_class="ocr_location",
                            label_text=f"OCR DROP '{raw_text}' -> {matched_name}"[:100],
                            confidence_pct=max(0, min(100, int(conf_pct))),
                            distance_m=None,
                            guidance_cmd="STOP",
                            detected_at=datetime.utcnow(),
                        ))
                        _close_mission_control_sessions(mission_id, db, emergency_stop=False)
                        db.commit()
                        return {
                            "robot_id": robot_id,
                            "location_id": state["location_id"],
                            "location_name": state["location_name"],
                            "x": state["x"],
                            "y": state["y"],
                            "heading_deg": state["heading_deg"],
                            "distance_traveled_m": state["distance_traveled_m"],
                            "last_action": "STOP",
                            "position_note": state["position_note"],
                            "ocr_matched": True,
                            "ocr_detected_text": raw_text,
                            "mission_status": "SUCCESS",
                            "mission_pickup_started": True,
                            "mission_completed": True,
                            "ocr_mission_event": "COMPLETED",
                        }

                    # 2. Check Start (Pickup) Location Match -> UPDATE LOCATION & START MISSION
                    elif matched_id == mission.pickup_location_id and not pickup_verified:
                        if robot:
                            robot.current_location_id = matched_id
                            robot.last_seen_at = datetime.utcnow()
                        state["location_id"] = matched_id
                        state["location_name"] = matched_name
                        state["mission_pickup_started"] = True
                        state["pickup_started_ts"] = now
                        state["mission_completed"] = False
                        state["mission_status"] = "IN_PROGRESS"
                        state["ocr_mission_event"] = "STARTED"
                        state["last_action"] = "MOVE FORWARD"
                        drop_name = mission.drop_location.name if mission.drop_location else f"Location {mission.drop_location_id}"
                        note = f"Start verified: {matched_name} · En route to {drop_name}"
                        state["position_note"] = note
                        state["last_ocr_log"] = now
                        start_track = MissionTrack(
                            mission_id=mission_id,
                            location_id=matched_id,
                            position_note=note[:200],
                            distance_so_far_m=0,
                            speed_mps=0.60,
                            eta_seconds=mission.duration_s or 60,
                        )
                        db.add(start_track)
                        db.flush()
                        db.add(Detection(
                            robot_id=robot_id,
                            track_id=start_track.track_id,
                            object_class="ocr_location",
                            label_text=f"OCR START '{raw_text}' -> {matched_name}"[:100],
                            confidence_pct=max(0, min(100, int(conf_pct))),
                            distance_m=None,
                            guidance_cmd="MOVE FORWARD",
                            detected_at=datetime.utcnow(),
                        ))
                        db.commit()
                        return {
                            "robot_id": robot_id,
                            "location_id": state["location_id"],
                            "location_name": state["location_name"],
                            "x": state["x"],
                            "y": state["y"],
                            "heading_deg": state["heading_deg"],
                            "distance_traveled_m": state["distance_traveled_m"],
                            "last_action": state["last_action"],
                            "position_note": state["position_note"],
                            "ocr_matched": True,
                            "ocr_detected_text": raw_text,
                            "mission_status": "IN_PROGRESS",
                            "mission_pickup_started": True,
                            "mission_completed": False,
                            "ocr_mission_event": "STARTED",
                        }

        # Log general / waypoint OCR detection & MissionTrack throttled (~1.5s) or immediately on location change
        if location_changed or (now - state.get("last_ocr_log", 0.0) >= 1.5):
            state["last_ocr_log"] = now
            track_id_for_det = _latest_mission_track_id(mission_id, db)

            if mission_id is not None:
                mission = db.query(Mission).filter(
                    Mission.mission_id == mission_id,
                    Mission.status == "IN_PROGRESS",
                ).first()
                if mission:
                    nav = CampusNavigator(db)
                    route = nav.get_route_details(mission.pickup_location_id, mission.drop_location_id)
                    path_ids = route.get("path_ids", [])
                    total_m = max(1, mission.distance_m or route.get("total_distance_m", 50))
                    if not state.get("mission_pickup_started"):
                        pickup_name = mission.pickup_location.name if mission.pickup_location else f"Location {mission.pickup_location_id}"
                        new_dist = 0
                        eta_s = int(total_m / 0.6)
                        note = f"At {matched_name} · Awaiting start ({pickup_name})"
                        speed_log = 0.0
                    else:
                        if matched_id in path_ids and len(path_ids) > 1:
                            idx = path_ids.index(matched_id)
                            new_dist = int(round((idx / (len(path_ids) - 1)) * total_m))
                        else:
                            last_track = db.query(MissionTrack).filter(
                                MissionTrack.mission_id == mission_id
                            ).order_by(MissionTrack.recorded_at.desc()).first()
                            new_dist = last_track.distance_so_far_m if last_track else 0
                        eta_s = int(max(0, total_m - new_dist) / 0.6)
                        note = f"Location: {matched_name}"
                        speed_log = 0.60
                    state["position_note"] = note
                    wp_track = MissionTrack(
                        mission_id=mission_id,
                        location_id=matched_id,
                        position_note=note[:200],
                        distance_so_far_m=new_dist,
                        speed_mps=speed_log,
                        eta_seconds=eta_s,
                    )
                    db.add(wp_track)
                    db.flush()
                    track_id_for_det = wp_track.track_id

            db.add(Detection(
                robot_id=robot_id,
                track_id=track_id_for_det,
                object_class="ocr_location",
                label_text=f"OCR '{raw_text}' -> {matched_name}"[:100],
                confidence_pct=max(0, min(100, int(conf_pct))),
                distance_m=None,
                guidance_cmd=str(state.get("last_action", "MOVE FORWARD"))[:100],
                detected_at=datetime.utcnow(),
            ))

        db.commit()
    except Exception as e:
        print(f"[OCR DB Update Warning] {e}")
        db.rollback()

    return {
        "robot_id": robot_id,
        "location_id": state["location_id"],
        "location_name": state["location_name"],
        "x": state["x"],
        "y": state["y"],
        "heading_deg": state["heading_deg"],
        "distance_traveled_m": state["distance_traveled_m"],
        "last_action": state["last_action"],
        "position_note": state["position_note"],
        "ocr_matched": True,
        "ocr_detected_text": raw_text,
        "mission_status": state.get("mission_status"),
        "mission_pickup_started": state.get("mission_pickup_started", False),
        "mission_completed": state.get("mission_completed", False),
        "ocr_mission_event": state.get("ocr_mission_event"),
    }


def update_robot_location_from_action(
    robot_id: int,
    action: str,
    speed_mps: float,
    db: Session,
    mission_id: Optional[int] = None,
    step_dt: float = 0.45,
    instruction_note: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Updates the robot's coordinates, heading, indoor location node, and mission telemetry
    based on either a manual D-pad command or an autonomous obstacle-avoidance decision.
    """
    state = get_or_init_robot_state(robot_id, db)
    act = (action or "MOVE FORWARD").upper().strip()

    now = time.time()
    ocr_recently_locked = (now - state.get("last_ocr_match_ts", 0.0)) <= 5.0
    mission_progress = None
    mission = None

    if mission_id is not None:
        try:
            db.commit()  # Close open InnoDB REPEATABLE READ snapshot so bg OCR commits are visible
        except Exception:
            db.rollback()
        db.expire_all()
        mission = db.query(Mission).filter(Mission.mission_id == mission_id).first()

    # If mission has already completed (e.g. via Drop OCR), force robot halted
    if (state.get("mission_completed") and state.get("mission_id") == mission_id) or (
        mission and mission.status == "SUCCESS"
    ):
        act = "STOP"
        state["last_action"] = "STOP"
        state["mission_completed"] = True
        state["mission_status"] = "SUCCESS"
        state["ocr_mission_event"] = "COMPLETED"
        total_m = max(1, (mission.distance_m if mission else 50) or 50)
        drop_id = mission.drop_location_id if mission else state.get("mission_drop_id") or state["location_id"]
        drop_name = (
            mission.drop_location.name
            if (mission and mission.drop_location)
            else state["location_name"]
        )
        return {
            "robot_id": robot_id,
            "location_id": drop_id,
            "location_name": drop_name,
            "x": state["x"],
            "y": state["y"],
            "heading_deg": state["heading_deg"],
            "distance_traveled_m": state["distance_traveled_m"],
            "last_action": "STOP",
            "position_note": state["position_note"],
            "ocr_matched": state.get("ocr_matched", False),
            "ocr_detected_text": state.get("ocr_detected_text"),
            "mission_status": "SUCCESS",
            "mission_pickup_started": state.get("mission_pickup_started", False),
            "mission_completed": True,
            "ocr_mission_event": "COMPLETED",
            "mission_progress": {
                "mission_id": mission_id,
                "distance_so_far_m": int(total_m),
                "total_distance_m": int(total_m),
                "eta_seconds": 0,
                "speed_mps": 0.0,
            },
        }

    # If mission is in progress but awaiting Start OCR, do not advance coordinates/distance yet
    waiting_start_ocr = bool(
        mission and mission.status == "IN_PROGRESS" and not state.get("mission_pickup_started")
    )

    state["last_action"] = act

    # Normalize direction
    step_m = 0.0
    if not waiting_start_ocr:
        if "LEFT" in act:
            state["heading_deg"] = (state["heading_deg"] - 15) % 360
            step_m = max(0.15, speed_mps * step_dt * 0.7)
        elif "RIGHT" in act:
            state["heading_deg"] = (state["heading_deg"] + 15) % 360
            step_m = max(0.15, speed_mps * step_dt * 0.7)
        elif "BACKWARD" in act:
            step_m = -max(0.15, speed_mps * step_dt * 0.6)
        elif "FORWARD" in act:
            step_m = max(0.20, speed_mps * step_dt)
        elif "STOP" in act:
            step_m = 0.0

    rad = math.radians(state["heading_deg"])
    state["x"] = round(state["x"] + step_m * math.sin(rad), 2)
    state["y"] = round(state["y"] + step_m * math.cos(rad), 2)
    abs_step = abs(step_m)
    state["distance_traveled_m"] = round(state["distance_traveled_m"] + abs_step, 1)
    state["segment_distance_m"] += abs_step

    try:
        # 1. Active Mission Progress & Location Transition
        if mission and mission.status == "IN_PROGRESS":
            state["mission_id"] = mission.mission_id
            state["mission_pickup_id"] = mission.pickup_location_id
            state["mission_drop_id"] = mission.drop_location_id
            state["mission_status"] = "IN_PROGRESS"

            nav = CampusNavigator(db)
            route = nav.get_route_details(mission.pickup_location_id, mission.drop_location_id)
            steps = route.get("steps", [])
            total_m = max(1, mission.distance_m or route.get("total_distance_m", 50))

            if waiting_start_ocr:
                pickup_name = mission.pickup_location.name if mission.pickup_location else f"Location {mission.pickup_location_id}"
                if not ocr_recently_locked:
                    state["ocr_matched"] = False
                    state["position_note"] = f"At {state['location_name']} · Scan Start OCR ({pickup_name})"
                mission_progress = {
                    "mission_id": mission_id,
                    "distance_so_far_m": 0,
                    "total_distance_m": int(total_m),
                    "eta_seconds": int(total_m / max(0.3, speed_mps)),
                    "speed_mps": 0.0,
                }
            else:
                last_track = db.query(MissionTrack).filter(
                    MissionTrack.mission_id == mission_id
                ).order_by(MissionTrack.recorded_at.desc()).first()

                prev_dist = float(last_track.distance_so_far_m) if last_track else 0.0
                new_dist = min(float(total_m), prev_dist + max(0.0, step_m))
                ratio = new_dist / total_m

                if steps and not ocr_recently_locked:
                    step_idx = min(len(steps) - 1, int(ratio * len(steps)))
                    cur_step = steps[step_idx]
                    state["location_id"] = cur_step["location_id"]
                    state["location_name"] = cur_step["name"]

                remaining_m = max(0.0, total_m - new_dist)
                eff_speed = 0.0 if "STOP" in act else round(speed_mps, 2)
                eta_s = int(remaining_m / max(0.3, speed_mps))
                if not ocr_recently_locked:
                    state["ocr_matched"] = False
                    note = f"{act}: {state['location_name']} ({int(new_dist)}/{total_m}m)"
                    state["position_note"] = note
                else:
                    note = state["position_note"]

                if now - state["last_db_sync"] >= 2.0:
                    state["last_db_sync"] = now
                    db.add(MissionTrack(
                        mission_id=mission_id,
                        location_id=state["location_id"],
                        position_note=note[:200],
                        distance_so_far_m=int(round(new_dist)),
                        speed_mps=eff_speed,
                        eta_seconds=eta_s,
                    ))
                    robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
                    if robot and state["location_id"]:
                        robot.current_location_id = state["location_id"]
                        robot.last_seen_at = datetime.utcnow()
                    db.commit()

                mission_progress = {
                    "mission_id": mission_id,
                    "distance_so_far_m": int(round(new_dist)),
                    "total_distance_m": int(total_m),
                    "eta_seconds": eta_s,
                    "speed_mps": eff_speed,
                }
        else:
            # 2. Free-roam / Live Test Mode: advance along adjacent graph locations every 4.0m
            if state["segment_distance_m"] >= 4.0 and state["location_id"] is not None:
                state["segment_distance_m"] = 0.0
                adj_rows = db.query(LocationAdjacency).filter(
                    LocationAdjacency.location_id == state["location_id"]
                ).all()
                if adj_rows:
                    candidates = [a.adjacent_location_id for a in adj_rows]
                    non_back = [c for c in candidates if c != state["prev_location_id"]]
                    chosen_id = non_back[0] if non_back else candidates[0]
                    next_loc = db.query(Location).filter(Location.location_id == chosen_id).first()
                    if next_loc:
                        state["prev_location_id"] = state["location_id"]
                        state["location_id"] = next_loc.location_id
                        state["location_name"] = next_loc.name
                        robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
                        if robot:
                            robot.current_location_id = next_loc.location_id
                            robot.last_seen_at = datetime.utcnow()
                        db.commit()

            summary_note = instruction_note or act.title()
            if not ocr_recently_locked:
                state["ocr_matched"] = False
                state["position_note"] = f"{summary_note} · {state['location_name']}"
    except Exception as e:
        print(f"[LocationTracker Warning] {e}")
        db.rollback()

    return {
        "robot_id": robot_id,
        "location_id": state["location_id"],
        "location_name": state["location_name"],
        "x": state["x"],
        "y": state["y"],
        "heading_deg": state["heading_deg"],
        "distance_traveled_m": state["distance_traveled_m"],
        "last_action": state["last_action"],
        "position_note": state["position_note"],
        "ocr_matched": state.get("ocr_matched", False),
        "ocr_detected_text": state.get("ocr_detected_text"),
        "mission_status": state.get("mission_status"),
        "mission_pickup_started": state.get("mission_pickup_started", False),
        "mission_completed": state.get("mission_completed", False),
        "ocr_mission_event": state.get("ocr_mission_event"),
        "mission_progress": mission_progress,
    }

# --- Pydantic Request/Response Schemas ---
class AdjacencyItemInput(BaseModel):
    adjacent_location_id: int
    adjacency_type: str = "ROOM"  # 'LT' or 'ROOM'
    side: str = "RIGHT"           # 'LEFT' or 'RIGHT'

class LocationCreate(BaseModel):
    name: str
    floor_id: int
    location_type: str  # LAB, OFFICE, ROOM, STAIRS, GATE
    adjacencies: List[AdjacencyItemInput] = []
    adjacent_rooms: List[int] = []
    adjacent_landmarks: List[int] = []

class MissionStartRequest(BaseModel):
    robot_id: int
    pickup_location_id: int
    drop_location_id: int
    mode: str = "AUTO"

class MissionCompleteRequest(BaseModel):
    status: str = "SUCCESS"  # SUCCESS or STOPPED
    abort_reason: Optional[str] = None

class SettingsUpdateRequest(BaseModel):
    max_speed_mps: Optional[float] = None
    object_detection_enabled: Optional[bool] = None
    detection_model: Optional[str] = None
    obstacle_avoidance_enabled: Optional[bool] = None
    door_label_reading_enabled: Optional[bool] = None

class CameraSourceConfig(BaseModel):
    source: str  # "0", "1", or "http://<ip>:8080/video"

# --- Database Seeder Utility ---
@app.on_event("startup")
def startup_db_check():
    """Creates database tables if missing and inserts default campus data on first run."""
    # Ensure tables exist
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        print(f"[Startup] DB Warning: {e}")

    # Seed initial test data if empty
    from database import SessionLocal
    db = SessionLocal()
    try:
        if db.query(Building).count() == 0:
            print("[Startup] Seeding initial Academic Complex data...")
            bldg = Building(name="Academic Complex")
            db.add(bldg)
            db.commit()

            flr = Floor(building_id=bldg.building_id, floor_number=0, name="Ground Floor")
            db.add(flr)
            db.commit()

            # Locations
            loc_data = [
                ("Lab 7 (Docking Bay)", "LAB"),
                ("Lab 6", "LAB"),
                ("Lab 5", "LAB"),
                ("Lab 4", "LAB"),
                ("Lab 3", "LAB"),
                ("Lab 1", "LAB"),
                ("Lab 2", "LAB"),
                ("Admin", "OFFICE"),
                ("Reception", "OFFICE"),
                ("Server's Office", "OFFICE"),
                ("Mosque", "ROOM"),
                ("Main Corridor", "PATH")
            ]
            loc_map = {}
            for name, ltype in loc_data:
                l = Location(floor_id=flr.floor_id, name=name, location_type=ltype)
                db.add(l)
                db.commit()
                loc_map[name] = l.location_id

            # Adjacencies (Corridor Graph)
            adjacencies = [
                (loc_map["Lab 7 (Docking Bay)"], loc_map["Lab 6"], "ROOM", "RIGHT"),
                (loc_map["Lab 6"], loc_map["Lab 5"], "ROOM", "RIGHT"),
                (loc_map["Lab 5"], loc_map["Lab 4"], "ROOM", "RIGHT"),
                (loc_map["Lab 4"], loc_map["Lab 3"], "ROOM", "RIGHT"),
                (loc_map["Lab 3"], loc_map["Admin"], "ROOM", "RIGHT"),
                (loc_map["Admin"], loc_map["Reception"], "ROOM", "RIGHT"),
                (loc_map["Lab 1"], loc_map["Lab 2"], "ROOM", "RIGHT"),
                (loc_map["Lab 1"], loc_map["Server's Office"], "ROOM", "RIGHT"),
                (loc_map["Lab 6"], loc_map["Main Corridor"], "LT", "RIGHT"),
                (loc_map["Lab 5"], loc_map["Main Corridor"], "LT", "RIGHT"),
                (loc_map["Lab 3"], loc_map["Main Corridor"], "LT", "RIGHT"),
            ]
            for a, b, atype, side in adjacencies:
                opp_side = "LEFT" if side == "RIGHT" else "RIGHT"
                db.add(LocationAdjacency(location_id=a, adjacent_location_id=b, adjacency_type=atype, side=side))
                db.add(LocationAdjacency(location_id=b, adjacent_location_id=a, adjacency_type=atype, side=opp_side))
            db.commit()

            # Robots
            r1 = Robot(name="VisionBot Alpha", device_address="192.168.1.101", hardware="ESP32-CAM", firmware_version="2.4.1", status="AVAILABLE", battery_pct=82, current_location_id=loc_map["Lab 7 (Docking Bay)"])
            r2 = Robot(name="VisionBot Beta", device_address="192.168.1.102", hardware="ESP32-CAM", firmware_version="2.4.1", status="AVAILABLE", battery_pct=67, current_location_id=loc_map["Lab 1"])
            r3 = Robot(name="VisionBot Gamma", device_address="192.168.1.103", hardware="ESP32-CAM", firmware_version="2.4.1", status="BUSY", battery_pct=54)
            r4 = Robot(name="VisionBot Delta", device_address="192.168.1.104", hardware="ESP32-CAM", firmware_version="2.4.1", status="OFFLINE", battery_pct=15)
            db.add_all([r1, r2, r3, r4])
            db.commit()

            # Settings
            for r in [r1, r2, r3, r4]:
                s = RobotSettings(
                    robot_id=r.robot_id,
                    max_speed_mps=1.20,
                    object_detection_enabled=True,
                    detection_model="YOLOv8",
                    obstacle_avoidance_enabled=True,
                    door_label_reading_enabled=True
                )
                db.add(s)
            db.commit()
            print("[Startup] Seeding completed.")
    except Exception as err:
        print(f"[Startup] Seeding bypassed: {err}")
    finally:
        db.close()

# --- Screen 01 & 02: Fleet Selection ---
@app.get("/api/robots")
def get_robots(db: Session = Depends(get_db)):
    """Returns all robots with live status and current location for the fleet screen."""
    # Auto-reconcile: If a robot is marked BUSY but has no active mission, return it to AVAILABLE
    try:
        active_robot_ids = [m.robot_id for m in db.query(Mission).filter(Mission.status == "IN_MISSION").all()]
        for r in db.query(Robot).filter(Robot.status == "BUSY").all():
            if r.robot_id not in active_robot_ids:
                r.status = "AVAILABLE"
        db.commit()
    except Exception:
        db.rollback()

    robots = db.query(Robot).all()
    result = []
    for r in robots:
        loc_name = r.current_location.name if r.current_location else "In Transit"
        floor_name = (
            r.current_location.floor.name
            if (r.current_location and r.current_location.floor)
            else "Unknown"
        )
        result.append({
            "robot_id": r.robot_id,
            "name": r.name,
            "device_address": r.device_address,
            "hardware": r.hardware,
            "firmware_version": r.firmware_version,
            "status": r.status,
            "battery_pct": r.battery_pct,
            "current_location_id": r.current_location_id,
            "current_location_name": loc_name,
            "current_floor_name": floor_name,
        })
    return result

@app.post("/api/robots/{robot_id}/connect")
def connect_robot(robot_id: int, db: Session = Depends(get_db)):
    """Connects the mobile app to an available robot and initializes its live state."""
    robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
    if not robot:
        raise HTTPException(status_code=404, detail="Robot not found")
    if robot.status != "AVAILABLE":
        raise HTTPException(status_code=409, detail=f"Robot {robot.name} is currently {robot.status}")

    robot.last_seen_at = datetime.utcnow()
    db.commit()
    get_or_init_robot_state(robot_id, db)

    loc_name = robot.current_location.name if robot.current_location else "In Transit"
    floor_name = (
        robot.current_location.floor.name
        if (robot.current_location and robot.current_location.floor)
        else "Unknown"
    )
    return {
        "status": "CONNECTED",
        "robot": {
            "robot_id": robot.robot_id,
            "name": robot.name,
            "device_address": robot.device_address,
            "hardware": robot.hardware,
            "firmware_version": robot.firmware_version,
            "status": robot.status,
            "battery_pct": robot.battery_pct,
            "current_location_id": robot.current_location_id,
            "current_location_name": loc_name,
            "current_floor_name": floor_name,
        },
    }

@app.post("/api/robots/{robot_id}/release")
def release_robot(robot_id: int, db: Session = Depends(get_db)):
    """Frees a busy robot back to AVAILABLE and cancels any unfinished mission."""
    robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
    if not robot:
        raise HTTPException(status_code=404, detail="Robot not found")
    robot.status = "AVAILABLE"
    # Complete/cancel any hanging active missions for this robot
    hanging = db.query(Mission).filter(Mission.robot_id == robot_id, Mission.status == "IN_MISSION").all()
    for hm in hanging:
        hm.status = "CANCELLED"
        hm.completed_at = datetime.utcnow()
    db.commit()
    return {"status": "RELEASED", "robot_id": robot_id}

@app.get("/api/robots/{robot_id}")
def get_robot_details(robot_id: int, db: Session = Depends(get_db)):
    """Returns a robot's current location, battery, status, and saved settings."""
    robot = db.query(Robot).filter(Robot.robot_id == robot_id).first()
    if not robot:
        raise HTTPException(status_code=404, detail="Robot not found")
    settings = db.query(RobotSettings).filter(RobotSettings.robot_id == robot_id).first()
    floor_name = (
        robot.current_location.floor.name
        if (robot.current_location and robot.current_location.floor)
        else "Unknown"
    )
    return {
        "robot_id": robot.robot_id,
        "name": robot.name,
        "status": robot.status,
        "battery_pct": robot.battery_pct,
        "hardware": robot.hardware,
        "firmware_version": robot.firmware_version,
        "location": robot.current_location.name if robot.current_location else "Unknown",
        "floor_name": floor_name,
        "settings": {
            "max_speed_mps": float(settings.max_speed_mps) if settings else 1.20,
            "object_detection_enabled": settings.object_detection_enabled if settings else True,
            "detection_model": settings.detection_model if settings else "YOLOv8",
            "obstacle_avoidance_enabled": settings.obstacle_avoidance_enabled if settings else True,
            "door_label_reading_enabled": settings.door_label_reading_enabled if settings else True
        } if settings else None
    }

# --- Screen 03 & 04 & 10 & 11: Locations & Directory ---
def _serialize_location_adjacencies(loc_id: int, db: Session) -> Dict[str, Any]:
    """Formats connected ROOM and LT neighbors (with LEFT/RIGHT side) for one location."""
    adj_records = db.query(LocationAdjacency).filter(LocationAdjacency.location_id == loc_id).all()
    adj_ids = [a.adjacent_location_id for a in adj_records]
    adj_map = {
        al.location_id: al
        for al in (db.query(Location).filter(Location.location_id.in_(adj_ids)).all() if adj_ids else [])
    }
    rooms = []
    lts = []
    items = []
    for rec in adj_records:
        al = adj_map.get(rec.adjacent_location_id)
        if not al:
            continue
        label = f"{al.name} ({rec.side})"
        if rec.adjacency_type == "LT":
            lts.append(label)
        else:
            rooms.append(label)
        items.append({
            "adjacent_location_id": rec.adjacent_location_id,
            "name": al.name,
            "location_type": al.location_type,
            "adjacency_type": rec.adjacency_type,
            "side": rec.side,
        })
    return {
        "rooms_text": ", ".join(rooms) if rooms else "None",
        "lt_text": ", ".join(lts) if lts else "None",
        "adjacencies": items,
    }


@app.get("/api/floors")
def get_floors(db: Session = Depends(get_db)):
    """Returns all floors from the database ordered by floor number."""
    floors = db.query(Floor).order_by(Floor.floor_number.asc(), Floor.floor_id.asc()).all()
    return [
        {
            "floor_id": f.floor_id,
            "building_id": f.building_id,
            "building_name": f.building.name if f.building else None,
            "floor_number": f.floor_number,
            "name": f.name,
        }
        for f in floors
    ]


@app.get("/api/locations/types")
def get_location_types(db: Session = Depends(get_db)):
    """Returns supported indoor location types combining database types and campus categories."""
    db_types = {
        str(row[0]).strip().upper()
        for row in db.query(Location.location_type).distinct().all()
        if row[0]
    }
    base_types = {"LAB", "OFFICE", "ROOM", "LT", "STAIRS", "GATE"}
    ordered = sorted(db_types | base_types)
    return {"types": ordered}


@app.get("/api/locations")
def get_locations(floor_id: Optional[int] = None, db: Session = Depends(get_db)):
    """Lists all saved indoor locations along with their connected rooms and LT landmarks."""
    query = db.query(Location)
    if floor_id:
        query = query.filter(Location.floor_id == floor_id)
    locations = query.all()
    result = []
    for loc in locations:
        adj_info = _serialize_location_adjacencies(loc.location_id, db)
        result.append({
            "location_id": loc.location_id,
            "floor_id": loc.floor_id,
            "floor_name": loc.floor.name if loc.floor else "Unknown",
            "name": loc.name,
            "location_type": loc.location_type,
            "adjacent_rooms": adj_info["rooms_text"],
            "adjacent_paths": adj_info["lt_text"],
            "adjacencies": adj_info["adjacencies"],
        })
    return result

@app.get("/api/locations/{location_id}")
def get_location_detail(location_id: int, db: Session = Depends(get_db)):
    """Returns full details and side-aware connections for a single location."""
    loc = db.query(Location).filter(Location.location_id == location_id).first()
    if not loc:
        raise HTTPException(status_code=404, detail="Location not found")

    adj_info = _serialize_location_adjacencies(loc.location_id, db)
    return {
        "location_id": loc.location_id,
        "name": loc.name,
        "floor": loc.floor.name if loc.floor else "Unknown",
        "type": loc.location_type,
        "adjacent_rooms": adj_info["rooms_text"],
        "adjacent_paths": adj_info["lt_text"],
        "adjacencies": adj_info["adjacencies"],
    }

# --- Screen 12: Add Location ---
@app.post("/api/locations/add")
@app.put("/api/locations/add")
def add_location(payload: LocationCreate, db: Session = Depends(get_db)):
    """Saves a new indoor location and creates two-way LEFT/RIGHT links in location_adjacency."""
    floor = db.query(Floor).filter(Floor.floor_id == payload.floor_id).first()
    if not floor:
        raise HTTPException(status_code=404, detail=f"Floor {payload.floor_id} not found")

    new_loc = Location(
        name=payload.name.strip(),
        floor_id=payload.floor_id,
        location_type=payload.location_type.strip().upper(),
    )
    db.add(new_loc)
    db.commit()
    db.refresh(new_loc)

    normalized_adj: Dict[tuple, str] = {}
    for item in payload.adjacencies:
        if item.adjacent_location_id == new_loc.location_id:
            continue
        atype = item.adjacency_type.strip().upper()
        if atype == "PATH":
            atype = "LT"
        if atype not in ("LT", "ROOM"):
            raise HTTPException(status_code=400, detail=f"Invalid adjacency_type: {item.adjacency_type}")
        side = item.side.strip().upper()
        if side not in ("LEFT", "RIGHT"):
            raise HTTPException(status_code=400, detail=f"Invalid side: {item.side}")
        normalized_adj[(item.adjacent_location_id, atype)] = side

    for adj_id in payload.adjacent_rooms:
        if adj_id != new_loc.location_id and (adj_id, "ROOM") not in normalized_adj:
            normalized_adj[(adj_id, "ROOM")] = "RIGHT"

    for lmk_id in payload.adjacent_landmarks:
        if lmk_id != new_loc.location_id and (lmk_id, "LT") not in normalized_adj:
            normalized_adj[(lmk_id, "LT")] = "RIGHT"

    for (adj_id, atype), side in normalized_adj.items():
        opp_side = "LEFT" if side == "RIGHT" else "RIGHT"
        db.add(LocationAdjacency(
            location_id=new_loc.location_id,
            adjacent_location_id=adj_id,
            adjacency_type=atype,
            side=side,
        ))
        existing_rev = db.query(LocationAdjacency).filter(
            LocationAdjacency.location_id == adj_id,
            LocationAdjacency.adjacent_location_id == new_loc.location_id,
            LocationAdjacency.adjacency_type == atype,
        ).first()
        if not existing_rev:
            db.add(LocationAdjacency(
                location_id=adj_id,
                adjacent_location_id=new_loc.location_id,
                adjacency_type=atype,
                side=opp_side,
            ))

    db.commit()
    get_cached_db_locations(db, force_refresh=True)
    return {"status": "SUCCESS", "location_id": new_loc.location_id, "name": new_loc.name}

@app.get("/api/robots/{robot_id}/location")
def get_robot_location(robot_id: int, db: Session = Depends(get_db)):
    """Returns the robot's live coordinates, current room name, and latest OCR lock."""
    state = get_or_init_robot_state(robot_id, db)
    return {
        "robot_id": robot_id,
        "location_id": state["location_id"],
        "location_name": state["location_name"],
        "x": state["x"],
        "y": state["y"],
        "heading_deg": state["heading_deg"],
        "distance_traveled_m": state["distance_traveled_m"],
        "last_action": state["last_action"],
        "position_note": state["position_note"],
        "ocr_matched": state.get("ocr_matched", False),
        "ocr_detected_text": state.get("ocr_detected_text"),
    }

# --- Screen 06 & 07: Autonomous Missions ---
@app.post("/api/missions/plan")
def plan_mission(req: MissionStartRequest, db: Session = Depends(get_db)):
    """Finds the shortest corridor route and ETA between pickup and drop locations."""
    nav = CampusNavigator(db)
    route = nav.get_route_details(req.pickup_location_id, req.drop_location_id)
    return route

@app.post("/api/missions/start")
def start_mission(req: MissionStartRequest, db: Session = Depends(get_db)):
    """Creates a new mission, initial mission_track, and control_session, then marks robot BUSY."""
    nav = CampusNavigator(db)
    route = nav.get_route_details(req.pickup_location_id, req.drop_location_id)

    # Create mission record
    mission = Mission(
        robot_id=req.robot_id,
        pickup_location_id=req.pickup_location_id,
        drop_location_id=req.drop_location_id,
        mode="AUTO",
        status="IN_PROGRESS",
        distance_m=route["total_distance_m"],
        duration_s=route["eta_seconds"],
        started_at=datetime.utcnow()
    )
    db.add(mission)
    db.commit()
    db.refresh(mission)

    pickup_name = route['steps'][0]['name'] if route.get('steps') else f"Location {req.pickup_location_id}"

    # Initial track (awaits Start OCR match to begin route movement)
    track = MissionTrack(
        mission_id=mission.mission_id,
        location_id=req.pickup_location_id,
        position_note=f"Scan Start OCR ({pickup_name}) to Begin",
        distance_so_far_m=0,
        speed_mps=0.0,
        eta_seconds=route["eta_seconds"]
    )
    db.add(track)

    # Create a control_session record for this mission using robot settings or planned route speed
    rs = db.query(RobotSettings).filter(RobotSettings.robot_id == req.robot_id).first()
    session_speed = float(rs.max_speed_mps) if (rs and rs.max_speed_mps is not None) else float(route.get("avg_speed_mps", 0.60))
    control_session = ControlSession(
        robot_id=req.robot_id,
        mission_id=mission.mission_id,
        mode=req.mode or "AUTO",
        speed_mps=session_speed,
        wifi_signal_pct=92,
        emergency_stop=False,
        started_at=datetime.utcnow(),
    )
    db.add(control_session)

    # Update robot status to BUSY & initialize live mission OCR state
    robot = db.query(Robot).filter(Robot.robot_id == req.robot_id).first()
    if robot:
        robot.status = "BUSY"
        robot.current_location_id = req.pickup_location_id
    db.commit()

    ocr_engine.reset_recent()
    state = get_or_init_robot_state(req.robot_id, db)
    state["location_id"] = req.pickup_location_id
    state["location_name"] = pickup_name
    state["mission_id"] = mission.mission_id
    state["mission_pickup_id"] = req.pickup_location_id
    state["mission_drop_id"] = req.drop_location_id
    state["mission_pickup_started"] = False
    state["pickup_started_ts"] = 0.0
    state["mission_completed"] = False
    state["mission_status"] = "IN_PROGRESS"
    state["ocr_mission_event"] = None
    state["ocr_matched"] = False
    state["last_ocr_match_ts"] = 0.0
    state["position_note"] = f"Scan Start OCR ({pickup_name}) to Begin"

    return {
        "mission_id": mission.mission_id,
        "status": "IN_PROGRESS",
        "route": route
    }

@app.get("/api/missions/{mission_id}/live")
def get_mission_live(mission_id: int, db: Session = Depends(get_db)):
    """Returns live mission telemetry, route progress, OCR status, and latest detection info."""
    mission = db.query(Mission).filter(Mission.mission_id == mission_id).first()
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")

    last_track = db.query(MissionTrack).filter(
        MissionTrack.mission_id == mission_id
    ).order_by(MissionTrack.recorded_at.desc()).first()

    state = get_or_init_robot_state(mission.robot_id, db)
    same_mission = (state.get("mission_id") == mission_id)

    return {
        "mission_id": mission.mission_id,
        "robot_id": mission.robot_id,
        "status": mission.status,
        "pickup": mission.pickup_location.name if mission.pickup_location else f"Location {mission.pickup_location_id}",
        "drop": mission.drop_location.name if mission.drop_location else f"Location {mission.drop_location_id}",
        "total_distance_m": mission.distance_m or 0,
        "distance_so_far_m": last_track.distance_so_far_m if last_track else 0,
        "speed_mps": float(last_track.speed_mps) if last_track else 0.0,
        "eta_seconds": last_track.eta_seconds if last_track else (mission.duration_s or 0),
        "position_note": last_track.position_note if last_track else "Waiting for Start OCR",
        "pickup_verified": state.get("mission_pickup_started", False) if same_mission else (mission.status == "SUCCESS"),
        "mission_completed": mission.status == "SUCCESS",
        "ocr_matched": state.get("ocr_matched", False) if same_mission else False,
        "ocr_detected_text": state.get("ocr_detected_text") if same_mission else None,
        "latest_detection": latest_detection_summary
    }

# --- Screen 07: Complete or Abort Mission ---
@app.post("/api/missions/{mission_id}/complete")
def complete_mission(mission_id: int, req: MissionCompleteRequest = MissionCompleteRequest(), db: Session = Depends(get_db)):
    """Marks a mission as SUCCESS or STOPPED, closes its control_session, and frees the robot."""
    mission = db.query(Mission).filter(Mission.mission_id == mission_id).first()
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")

    mission.status = req.status
    mission.completed_at = datetime.utcnow()
    if mission.started_at:
        mission.duration_s = int((mission.completed_at - mission.started_at).total_seconds())

    # Free robot back to AVAILABLE
    robot = db.query(Robot).filter(Robot.robot_id == mission.robot_id).first()
    if robot:
        robot.status = "AVAILABLE"
        robot.current_location_id = mission.drop_location_id

    state = get_or_init_robot_state(mission.robot_id, db)
    if state.get("mission_id") == mission_id:
        state["mission_completed"] = (req.status == "SUCCESS")
        state["mission_status"] = req.status
        state["last_action"] = "STOP"

    # Close open control_session rows for this mission
    _close_mission_control_sessions(mission_id, db, emergency_stop=(req.status != "SUCCESS"))

    db.commit()
    return {
        "status": "MISSION_COMPLETED",
        "mission_id": mission_id,
        "final_status": mission.status,
        "duration_s": mission.duration_s
    }

# --- Screen 08: Mission History ---
@app.get("/api/missions/history")
def get_mission_history(db: Session = Depends(get_db)):
    """Returns the latest 30 missions with summary stats and counts from mission_track, detection, and control_session."""
    missions = db.query(Mission).order_by(Mission.created_at.desc()).limit(30).all()
    items = []
    total_dist = 0
    success_count = 0

    for m in missions:
        dist = m.distance_m or 0
        total_dist += dist
        if m.status == "SUCCESS":
            success_count += 1

        dur_str = f"{m.duration_s // 60}m {m.duration_s % 60}s" if m.duration_s else "0m 0s"
        time_diff = (datetime.utcnow() - m.created_at).total_seconds()
        if time_diff < 3600:
            time_str = f"Just now ({int(time_diff // 60)}m ago)"
        elif time_diff < 86400:
            time_str = f"Today · {m.created_at.strftime('%H:%M')}"
        else:
            time_str = f"{m.created_at.strftime('%b %d · %H:%M')}"

        track_ids = [
            tid for (tid,) in db.query(MissionTrack.track_id).filter(MissionTrack.mission_id == m.mission_id).all()
        ]
        det_count = (
            db.query(Detection).filter(Detection.track_id.in_(track_ids)).count()
            if track_ids else 0
        )
        session_count = db.query(ControlSession).filter(ControlSession.mission_id == m.mission_id).count()

        items.append({
            "mission_id": m.mission_id,
            "robot_id": m.robot_id,
            "robot_name": m.robot.name if m.robot else f"Robot {m.robot_id}",
            "pickup": m.pickup_location.name if m.pickup_location else f"Location {m.pickup_location_id}",
            "drop": m.drop_location.name if m.drop_location else f"Location {m.drop_location_id}",
            "mode": m.mode,
            "status": m.status,
            "distance_m": dist,
            "duration": dur_str,
            "time_ago": time_str,
            "note": "Corridor route" if m.status == "SUCCESS" else "Stopped for obstacle",
            "track_count": len(track_ids),
            "detection_count": det_count,
            "session_count": session_count,
        })

    total_m = len(missions)
    rate = int((success_count / total_m) * 100) if total_m > 0 else 100

    return {
        "summary": {
            "total_missions": total_m,
            "total_distance_km": round(total_dist / 1000.0, 2),
            "success_rate_pct": rate
        },
        "missions": items
    }


@app.get("/api/missions/{mission_id}/details")
def get_mission_details(mission_id: int, db: Session = Depends(get_db)):
    """Returns all control_session, mission_track, and detection records related to a selected mission."""
    mission = db.query(Mission).filter(Mission.mission_id == mission_id).first()
    if not mission:
        raise HTTPException(status_code=404, detail="Mission not found")

    # 1. Fetch control_session records for this mission
    sessions_db = db.query(ControlSession).filter(
        ControlSession.mission_id == mission_id
    ).order_by(ControlSession.started_at.desc()).all()

    control_sessions = [
        {
            "session_id": cs.session_id,
            "mode": cs.mode,
            "speed_mps": float(cs.speed_mps) if cs.speed_mps is not None else 0.60,
            "wifi_signal_pct": cs.wifi_signal_pct if cs.wifi_signal_pct is not None else 90,
            "emergency_stop": bool(cs.emergency_stop),
            "started_at": cs.started_at.strftime("%Y-%m-%d %H:%M:%S") if cs.started_at else None,
            "ended_at": cs.ended_at.strftime("%Y-%m-%d %H:%M:%S") if cs.ended_at else "Active",
        }
        for cs in sessions_db
    ]

    # 2. Fetch mission_track checkpoints chronologically
    tracks_db = db.query(MissionTrack).filter(
        MissionTrack.mission_id == mission_id
    ).order_by(MissionTrack.recorded_at.asc(), MissionTrack.track_id.asc()).all()

    track_ids = [t.track_id for t in tracks_db]
    mission_tracks = [
        {
            "track_id": t.track_id,
            "location_id": t.location_id,
            "location_name": t.location.name if t.location else "Unknown",
            "position_note": t.position_note or "In transit",
            "distance_so_far_m": t.distance_so_far_m or 0,
            "speed_mps": float(t.speed_mps) if t.speed_mps is not None else 0.0,
            "eta_seconds": t.eta_seconds or 0,
            "recorded_at": t.recorded_at.strftime("%H:%M:%S") if t.recorded_at else "",
        }
        for t in tracks_db
    ]

    # 3. Fetch detection logs linked via track_id to this mission's tracks
    detections_db = (
        db.query(Detection)
        .filter(Detection.track_id.in_(track_ids))
        .order_by(Detection.detected_at.desc(), Detection.detection_id.desc())
        .limit(60)
        .all()
        if track_ids else []
    )
    detections = [
        {
            "detection_id": d.detection_id,
            "track_id": d.track_id,
            "object_class": d.object_class,
            "label_text": d.label_text or "",
            "confidence_pct": d.confidence_pct or 0,
            "distance_m": float(d.distance_m) if d.distance_m is not None else None,
            "guidance_cmd": d.guidance_cmd or "MOVE FORWARD",
            "detected_at": d.detected_at.strftime("%H:%M:%S") if d.detected_at else "",
        }
        for d in detections_db
    ]

    dur_str = f"{mission.duration_s // 60}m {mission.duration_s % 60}s" if mission.duration_s else "0m 0s"
    return {
        "mission": {
            "mission_id": mission.mission_id,
            "robot_id": mission.robot_id,
            "robot_name": mission.robot.name if mission.robot else f"Robot {mission.robot_id}",
            "pickup": mission.pickup_location.name if mission.pickup_location else f"Location {mission.pickup_location_id}",
            "drop": mission.drop_location.name if mission.drop_location else f"Location {mission.drop_location_id}",
            "mode": mission.mode,
            "status": mission.status,
            "distance_m": mission.distance_m or 0,
            "duration": dur_str,
            "started_at": mission.started_at.strftime("%Y-%m-%d %H:%M") if mission.started_at else "",
            "completed_at": mission.completed_at.strftime("%Y-%m-%d %H:%M") if mission.completed_at else "Ongoing",
        },
        "control_sessions": control_sessions,
        "mission_tracks": mission_tracks,
        "detections": detections,
        "counts": {
            "sessions": len(control_sessions),
            "tracks": len(mission_tracks),
            "detections": len(detections),
        },
    }

# --- Screen 09: Settings ---
@app.put("/api/robots/{robot_id}/settings")
def update_settings(robot_id: int, req: SettingsUpdateRequest, db: Session = Depends(get_db)):
    """Saves updated speed, YOLO detection, obstacle avoidance, and OCR settings for a robot."""
    settings = db.query(RobotSettings).filter(RobotSettings.robot_id == robot_id).first()
    if not settings:
        settings = RobotSettings(robot_id=robot_id)
        db.add(settings)

    if req.max_speed_mps is not None:
        settings.max_speed_mps = req.max_speed_mps
    if req.object_detection_enabled is not None:
        settings.object_detection_enabled = req.object_detection_enabled
    if req.detection_model is not None:
        settings.detection_model = req.detection_model
    if req.obstacle_avoidance_enabled is not None:
        settings.obstacle_avoidance_enabled = req.obstacle_avoidance_enabled
    if req.door_label_reading_enabled is not None:
        settings.door_label_reading_enabled = req.door_label_reading_enabled

    db.commit()
    return {"status": "SETTINGS_UPDATED", "robot_id": robot_id}

# --- Video Streaming & Mobile Camera Feed Handling ---
@app.post("/api/video/config")
def config_camera_source(cfg: CameraSourceConfig):
    """Changes the optional OpenCV webcam or IP camera URL used by the MJPEG feed."""
    global camera_source, cap
    camera_source = int(cfg.source) if cfg.source.isdigit() else cfg.source
    if cap is not None and cap.isOpened():
        cap.release()
    cap = None
    return {"status": "CAMERA_SOURCE_UPDATED", "source": str(camera_source)}

@app.post("/api/video/upload-frame")
async def upload_frame_from_phone(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Legacy HTTP fallback endpoint for uploading single camera frames.
    Prefer WebSocket `/ws/vision` for continuous real-time streaming.
    """
    global latest_frame, latest_detection_summary
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame")

    h, w = frame.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        h, w = frame.shape[:2]

    raw_frame = frame.copy()
    ocr_result = None
    if is_door_ocr_enabled(1, db):
        db_locs = get_cached_db_locations(db)
        ocr_result = ocr_engine.scan_and_match(raw_frame, db_locs)

    annotated_frame, detections, summary = detector.process_frame(frame, source_label="PHONE CAM · HD")
    if ocr_result:
        ocr_engine.draw_ocr_overlay(annotated_frame, ocr_result)
        summary["ocr_result"] = ocr_result

    latest_frame = annotated_frame
    latest_detection_summary = summary

    if ocr_result and ocr_result.get("matched"):
        loc_update = apply_ocr_location_update(1, ocr_result, db)
    else:
        loc_update = update_robot_location_from_action(
            robot_id=1,
            action=summary["recommended_action"],
            speed_mps=0.60,
            db=db,
            instruction_note=summary["instruction"],
        )

    try:
        for d in detections:
            det_record = Detection(
                robot_id=1,
                track_id=None,
                object_class=d["class"],
                label_text=f"{d['distance_m']}m ({d['zone']})"[:100],
                confidence_pct=max(0, min(100, int(d["confidence_pct"]))),
                distance_m=round(float(d["distance_m"]), 2),
                guidance_cmd=summary["recommended_action"][:100],
                detected_at=datetime.utcnow(),
            )
            db.add(det_record)
        db.commit()
    except Exception as e:
        print(f"[DB Warning] Detection logging: {e}")
        db.rollback()

    return {
        "status": "PROCESSED",
        "frame_width": w,
        "frame_height": h,
        "detections": detections,
        "summary": summary,
        "ocr_result": ocr_result,
        "location_update": loc_update,
    }


@app.websocket("/ws/vision")
async def websocket_vision_stream(
    websocket: WebSocket,
    robot_id: int = Query(1),
    mission_id: Optional[int] = Query(None),
):
    """
    Continuous bidirectional WebSocket channel for live mobile camera streaming.
    - Client sends binary JPEG camera frames (or JSON control/move messages).
    - Server runs YOLOv8n obstacle detection + offline RapidOCR door/sign recognition,
      matches OCR text against MySQL `location` table, updates robot location in real time,
      and replies immediately over the same WebSocket.
    """
    global latest_frame, latest_detection_summary
    await websocket.accept()
    db = SessionLocal()
    frame_counter = 0
    print(f"[WebSocket /ws/vision] Connected: robot_id={robot_id}, mission_id={mission_id}")

    def _on_ocr_match(matched: Dict[str, Any]):
        bg_db = SessionLocal()
        try:
            apply_ocr_location_update(robot_id, matched, bg_db, mission_id=mission_id)
        finally:
            bg_db.close()

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            # 1. Binary JPEG Frame from Mobile Camera
            frame_bytes = message.get("bytes")
            if frame_bytes:
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    await websocket.send_json({"type": "error", "detail": "Invalid frame bytes"})
                    continue

                h, w = frame.shape[:2]
                if max(h, w) > 640:
                    scale = 640.0 / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    h, w = frame.shape[:2]

                # Dispatch non-blocking OCR on untouched raw frame if door reading is enabled
                if is_door_ocr_enabled(robot_id, db):
                    db_locs = get_cached_db_locations(db)
                    ocr_engine.submit_frame_async(frame, db_locs, on_match=_on_ocr_match)

                annotated_frame, detections, summary = await asyncio.to_thread(
                    detector.process_frame, frame, "WS LIVE · HD"
                )

                recent_ocr = ocr_engine.get_recent_ocr_result(ttl_sec=5.0)
                if recent_ocr:
                    ocr_engine.draw_ocr_overlay(annotated_frame, recent_ocr)
                    summary["ocr_result"] = recent_ocr

                latest_frame = annotated_frame
                frame_counter += 1

                # Update robot location based on obstacle-avoidance decision (preserving recent OCR lock)
                loc_update = update_robot_location_from_action(
                    robot_id=robot_id,
                    action=summary["recommended_action"],
                    speed_mps=0.60,
                    db=db,
                    mission_id=mission_id,
                    step_dt=0.35,
                    instruction_note=summary["instruction"],
                )

                # If Drop OCR completed the mission, enforce STOP command in summary & live HUD
                if loc_update.get("mission_completed"):
                    summary["recommended_action"] = "STOP"
                    summary["instruction"] = f"Arrived at {loc_update['location_name']}. Mission completed."
                    summary["safety_status"] = "ARRIVED"
                    summary["arrow"] = "[STOP] MISSION COMPLETE"

                latest_detection_summary = summary

                # Throttle MySQL detection row inserts (~1s) for smooth streaming speed
                state = get_or_init_robot_state(robot_id, db)
                now = time.time()
                if detections and (now - state.get("last_det_log", 0.0) >= 1.0):
                    state["last_det_log"] = now
                    active_track_id = _latest_mission_track_id(mission_id, db)
                    try:
                        for d in detections[:5]:
                            db.add(Detection(
                                robot_id=robot_id,
                                track_id=active_track_id,
                                object_class=d["class"],
                                label_text=f"{d['distance_m']}m ({d['zone']})"[:100],
                                confidence_pct=max(0, min(100, int(d["confidence_pct"]))),
                                distance_m=round(float(d["distance_m"]), 2),
                                guidance_cmd=summary["recommended_action"][:100],
                                detected_at=datetime.utcnow(),
                            ))
                        db.commit()
                    except Exception as e:
                        print(f"[DB Warning] WS Detection logging: {e}")
                        db.rollback()

                await websocket.send_json({
                    "type": "vision_result",
                    "frame_id": frame_counter,
                    "frame_width": w,
                    "frame_height": h,
                    "detections": detections,
                    "summary": summary,
                    "ocr_result": recent_ocr,
                    "location_update": loc_update,
                })

            # 2. Optional JSON Ping / Keepalive over WebSocket
            elif message.get("text"):
                try:
                    payload = json.loads(message["text"])
                except Exception:
                    continue

                if payload.get("type") == "ping":
                    await websocket.send_json({"type": "pong", "ts": time.time()})
    except WebSocketDisconnect:
        print(f"[WebSocket /ws/vision] Disconnected: robot_id={robot_id}")
    except Exception as e:
        print(f"[WebSocket /ws/vision] Error: {e}")
    finally:
        db.close()


def generate_video_stream():
    """Streams continuous JPEG frames for the MJPEG robot feed endpoint."""
    global cap, latest_frame, latest_detection_summary, camera_source
    while True:
        annotated_frame = None

        # 1. Try reading from hardware camera / IP Webcam if configured
        if camera_source is not None:
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(camera_source)
            if cap is not None and cap.isOpened():
                ret, captured = cap.read()
                if ret:
                    annotated_frame, _, summary = detector.process_frame(captured, source_label="CAM · HD")
                    latest_detection_summary = summary

        # 2. Fallback to latest processed frame from mobile phone
        if annotated_frame is None:
            if latest_frame is not None:
                annotated_frame = latest_frame
            else:
                # Idle placeholder frame
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                placeholder[:] = (30, 24, 16) # dark slate
                cv2.putText(placeholder, "Waiting for WebSocket Camera Stream...", (65, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (200, 200, 200), 2)
                annotated_frame = placeholder

        # Encode to JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ret:
            time.sleep(0.04)
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.04) # ~25 FPS

@app.get("/api/video/feed")
def video_feed():
    """
    MJPEG Live Video Stream for Flutter Live View widget.
    """
    return StreamingResponse(
        generate_video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/api/detections/latest")
def get_latest_detections():
    """Returns the latest obstacle detection and navigation recommendation summary."""
    return latest_detection_summary

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
