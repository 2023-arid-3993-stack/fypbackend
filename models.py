from datetime import datetime
from sqlalchemy import Column, Integer, BigInteger, SmallInteger, String, DateTime, ForeignKey, Boolean, Numeric, UniqueConstraint, CheckConstraint
from sqlalchemy.orm import relationship
from database import Base

class Building(Base):
    """Stores campus building names (top level of the indoor map hierarchy)."""
    __tablename__ = "building"
    building_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    floors = relationship("Floor", back_populates="building", cascade="all, delete-orphan")

class Floor(Base):
    """Stores floors inside a building (for example, Ground Floor)."""
    __tablename__ = "floor"
    floor_id = Column(Integer, primary_key=True, autoincrement=True)
    building_id = Column(Integer, ForeignKey("building.building_id", ondelete="CASCADE"), nullable=False)
    floor_number = Column(SmallInteger, nullable=False)
    name = Column(String(50), nullable=False)

    __table_args__ = (
        UniqueConstraint("building_id", "floor_number", name="uq_floor_building_number"),
    )

    building = relationship("Building", back_populates="floors")
    locations = relationship("Location", back_populates="floor")

class Location(Base):
    """Stores saved indoor rooms, labs, offices, and landmarks for navigation and OCR matching."""
    __tablename__ = "location"
    location_id = Column(Integer, primary_key=True, autoincrement=True)
    floor_id = Column(Integer, ForeignKey("floor.floor_id"), nullable=False)
    name = Column(String(100), nullable=False)
    location_type = Column(String(20), nullable=False)  # LAB, OFFICE, ROOM, STAIRS, GATE
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    floor = relationship("Floor", back_populates="locations")

class LocationAdjacency(Base):
    """Links two neighboring locations by type (ROOM or LT) and side (LEFT or RIGHT)."""
    __tablename__ = "location_adjacency"
    location_id = Column(Integer, ForeignKey("location.location_id", ondelete="CASCADE"), primary_key=True)
    adjacent_location_id = Column(Integer, ForeignKey("location.location_id"), primary_key=True)
    adjacency_type = Column(String(10), primary_key=True)  # LT, ROOM
    side = Column(String(10), nullable=False)  # LEFT, RIGHT

    __table_args__ = (
        CheckConstraint("adjacency_type IN ('LT', 'ROOM')", name="chk_adjacency_type"),
        CheckConstraint("side IN ('LEFT', 'RIGHT')", name="chk_adjacency_side"),
        CheckConstraint("location_id <> adjacent_location_id", name="chk_not_self"),
    )

class Robot(Base):
    """Stores each robot car's hardware info, availability status, battery, and live location."""
    __tablename__ = "robot"
    robot_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    device_address = Column(String(100), unique=True, nullable=True)
    hardware = Column(String(50), default="ESP32-CAM")
    firmware_version = Column(String(20), default="2.4.1")
    status = Column(String(20), nullable=False, default="OFFLINE")  # AVAILABLE, BUSY, OFFLINE
    battery_pct = Column(SmallInteger, default=100)
    current_location_id = Column(Integer, ForeignKey("location.location_id"), nullable=True)
    last_seen_at = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)

    current_location = relationship("Location")
    settings = relationship("RobotSettings", back_populates="robot", uselist=False, cascade="all, delete-orphan")
    control_sessions = relationship("ControlSession", back_populates="robot")
    missions = relationship("Mission", back_populates="robot", foreign_keys="[Mission.robot_id]")
    detections = relationship("Detection", back_populates="robot")

class RobotSettings(Base):
    """Stores per-robot vision, speed limit, obstacle avoidance, and OCR toggle settings."""
    __tablename__ = "robot_settings"
    robot_id = Column(Integer, ForeignKey("robot.robot_id", ondelete="CASCADE"), primary_key=True)
    max_speed_mps = Column(Numeric(4, 2), nullable=False, default=1.20)
    object_detection_enabled = Column(Boolean, nullable=False, default=True)
    detection_model = Column(String(50), nullable=False, default="YOLOv8")
    obstacle_avoidance_enabled = Column(Boolean, nullable=False, default=True)
    door_label_reading_enabled = Column(Boolean, nullable=False, default=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    robot = relationship("Robot", back_populates="settings")

class Mission(Base):
    """Stores each autonomous delivery/navigation trip from pickup to drop location."""
    __tablename__ = "mission"
    mission_id = Column(Integer, primary_key=True, autoincrement=True)
    robot_id = Column(Integer, ForeignKey("robot.robot_id"), nullable=False)
    pickup_location_id = Column(Integer, ForeignKey("location.location_id"), nullable=False)
    drop_location_id = Column(Integer, ForeignKey("location.location_id"), nullable=False)
    mode = Column(String(10), nullable=False, default="AUTO")  # AUTO, MANUAL
    status = Column(String(20), nullable=False, default="IN_PROGRESS")  # IN_PROGRESS, SUCCESS, STOPPED, ABORTED
    distance_m = Column(Integer, nullable=True, default=0)
    duration_s = Column(Integer, nullable=True, default=0)
    abort_location_id = Column(Integer, ForeignKey("location.location_id"), nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    robot = relationship("Robot", back_populates="missions", foreign_keys=[robot_id])
    pickup_location = relationship("Location", foreign_keys=[pickup_location_id])
    drop_location = relationship("Location", foreign_keys=[drop_location_id])
    abort_location = relationship("Location", foreign_keys=[abort_location_id])
    tracks = relationship("MissionTrack", back_populates="mission", cascade="all, delete-orphan")

class MissionTrack(Base):
    """Stores step-by-step live checkpoints, speed, distance, and ETA during a mission."""
    __tablename__ = "mission_track"
    track_id = Column(BigInteger, primary_key=True, autoincrement=True)
    mission_id = Column(Integer, ForeignKey("mission.mission_id", ondelete="CASCADE"), nullable=False)
    location_id = Column(Integer, ForeignKey("location.location_id"), nullable=True)
    position_note = Column(String(200), nullable=True)
    distance_so_far_m = Column(Integer, nullable=True, default=0)
    speed_mps = Column(Numeric(4, 2), nullable=True, default=0.60)
    eta_seconds = Column(Integer, nullable=True, default=0)
    recorded_at = Column(DateTime, default=datetime.utcnow)

    mission = relationship("Mission", back_populates="tracks")
    location = relationship("Location")
    detections = relationship("Detection", back_populates="mission_track")

class Detection(Base):
    """Logs AI obstacle detections and OCR sign matches linked to a robot and mission_track."""
    __tablename__ = "detection"
    detection_id = Column(BigInteger, primary_key=True, autoincrement=True)
    robot_id = Column(Integer, ForeignKey("robot.robot_id"), nullable=False)
    object_class = Column(String(50), nullable=False)  # person, chair, backpack, etc.
    label_text = Column(String(100), nullable=True)
    confidence_pct = Column(SmallInteger, nullable=True)
    distance_m = Column(Numeric(4, 2), nullable=True)
    guidance_cmd = Column(String(100), nullable=True)
    detected_at = Column(DateTime, default=datetime.utcnow)
    track_id = Column(BigInteger, ForeignKey("mission_track.track_id"), nullable=True)

    __table_args__ = (
        CheckConstraint("confidence_pct >= 0 AND confidence_pct <= 100", name="chk_detection_confidence"),
    )

    robot = relationship("Robot", back_populates="detections")
    mission_track = relationship("MissionTrack", back_populates="detections")

class ControlSession(Base):
    """Tracks the control mode (AUTO/MANUAL), speed, Wi-Fi signal, and stop status for a mission."""
    __tablename__ = "control_session"
    session_id = Column(BigInteger, primary_key=True, autoincrement=True)
    robot_id = Column(Integer, ForeignKey("robot.robot_id"), nullable=False)
    mission_id = Column(Integer, ForeignKey("mission.mission_id"), nullable=True)
    mode = Column(String(10), nullable=False, default="MANUAL")  # MANUAL, AUTO
    speed_mps = Column(Numeric(4, 2), default=0.60)
    wifi_signal_pct = Column(SmallInteger, default=92)
    emergency_stop = Column(Boolean, nullable=False, default=False)
    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)

    robot = relationship("Robot", back_populates="control_sessions")
    mission = relationship("Mission")
