import re
import time
import threading
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None


def _normalize_spaced(text: str) -> str:
    """Lowercase, strip punctuation, normalize leading zeros in numbers, collapse spaces."""
    s = (text or "").lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b0+(\d+)", r"\1", s)
    # Common OCR confusion at start of "Lab <num>" -> "1ab 4" or "iab 4"
    s = re.sub(r"\b[1i]ab\s*(\d+)\b", r"lab \1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_compact(text: str) -> str:
    """Alphanumeric-only compact key with normalized leading zeros (e.g. 'LAB 04' -> 'lab4')."""
    s = _normalize_spaced(text)
    s = re.sub(r"([a-z]+)0+(\d+)", r"\1\2", s)
    return s.replace(" ", "")


def _digits_in(text: str) -> List[str]:
    """Extracts number tokens from text so Lab 4 does not mistakenly match Lab 3 or Lab 5."""
    return re.findall(r"\d+", text or "")


def _build_location_aliases(loc_name: str) -> List[Tuple[str, str]]:
    """
    Generates (spaced_alias, compact_alias) pairs for a DB location name.
    e.g., 'Lab 7 (Docking Bay)' -> [('lab 7 docking bay', 'lab7dockingbay'), ('lab 7', 'lab7'), ('docking bay', 'dockingbay')]
    """
    variants = [loc_name]
    if "(" in loc_name:
        prefix = loc_name.split("(", 1)[0].strip()
        if prefix:
            variants.append(prefix)
        inner = loc_name.split("(", 1)[1].split(")", 1)[0].strip()
        if len(inner) >= 5:
            variants.append(inner)

    aliases: List[Tuple[str, str]] = []
    seen = set()
    for v in variants:
        spaced = _normalize_spaced(v)
        compact = _normalize_compact(v)
        if compact and compact not in seen:
            seen.add(compact)
            aliases.append((spaced, compact))
    return aliases


def match_ocr_text_to_locations(
    ocr_items: List[Dict[str, Any]],
    locations: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Matches recognized OCR text candidates against saved MySQL locations.
    Supports exact compact matches ('lab4' -> 'Lab 4'), adjacent multi-line merges ('LAB' + '4'),
    word-boundary substring matches, and safe non-digit fuzzy matching.
    """
    if not ocr_items or not locations:
        return None

    # Build candidate strings from individual OCR detections + adjacent pair merges
    candidates: List[Dict[str, Any]] = []
    for item in ocr_items:
        if item.get("confidence", 0.0) >= 0.40 and item.get("text", "").strip():
            candidates.append(item)

    if len(candidates) >= 2:
        for i in range(len(candidates) - 1):
            t1 = candidates[i]["text"].strip()
            t2 = candidates[i + 1]["text"].strip()
            merged = f"{t1} {t2}"
            b1 = candidates[i]["bbox"]
            b2 = candidates[i + 1]["bbox"]
            candidates.append({
                "text": merged,
                "confidence": min(candidates[i]["confidence"], candidates[i + 1]["confidence"]),
                "bbox": [
                    min(b1[0], b2[0]),
                    min(b1[1], b2[1]),
                    max(b1[2], b2[2]),
                    max(b1[3], b2[3]),
                ],
            })

    best_match = None
    best_score = 0.0

    for cand in candidates:
        raw_text = cand["text"].strip()
        conf = float(cand["confidence"])
        ocr_spaced = _normalize_spaced(raw_text)
        ocr_compact = _normalize_compact(raw_text)
        ocr_digits = _digits_in(ocr_compact)

        if len(ocr_compact) < 3:
            continue

        for loc in locations:
            aliases = _build_location_aliases(loc["name"])
            for alias_spaced, alias_compact in aliases:
                if not alias_compact:
                    continue
                alias_digits = _digits_in(alias_compact)

                # Strict digit safety: if location has digits (e.g. Lab 4),
                # OCR text MUST contain the exact same digits so Lab 4 never matches Lab 5.
                if alias_digits and ocr_digits != alias_digits:
                    continue

                score = 0.0
                # 1. Exact compact match ('lab4' == 'lab4', 'admin' == 'admin')
                if ocr_compact == alias_compact:
                    score = 1.0 * conf
                # 2. Word-boundary spaced match ('welcome to lab 4' contains 'lab 4')
                elif len(alias_spaced) >= 4 and re.search(
                    r"(?<![a-z0-9])" + re.escape(alias_spaced) + r"(?![a-z0-9])",
                    ocr_spaced,
                ):
                    score = 0.94 * conf
                # 3. Compact containment if alias is specific enough
                elif len(alias_compact) >= 4 and alias_compact in ocr_compact:
                    score = 0.90 * conf
                # 4. Fuzzy match only for alphabetic names (e.g. 'Recepton' -> 'Reception')
                elif not alias_digits and not ocr_digits and len(alias_compact) >= 5:
                    ratio = SequenceMatcher(None, ocr_compact, alias_compact).ratio()
                    if ratio >= 0.80:
                        score = ratio * 0.88 * conf

                if score > best_score and score >= 0.38:
                    best_score = score
                    best_match = {
                        "detected_text": raw_text,
                        "confidence_pct": int(round(conf * 100)),
                        "matched": True,
                        "matched_location_id": loc["location_id"],
                        "matched_location_name": loc["name"],
                        "matched_location_type": loc.get("location_type", "LAB"),
                        "match_score": round(score, 3),
                        "bbox": cand["bbox"],
                    }

    return best_match


class LocationOCREngine:
    """
    100% offline CPU OCR engine (RapidOCR ONNX Runtime) with background worker thread
    so live WebSocket YOLOv8 streaming stays fast (~20 FPS) with zero frame lag.
    """

    def __init__(self, min_interval_sec: float = 0.7):
        self.engine = RapidOCR(use_cls=False) if RapidOCR is not None else None
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._worker_busy = False
        self._last_scan_ts = 0.0
        self._latest_ocr_result: Optional[Dict[str, Any]] = None
        self._latest_raw_texts: List[Dict[str, Any]] = []
        self._latest_result_ts = 0.0
        self._cached_locations: List[Dict[str, Any]] = []
        self._on_match_callback = None

        if self.engine is not None:
            print("[LocationOCREngine] RapidOCR ONNX Runtime (CPU, Offline) initialized!")
        else:
            print("[LocationOCREngine] Warning: rapidocr_onnxruntime not installed.")

    def set_locations_cache(self, locations: List[Dict[str, Any]]):
        """Updates the in-memory list of database locations used by the OCR worker."""
        with self._lock:
            self._cached_locations = list(locations)

    def submit_frame_async(
        self,
        frame: np.ndarray,
        locations: List[Dict[str, Any]],
        on_match=None,
    ):
        """Non-blocking OCR dispatch: runs in background thread at throttled interval."""
        if self.engine is None or frame is None:
            return
        now = time.time()
        with self._lock:
            self._cached_locations = list(locations)
            if on_match is not None:
                self._on_match_callback = on_match
            if self._worker_busy or (now - self._last_scan_ts) < self.min_interval_sec:
                return
            self._worker_busy = True
            self._last_scan_ts = now

        frame_copy = frame.copy()
        t = threading.Thread(target=self._run_ocr_worker, args=(frame_copy,), daemon=True)
        t.start()

    def _run_ocr_worker(self, frame: np.ndarray):
        """Background worker that reads text from a frame, matches DB locations, and fires the callback."""
        try:
            raw_items = self.detect_texts(frame)
            with self._lock:
                locs = list(self._cached_locations)
                cb = self._on_match_callback

            matched = match_ocr_text_to_locations(raw_items, locs)

            # Run DB / mission match callback BEFORE publishing _latest_ocr_result
            # so WebSocket & polling readers always observe committed mission state.
            if matched is not None and cb is not None:
                try:
                    cb(matched)
                except Exception as e:
                    print(f"[LocationOCREngine] Match callback error: {e}")

            now = time.time()
            with self._lock:
                self._latest_raw_texts = raw_items
                if matched is not None:
                    self._latest_ocr_result = matched
                    self._latest_result_ts = now
                elif raw_items:
                    # Keep brief display of raw OCR text if nothing matched DB
                    top = max(raw_items, key=lambda x: x["confidence"])
                    if top["confidence"] >= 0.55 and (now - self._latest_result_ts) > 2.0:
                        self._latest_ocr_result = {
                            "detected_text": top["text"],
                            "confidence_pct": int(round(top["confidence"] * 100)),
                            "matched": False,
                            "matched_location_id": None,
                            "matched_location_name": None,
                            "bbox": top["bbox"],
                        }
                        self._latest_result_ts = now
        except Exception as e:
            print(f"[LocationOCREngine] Worker error: {e}")
        finally:
            with self._lock:
                self._worker_busy = False

    def detect_texts(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Runs RapidOCR on an image frame and returns each detected text with its bounding box."""
        if self.engine is None or frame is None:
            return []
        res, _ = self.engine(frame, use_cls=False)
        items: List[Dict[str, Any]] = []
        if not res:
            return items
        for entry in res:
            # RapidOCR returns [box_points, text, score]
            if len(entry) < 3:
                continue
            pts, text, score = entry[0], str(entry[1]), float(entry[2])
            xs = [int(p[0]) for p in pts]
            ys = [int(p[1]) for p in pts]
            items.append({
                "text": text.strip(),
                "confidence": score,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
            })
        return items

    def scan_and_match(
        self, frame: np.ndarray, locations: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Synchronous OCR scan + DB location match (useful for single-frame API & tests)."""
        raw_items = self.detect_texts(frame)
        matched = match_ocr_text_to_locations(raw_items, locations)
        if matched is not None:
            with self._lock:
                self._latest_ocr_result = matched
                self._latest_result_ts = time.time()
            return matched
        if raw_items:
            top = max(raw_items, key=lambda x: x["confidence"])
            return {
                "detected_text": top["text"],
                "confidence_pct": int(round(top["confidence"] * 100)),
                "matched": False,
                "matched_location_id": None,
                "matched_location_name": None,
                "bbox": top["bbox"],
            }
        return None

    def reset_recent(self):
        """Clears the cached OCR match so a newly started mission waits for fresh camera signs."""
        with self._lock:
            self._latest_ocr_result = None
            self._latest_raw_texts = []
            self._latest_result_ts = 0.0

    def get_recent_ocr_result(self, ttl_sec: float = 3.0) -> Optional[Dict[str, Any]]:
        """Returns the latest OCR result if it was detected within the last few seconds."""
        with self._lock:
            if self._latest_ocr_result and (time.time() - self._latest_result_ts) <= ttl_sec:
                return dict(self._latest_ocr_result)
        return None

    @staticmethod
    def draw_ocr_overlay(frame: np.ndarray, ocr_result: Optional[Dict[str, Any]]) -> np.ndarray:
        """Draws a bounding box and matched location label onto the video frame."""
        if not ocr_result or not ocr_result.get("bbox"):
            return frame
        x1, y1, x2, y2 = [int(v) for v in ocr_result["bbox"]]
        matched = bool(ocr_result.get("matched"))
        color = (247, 85, 168) if matched else (180, 120, 90)  # Purple/Violet for matched OCR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if matched:
            label = f"OCR MATCH: {ocr_result['matched_location_name']} ({ocr_result['confidence_pct']}%)"
        else:
            label = f"OCR: {ocr_result['detected_text']} ({ocr_result['confidence_pct']}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        tag_y1 = max(0, y1 - th - 8)
        cv2.rectangle(frame, (x1, tag_y1), (x1 + tw + 12, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 6, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA
        )
        return frame
