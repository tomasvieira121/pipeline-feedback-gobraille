from __future__ import annotations

import json
import logging
import math
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Iterator, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# data logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("InputIngestion")


# data contract models

# frame metadata
class Metadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    timestamp: float | int = 0
    sensor_id: str | None = None
    frame_id: int | None = None


# scene global context
class GlobalContext(BaseModel):
    model_config = ConfigDict(extra="allow")

    scene_type: str | None = None
    surface: str | None = None
    main_hazard: str | None = None
    overall_risk_level: float | str | None = None


# object classification
class Classification(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    object_class: str = Field(default="unknown", alias="class")
    confidence: float = 0.0
    category: str = "static"  # "static" or "dynamic"


# spatial metrics relative to the pedestrian
class SpatialMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    estimated_distance: float | None = None  # None means distance unknown
    azimuth_deg: float = 0.0
    bbox_normalized: list[float] | None = None


# movement and kinematics
class Movement(BaseModel):
    model_config = ConfigDict(extra="allow")

    approach_delta: float | None = None
    movement_state: str | None = None


# scene graph relations and contextual risk
class SemanticRelations(BaseModel):
    model_config = ConfigDict(extra="allow")

    risk_level: str = "low"  # "high", "medium", "low"
    spatial_relation: str | None = None
    surface_relation: str | None = None


# obstacle detection
class Detection(BaseModel):
    model_config = ConfigDict(extra="allow")

    track_id: int | None = None
    classification: Classification = Field(default_factory=Classification)
    spatial_metrics: SpatialMetrics = Field(default_factory=SpatialMetrics)
    movement: Movement = Field(default_factory=Movement)
    semantic_relations: SemanticRelations = Field(default_factory=SemanticRelations)


# frame input payload
class FrameInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    metadata: Metadata = Field(default_factory=Metadata)
    global_context: GlobalContext = Field(default_factory=GlobalContext)
    detections: list[Detection] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True, by_alias=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameInput:
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, json_str: str) -> FrameInput:
        return cls.model_validate_json(json_str)

    def to_json(self, indent: int | None = None) -> str:
        return self.model_dump_json(exclude_none=True, by_alias=True, indent=indent)


# validation and normalization utils

# parses json string or dict into FrameInput
def parse_frame_input(data: dict[str, Any] | str) -> FrameInput:
    if isinstance(data, str):
        return FrameInput.model_validate_json(data)
    return FrameInput.model_validate(data)


# normalizes payload into standard dictionary format
def normalize_payload(data: dict[str, Any] | str | FrameInput) -> dict[str, Any]:
    if isinstance(data, FrameInput):
        frame_obj = data
    elif isinstance(data, str):
        frame_obj = FrameInput.model_validate_json(data)
    elif isinstance(data, dict):
        frame_obj = FrameInput.model_validate(data)
    else:
        raise TypeError(f"Unsupported input type for normalization: {type(data).__name__}")
    return frame_obj.model_dump(exclude_none=True, by_alias=True)


# checks if frame conforms to expected contract
def validate_frame(data: dict[str, Any] | str | FrameInput) -> tuple[bool, list[str]]:
    try:
        if isinstance(data, FrameInput):
            return True, []
        if isinstance(data, str):
            FrameInput.model_validate_json(data)
        else:
            FrameInput.model_validate(data)
        return True, []
    except ValidationError as e:
        return False, [str(err) for err in e.errors()]


# input sources and handler

# base input source
class BaseInputSource(ABC):

    @abstractmethod
    def get_frame(self) -> dict[str, Any] | str | None:
        pass


# direct input source for real-time execution
# supports single-frame push() when path is None, or continuous JSONL streaming from a file or '-' (stdin)
class DirectInputSource(BaseInputSource):

    def __init__(
        self,
        path: str | None = None,
        follow: bool = False,
        adapter: PlasmaCoreAdapter | None = None,
        poll_timeout_s: float = 0.2,
        max_buffer: int = 256,
    ) -> None:
        self.path = path
        self.follow = follow
        self.adapter = adapter
        self.poll_timeout_s = poll_timeout_s

        self._stream_mode = path is not None
        self._current_frame: dict[str, Any] | str | None = None
        self._lines: queue.Queue[tuple[str, float]] = queue.Queue(maxsize=max_buffer)
        self._finished = threading.Event()
        self._last_line_time = time.monotonic()

        # time the last returned frame arrived (perf_counter clock)
        self.last_frame_arrival: float = time.perf_counter()

        if self._stream_mode:
            self._reader_thread = threading.Thread(target=self._reader_worker, daemon=True)
            self._reader_thread.start()
        else:
            self._finished.set()

    # pushes a single frame directly in memory (only when path is None)
    def push(self, frame: dict[str, Any] | str | FrameInput) -> None:
        if self._stream_mode:
            raise RuntimeError("push() is only supported when DirectInputSource is created without a path.")
        if isinstance(frame, FrameInput):
            self._current_frame = frame.model_dump(exclude_none=True, by_alias=True)
        else:
            self._current_frame = frame

    # background thread that reads complete JSONL lines as soon as they are written
    def _reader_worker(self) -> None:
        stream = None
        try:
            stream = sys.stdin if self.path == "-" else open(self.path, "r", encoding="utf-8")
            pending = ""
            while True:
                chunk = stream.readline()
                if not chunk:
                    if self.follow and self.path != "-":
                        time.sleep(0.02)
                        continue
                    break
                pending += chunk
                if not pending.endswith("\n"):
                    continue  # line still being written
                line, pending = pending.strip(), ""
                if not line:
                    continue
                self._last_line_time = time.monotonic()
                if self._lines.full():
                    try:
                        self._lines.get_nowait()
                        logger.warning("Buffer cheio, frame mais antigo descartado.")
                    except queue.Empty:
                        pass
                self._lines.put((line, time.perf_counter()))
        except Exception as e:
            logger.error("Falha na leitura da fonte JSONL: %s", e)
        finally:
            if stream is not None and stream is not sys.stdin:
                stream.close()
            self._finished.set()

    # returns the next frame (from push buffer or JSONL stream), or None if unavailable / invalid
    def get_frame(self) -> dict[str, Any] | str | None:
        if not self._stream_mode:
            frame = self._current_frame
            self._current_frame = None
            if frame is not None:
                self.last_frame_arrival = time.perf_counter()
            return frame

        try:
            line, arrival = self._lines.get(timeout=self.poll_timeout_s)
        except queue.Empty:
            return None
        self.last_frame_arrival = arrival
        try:
            data = json.loads(line)
            return data if self.adapter is None else self.adapter.convert(data)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.error("Linha JSONL inválida, descartada: %s", e)
            return None

    # returns and clears the ocr texts of the last converted frame
    def take_ocr_texts(self) -> list[dict[str, Any]]:
        if self.adapter is None:
            return []
        texts = self.adapter.last_ocr_texts
        self.adapter.last_ocr_texts = []
        return texts

    # age of the detection result in the last converted frame, as reported by plasma core
    def last_capture_age_ms(self) -> float | None:
        return None if self.adapter is None else self.adapter.last_capture_age_ms

    # true once if the source service restarted since the last call
    def consume_restart(self) -> bool:
        return False if self.adapter is None else self.adapter.consume_restart()

    # seconds since the last line was received
    def seconds_since_last_line(self) -> float:
        return time.monotonic() - self._last_line_time

    # true when the source ended and every buffered line was consumed
    def is_finished(self) -> bool:
        return self._finished.is_set() and self._lines.empty()


# stream input source wrapping an iterable
class StreamInputSource(BaseInputSource):

    def __init__(self, stream: Sequence[Any] | Iterator[Any]) -> None:
        self._iterator = iter(stream)

    def get_frame(self) -> dict[str, Any] | str | None:
        try:
            return next(self._iterator)
        except StopIteration:
            return None


# plasma core compatibility mode
# converts the plasma core JSONL contract (one payload per frame) into the internal FrameInput contract

# frame size of the plasma core network input (not sent in the payload)
PLASMA_FRAME_WIDTH: int = 768
PLASMA_FRAME_HEIGHT: int = 384

# horizontal field of view of the camera, used to convert bbox center into azimuth (assumed value)
PLASMA_HFOV_DEG: float = 69.0

# walking corridor limits as a fraction of the frame width (plasma core contract, section 6)
PLASMA_CORRIDOR_MIN: float = 0.30
PLASMA_CORRIDOR_MAX: float = 0.70

# objects inside the corridor and closer than this are considered to block the path
PLASMA_BLOCKING_DISTANCE_M: float = 2.0

# time window used to estimate approach speed and lateral movement per track
PLASMA_HISTORY_WINDOW_S: float = 1.0
PLASMA_MIN_HISTORY_S: float = 0.3
PLASMA_MIN_APPROACH_SPEED: float = 0.3   # m/s
PLASMA_LATERAL_SHIFT: float = 0.05       # fraction of the frame width
PLASMA_SPEED_EMA_ALPHA: float = 0.4      # exponential smoothing factor for approach speed

# no line for longer than this is a pipeline failure, not an empty scene
PLASMA_STALL_TIMEOUT_S: float = 2.0

# a timestamp going back by more than this means the plasma core service restarted (track ids restart too)
PLASMA_RESTART_BACKJUMP_S: float = 1.0

# ranges of the plasma core classes (contract, section 6), used instead of the default 10 m / 20 m limits
PLASMA_MAX_DISTANCE_STATIC_M: float = 6.0
PLASMA_MAX_DISTANCE_DYNAMIC_M: float = 12.0

# boxes of the same class overlapping more than this are the same object seen twice (e.g. car and truck)
PLASMA_DUPLICATE_IOU: float = 0.5

# classes that can change trajectory by themselves
PLASMA_DYNAMIC_CLASSES: set[str] = {"person", "vehicle", "car", "truck", "bus", "motorcycle", "bicycle"}


# adapter from the plasma core payload to the FrameInput contract
class PlasmaCoreAdapter:

    def __init__(
        self,
        frame_width: int = PLASMA_FRAME_WIDTH,
        frame_height: int = PLASMA_FRAME_HEIGHT,
        hfov_deg: float = PLASMA_HFOV_DEG,
        history_window_s: float = PLASMA_HISTORY_WINDOW_S,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.hfov_deg = hfov_deg
        self.history_window_s = history_window_s

        # per track samples of (timestamp, distance, x_center)
        self._track_history: dict[int, deque[tuple[float, float | None, float]]] = {}
        # per track smoothed approach speed (m/s)
        self._track_speed_ema: dict[int, float] = {}

        # ocr texts found in the last converted payload
        self.last_ocr_texts: list[dict[str, Any]] = []

        # age of the detection result when the host received it (None outside the device)
        self.last_capture_age_ms: float | None = None

        # restart detection: timestamp of the last payload and pending restart flag
        self._last_timestamp: float | None = None
        self._restart_detected = False

    # clears the per track history
    def reset(self) -> None:
        self._track_history.clear()
        self._track_speed_ema.clear()
        self.last_ocr_texts = []
        self.last_capture_age_ms = None
        self._last_timestamp = None
        self._restart_detected = False

    # returns true once if the plasma core service restarted since the last call
    def consume_restart(self) -> bool:
        restarted = self._restart_detected
        self._restart_detected = False
        return restarted

    # intersection over union of two [x1, y1, x2, y2] boxes
    def compute_iou(self, box_a: list[int], box_b: list[int]) -> float:
        ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
        ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    # removes objects of the same class that overlap, keeping the most confident one
    def remove_duplicates(self, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(
            objects,
            key=lambda o: (o.get("confidence", 0.0), o.get("risk", 0)),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for obj in ordered:
            is_duplicate = any(
                other.get("class_name") == obj.get("class_name")
                and self.compute_iou(other["bbox_xyxy"], obj["bbox_xyxy"]) >= PLASMA_DUPLICATE_IOU
                for other in kept
            )
            if not is_duplicate:
                kept.append(obj)
        return kept

    # converts [x1, y1, x2, y2] in pixels to normalized [x_center, y_center, width, height]
    def bbox_to_normalized(self, bbox: list[int]) -> list[float]:
        x1, y1, x2, y2 = bbox
        w, h = float(self.frame_width), float(self.frame_height)
        values = [(x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h, (x2 - x1) / w, (y2 - y1) / h]
        return [round(max(0.0, min(1.0, v)), 4) for v in values]

    # converts the horizontal bbox center into degrees (negative is left, positive is right)
    def compute_azimuth(self, x_center: float) -> float:
        half_tan = math.tan(math.radians(self.hfov_deg) / 2.0)
        return round(math.degrees(math.atan((2.0 * x_center - 1.0) * half_tan)), 1)

    # plasma core risk (0 to 5) into the 3 level scale used by the pipeline
    def risk_to_level(self, risk: int) -> str:
        if risk >= 4:
            return "high"
        if risk >= 2:
            return "medium"
        return "low"

    # estimates filtered movement state and approach speed (m/s) from the recent samples of a track
    def update_motion(
        self,
        track_id: int,
        timestamp: float,
        distance: float | None,
        x_center: float,
    ) -> tuple[str | None, float | None]:
        history = self._track_history.setdefault(track_id, deque())
        history.append((timestamp, distance, x_center))
        while history and timestamp - history[0][0] > self.history_window_s:
            history.popleft()

        t0, _, x0 = history[0]
        dt = timestamp - t0
        if dt < PLASMA_MIN_HISTORY_S:
            return None, None

        # linear regression (least squares) over valid distance samples in the window
        valid_pts = [(t - t0, d) for t, d, _ in history if d is not None]
        raw_speed: float | None = None
        if len(valid_pts) >= 2 and (valid_pts[-1][0] - valid_pts[0][0]) >= PLASMA_MIN_HISTORY_S:
            n = len(valid_pts)
            mean_t = sum(t for t, _ in valid_pts) / n
            mean_d = sum(d for _, d in valid_pts) / n
            var_t = sum((t - mean_t) ** 2 for t, _ in valid_pts)
            if var_t > 0.0:
                cov_td = sum((t - mean_t) * (d - mean_d) for t, d in valid_pts)
                raw_speed = -(cov_td / var_t)

        speed: float | None = None
        if raw_speed is not None:
            prev = self._track_speed_ema.get(track_id)
            speed = raw_speed if prev is None else (
                PLASMA_SPEED_EMA_ALPHA * raw_speed + (1.0 - PLASMA_SPEED_EMA_ALPHA) * prev
            )
            self._track_speed_ema[track_id] = speed
        elif not valid_pts:
            self._track_speed_ema.pop(track_id, None)

        if speed is not None and speed >= PLASMA_MIN_APPROACH_SPEED:
            return "approaching", round(speed, 2)
        if speed is not None and speed <= -PLASMA_MIN_APPROACH_SPEED:
            return "moving_away", round(speed, 2)
        if abs(x_center - x0) >= PLASMA_LATERAL_SHIFT:
            return "lateral_movement", None if speed is None else round(speed, 2)
        return "stationary", None if speed is None else round(speed, 2)

    # spatial relation with the walking corridor
    def compute_spatial_relation(self, x_center: float, distance: float | None) -> str:
        if x_center < PLASMA_CORRIDOR_MIN:
            return "left"
        if x_center > PLASMA_CORRIDOR_MAX:
            return "right"
        if distance is not None and distance <= PLASMA_BLOCKING_DISTANCE_M:
            return "blocking_path"
        return "ahead"

    # converts a single plasma core object, returns None if it should not enter the pipeline
    def convert_object(self, obj: dict[str, Any], timestamp: float) -> dict[str, Any] | None:
        track_id = obj.get("track_id")
        if track_id is None or track_id < 0:
            track_id = None  # -1 means no track, the validator drops detections without track_id

        # car, truck and bus stay as vehicle: the subclass is not reliable enough to be spoken
        class_name = obj.get("class_name", "unknown")
        distance = obj.get("distance_m")
        bbox_norm = self.bbox_to_normalized(obj["bbox_xyxy"])
        x_center = bbox_norm[0]

        movement: dict[str, Any] = {}
        if track_id is not None:
            state, speed = self.update_motion(track_id, timestamp, distance, x_center)
            if state is not None:
                movement["movement_state"] = state
            if speed is not None:
                movement["approach_delta"] = speed

        spatial: dict[str, Any] = {
            "bbox_normalized": bbox_norm,
            "azimuth_deg": self.compute_azimuth(x_center),
        }
        if distance is not None:
            spatial["estimated_distance"] = distance

        semantic: dict[str, Any] = {
            "risk_level": self.risk_to_level(obj.get("risk", 0)),
            "spatial_relation": self.compute_spatial_relation(x_center, distance),
        }
        if "vehicle_on_crosswalk" in obj.get("infractions", []):
            semantic["surface_relation"] = "on_crosswalk"

        category = "dynamic" if class_name in PLASMA_DYNAMIC_CLASSES else "static"

        return {
            "track_id": track_id,
            "classification": {
                "class": class_name,
                "confidence": obj.get("confidence", 0.0),
                "category": category,
            },
            "spatial_metrics": spatial,
            "movement": movement,
            "semantic_relations": semantic,
        }

    # converts a full plasma core payload into the FrameInput dictionary format
    def convert(self, payload: dict[str, Any]) -> dict[str, Any]:
        timestamp = float(payload.get("timestamp_unix", 0.0))
        objects = payload.get("objects", [])

        # a timestamp going back means the service restarted, so old track ids are meaningless
        if self._last_timestamp is not None and timestamp < self._last_timestamp - PLASMA_RESTART_BACKJUMP_S:
            self._track_history.clear()
            self._track_speed_ema.clear()
            self._restart_detected = True
            logger.warning("Reinício do Plasma Core detetado (timestamp recuou).")
        self._last_timestamp = timestamp

        capture_age = (payload.get("metrics") or {}).get("capture_age_ms")
        self.last_capture_age_ms = float(capture_age) if capture_age is not None else None

        detections: list[dict[str, Any]] = []
        ocr_texts: list[dict[str, Any]] = []
        max_risk = 0
        hazard = None

        # only tracks confirmed by plasma core enter the pipeline
        confirmed = [obj for obj in objects if obj.get("confirmed", False)]

        for obj in confirmed:
            text = obj.get("text")
            if text and text.strip():
                ocr_texts.append({"track_id": obj.get("track_id"), "text": text.strip(), "risk": obj.get("risk", 0)})

        # risk 0 means beyond the class range, not worth a warning
        candidates = self.remove_duplicates([obj for obj in confirmed if obj.get("risk", 0) > 0])

        for obj in candidates:
            risk = obj.get("risk", 0)
            det = self.convert_object(obj, timestamp)
            if det is None:
                continue
            detections.append(det)
            max_risk = max(max_risk, risk)
            if hazard is None and obj.get("infractions"):
                hazard = obj["infractions"][0]

        # forget tracks that left the scene
        for tid in list(self._track_history.keys()):
            history = self._track_history[tid]
            if not history or timestamp - history[-1][0] > self.history_window_s:
                del self._track_history[tid]
                self._track_speed_ema.pop(tid, None)

        self.last_ocr_texts = ocr_texts

        global_context: dict[str, Any] = {"overall_risk_level": round(max_risk / 5.0, 2)}
        if hazard is not None:
            global_context["main_hazard"] = hazard

        return {
            "metadata": {"timestamp": timestamp, "source": "plasma_core"},
            "global_context": global_context,
            "detections": detections,
        }


# direct input source configured with the plasma core adapter
class PlasmaCoreInputSource(DirectInputSource):

    def __init__(
        self,
        path: str | None = "-",
        follow: bool = False,
        adapter: PlasmaCoreAdapter | None = None,
        poll_timeout_s: float = 0.2,
        max_buffer: int = 256,
    ) -> None:
        super().__init__(
            path="-" if path is None else path,
            follow=follow,
            adapter=adapter or PlasmaCoreAdapter(),
            poll_timeout_s=poll_timeout_s,
            max_buffer=max_buffer,
        )


# input handler for receiving and normalizing frames
class InputHandler:

    def __init__(self, source: BaseInputSource | None = None) -> None:
        self.source = source or DirectInputSource()

    def set_source(self, source: BaseInputSource) -> None:
        self.source = source

    # ingests, validates, and normalizes an incoming payload
    def ingest(self, raw_data: dict[str, Any] | str | FrameInput) -> dict[str, Any] | None:
        try:
            return normalize_payload(raw_data)
        except (ValidationError, TypeError) as e:
            logger.error("Falha na validação do frame. Frame descartado: %s", e)
            return None

    # fetches next frame from source
    def fetch_next(self) -> dict[str, Any] | None:
        raw_frame = self.source.get_frame()
        if raw_frame is None:
            return None
        return self.ingest(raw_frame)


# test
if __name__ == "__main__":
    import json

    sample_json = '''{
      "metadata": {"timestamp": 1714567890, "unknown_camera_type": "infra_red"},
      "global_context": {
        "scene_type": "urban_intersection",
        "surface": "crosswalk",
        "main_hazard": "approaching_vehicle",
        "overall_risk_level": 0.85
      },
      "detections": [
        {
          "track_id": 14,
          "classification": {"class": "car", "confidence": "0.92", "category": "dynamic"},
          "spatial_metrics": {"bbox_normalized": [0.45, 0.55, 0.30, 0.40], "estimated_distance": 4.0, "azimuth_deg": -15.0},
          "movement": {"movement_state": "approaching", "approach_delta": 0.05},
          "semantic_relations": {"risk_level": "high", "spatial_relation": "blocking_path", "surface_relation": "on_crosswalk"}
        }
      ]
    }'''

    parsed = parse_frame_input(sample_json)
    valid, errs = validate_frame(parsed)
    print("Input Module Test")
    print(f"Validation successful: {valid} (Errors: {errs})")
    print(f"Parsed Frame - Detections: {len(parsed.detections)}")
    det0 = parsed.detections[0]
    print(f"Detection 0: class={det0.classification.object_class}, dist={det0.spatial_metrics.estimated_distance}m")

    handler = InputHandler()
    handler.source = DirectInputSource()
    handler.source.push(sample_json)

    resultado_final = handler.fetch_next()
    print("Normalized output payload:")
    print(json.dumps(resultado_final, indent=2))
