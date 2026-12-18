import json
import math
import logging
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ValidationPrioritization")


# parameters

# detections with confidence lower than this are discarded
CONFIDENCE_THRESHOLD: float = 0.60

# number of detections kept after prioritization
TOP_N_DETECTIONS: int = 3

# maximum consecutive frames an object can be missing before being evicted (tolerance to occlusions)
MAX_MISSED_FRAMES: int = 3

# objects beyond these distances are ignored
MAX_DISTANCE_STATIC: float = 10.0   # meters — static objects
MAX_DISTANCE_DYNAMIC: float = 20.0  # meters — dynamic objects

# azimuth threshold for objects considered in the direct path
AZIMUTH_DIRECT_PATH: float = 30.0

# risk level weights used in the priority score calculation
RISK_LEVEL_WEIGHTS: dict[str, float] = {
    "high":   1.0,
    "medium": 0.6,
    "low":    0.2,
}


# utils

# safe nested dict access with a default fallback
def get_nested_value(obj: dict, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if not isinstance(obj, dict):
            return default
        obj = obj.get(key, default)
        if obj is None:
            return default
    return obj

# calc ttc in seconds
def compute_ttc(distance: float, approach_delta: float | None) -> float | None:
    if approach_delta is None or approach_delta <= 0.0:
        return None
    if distance <= 0.0:
        return 0.0
    return distance / approach_delta

# convert ttc into urgency score
def ttc_score(ttc: float | None) -> float:
    if ttc is None:
        return 0.0
    TTC_CRITICAL = 2.0
    TTC_SAFE = 15.0
    if ttc <= TTC_CRITICAL:
        return 1.0
    if ttc >= TTC_SAFE:
        return 0.0
    return (TTC_SAFE - ttc) / (TTC_SAFE - TTC_CRITICAL)

# converts metric distance into proximity score
def distance_score(distance: float, max_dist: float) -> float:
    if distance <= 0.0:
        return 1.0
    score = 1.0 - (distance / max_dist)
    return max(0.0, min(1.0, score))

# converts azimuth degrees into centrality score
def azimuth_score(azimuth_deg: float) -> float:
    abs_az = abs(azimuth_deg)
    if abs_az >= 90.0:
        return 0.0
    return 1.0 - (abs_az / 90.0)


# validation stage — unreliable detections are removed

class DetectionValidator:

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        max_distance_static: float = MAX_DISTANCE_STATIC,
        max_distance_dynamic: float = MAX_DISTANCE_DYNAMIC,
        min_persistence_frames: int = 2,
        max_missed_frames: int = MAX_MISSED_FRAMES,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.max_distance_static = max_distance_static
        self.max_distance_dynamic = max_distance_dynamic
        self.min_persistence_frames = min_persistence_frames
        self.max_missed_frames = max_missed_frames
        self.track_history: dict[int, int] = {}
        self.missed_frames: dict[int, int] = {}

    # clears tracking history and missed frames between scenarios
    def reset(self) -> None:
        self.track_history.clear()
        self.missed_frames.clear()
        logger.info("Tracking history and missed frames reset.")

    def validate(self, payload: dict) -> list[dict]:

        raw_detections: list[dict] = payload.get("detections", [])
        valid: list[dict] = []

        # track IDs present in current frame
        current_ids = {
            det.get("track_id")
            for det in raw_detections
            if det.get("track_id") is not None
        }

        # increment history and reset absence counter for present objects
        for tid in current_ids:
            self.track_history[tid] = self.track_history.get(tid, 0) + 1
            self.missed_frames[tid] = 0

        # increment absence counter for missing objects and evict if TTL exceeded
        for tid in list(self.track_history.keys()):
            if tid not in current_ids:
                self.missed_frames[tid] = self.missed_frames.get(tid, 0) + 1
                if self.missed_frames[tid] > self.max_missed_frames:
                    self.track_history.pop(tid, None)
                    self.missed_frames.pop(tid, None)
                    logger.debug("Track ID %s expired (missed > %d frames).", tid, self.max_missed_frames)

        for det in raw_detections:
            track_id = det.get("track_id")
            obj_class = get_nested_value(det, "classification", "class", default="unknown")
            confidence = get_nested_value(det, "classification", "confidence", default=0.0)
            category = get_nested_value(det, "classification", "category", default="")
            distance = get_nested_value(det, "spatial_metrics", "estimated_distance", default=math.inf)

            # verify presence of track id
            if track_id is None:
                logger.info(
                    "Detection '%s' dropped: missing track_id (single-frame noise).",
                    obj_class,
                )
                continue

            # verify temporal consistency
            seen_count = self.track_history.get(track_id, 0)
            if seen_count < self.min_persistence_frames:
                logger.info(
                    "Detection '%s' (track=%s) dropped: not persistent (appeared in %d frame(s), min: %d).",
                    obj_class, track_id, seen_count, self.min_persistence_frames,
                )
                continue

            # verify confidence score
            if confidence < self.confidence_threshold:
                logger.info(
                    "Detection '%s' (track=%s) dropped: confidence %.2f < threshold %.2f.",
                    obj_class, track_id, confidence, self.confidence_threshold,
                )
                continue

            # verify maximum distance
            is_dynamic = "dynamic" in category.lower()
            max_dist = self.max_distance_dynamic if is_dynamic else self.max_distance_static

            # detections without distance (unknown) skip this check
            if distance != math.inf and distance > max_dist:
                logger.info(
                    "Detection '%s' (track=%s) dropped: distance %.1f m > maximum %.1f m for category '%s'.",
                    obj_class, track_id, distance, max_dist, category,
                )
                continue

            valid.append(det)
            logger.debug("Detection '%s' (track=%s) passed validation.", obj_class, track_id)

        logger.info(
            "Validation complete: %d/%d detections passed.",
            len(valid), len(raw_detections),
        )
        return valid


# prioritization stage
# the calculated scores are multiplied by the respective weights

class DetectionPrioritizer:

    def __init__(
        self,
        w_risk: float = 0.35,
        w_ttc: float = 0.35,
        w_dist: float = 0.20,
        w_az: float = 0.10,
        top_n: int = TOP_N_DETECTIONS,
        max_distance_static: float = MAX_DISTANCE_STATIC,
        max_distance_dynamic: float = MAX_DISTANCE_DYNAMIC,
    ) -> None:
        self.w_risk = w_risk
        self.w_ttc = w_ttc
        self.w_dist = w_dist
        self.w_az = w_az
        self.top_n = top_n
        self.max_distance_static = max_distance_static
        self.max_distance_dynamic = max_distance_dynamic

    # computes a weighted composite score for a single detection
    def compute_score(self, det: dict, adjusted_risk_plasma_core: bool = False) -> float:
        category = get_nested_value(det, "classification", "category", default="")
        risk_label = get_nested_value(det, "semantic_relations", "risk_level", default="low")
        distance = get_nested_value(det, "spatial_metrics", "estimated_distance", default=math.inf)
        azimuth = get_nested_value(det, "spatial_metrics", "azimuth_deg", default=90.0)
        approach_delta = get_nested_value(det, "movement", "approach_delta", default=None)

        is_dynamic = "dynamic" in category.lower()
        max_dist = self.max_distance_dynamic if is_dynamic else self.max_distance_static

        risk_w = RISK_LEVEL_WEIGHTS.get(risk_label, 0.0)
        ttc = compute_ttc(distance, approach_delta)
        ttc_s = ttc_score(ttc)
        dist_s = distance_score(distance, max_dist)
        az_s = azimuth_score(azimuth)

        # plasma core risk already includes distance and corridor, so w_dist and w_az are absorbed into w_risk
        if adjusted_risk_plasma_core:
            w_risk = self.w_risk + self.w_dist + self.w_az
            w_ttc = self.w_ttc
            w_dist = 0.0
            w_az = 0.0
        else:
            w_risk, w_ttc, w_dist, w_az = self.w_risk, self.w_ttc, self.w_dist, self.w_az

        score = (
            w_risk * risk_w
            + w_ttc  * ttc_s
            + w_dist * dist_s
            + w_az   * az_s
        )

        logger.debug(
            "Detection score '%s': risk=%.2f | ttc=%.2f (TTC=%s s) | dist=%.2f | az=%.2f → total=%.4f",
            get_nested_value(det, "classification", "class", default="?"),
            risk_w, ttc_s,
            f"{ttc:.1f}" if ttc is not None else "N/A",
            dist_s, az_s, score,
        )
        return score

    # sorts the detection list by score and truncates to top-N
    def prioritize(
        self,
        valid_detections: list[dict],
        adjusted_risk_plasma_core: bool = False,
    ) -> list[dict]:

        if not valid_detections:
            logger.info("No valid detections to prioritize.")
            return []

        scored = []
        for det in valid_detections:
            score = self.compute_score(
                det,
                adjusted_risk_plasma_core=adjusted_risk_plasma_core,
            )

            enriched = dict(det)
            enriched["_priority_score"] = round(score, 4)
            scored.append(enriched)

        # sort by descending score
        scored.sort(key=lambda d: d["_priority_score"], reverse=True)

        # truncate to top-N
        top = scored[: self.top_n]

        logger.info(
            "Prioritization complete: %d detections retained (out of %d valid, top-%d).",
            len(top), len(valid_detections), self.top_n,
        )
        for i, d in enumerate(top, start=1):
            logger.info(
                "  #%d → class='%s' | score=%.4f | risk='%s' | dist=%.1f m",
                i,
                get_nested_value(d, "classification", "class", default="?"),
                d["_priority_score"],
                get_nested_value(d, "semantic_relations", "risk_level", default="?"),
                get_nested_value(d, "spatial_metrics", "estimated_distance", default=-1.0),
            )

        return top


# pipeline — chains validation and prioritization into a single process call

class ValidationPrioritizationPipeline:

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        top_n: int = TOP_N_DETECTIONS,
        max_distance_static: float = MAX_DISTANCE_STATIC,
        max_distance_dynamic: float = MAX_DISTANCE_DYNAMIC,
        min_persistence_frames: int = 2,
        max_missed_frames: int = MAX_MISSED_FRAMES,
    ) -> None:
        self.validator = DetectionValidator(
            confidence_threshold=confidence_threshold,
            max_distance_static=max_distance_static,
            max_distance_dynamic=max_distance_dynamic,
            min_persistence_frames=min_persistence_frames,
            max_missed_frames=max_missed_frames,
        )
        self.prioritizer = DetectionPrioritizer(
            top_n=top_n,
            max_distance_static=max_distance_static,
            max_distance_dynamic=max_distance_dynamic,
        )

    # delegates reset to validator (clears track history between scenarios)
    def reset(self) -> None:
        self.validator.reset()

    def process(self, raw_payload: dict) -> dict:

        logger.info("=== Starting Validation and Prioritization pipeline ===")
        logger.info(
            "Received payload: %d raw detections.",
            len(raw_payload.get("detections", [])),
        )

        # step 1 — validation
        valid_detections = self.validator.validate(raw_payload)

        # step 2 — prioritization
        source = get_nested_value(raw_payload, "metadata", "source", default="")
        prioritized_detections = self.prioritizer.prioritize(
            valid_detections,
            adjusted_risk_plasma_core=(source == "plasma_core"),
        )

        # assemble the output payload preserving metadata and global_context
        output_payload = {
            "metadata": raw_payload.get("metadata", {}),
            "global_context": raw_payload.get("global_context", {}),
            "detections": prioritized_detections,
        }

        logger.info(
            "=== Pipeline complete: %d detection(s) in final payload ===",
            len(prioritized_detections),
        )
        return output_payload


if __name__ == "__main__":
    import os
    import sys

    # Add parent dir to sys.path to allow running directly from modules folder
    parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from run_simulations import loadScenarios

    dataset_path = os.path.join(parent_dir, "scene_dataset.json")
    scenarios = loadScenarios(dataset_path if os.path.exists(dataset_path) else "scene_dataset.json")
    pipeline = ValidationPrioritizationPipeline()

    for sc in scenarios:
        pipeline.reset()
        logger.info("=== Scenario: %s ===", sc["name"])
        for frame in sc["frames"]:
            out = pipeline.process(frame)
            logger.info("Output detections: %d", len(out["detections"]))

