from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

# allow running this script from either the repo root or inside test/
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main import FeedbackPipeline, OcrAnnouncer, run_stream
from modules.input import (
    DirectInputSource,
    PLASMA_MAX_DISTANCE_DYNAMIC_M,
    PLASMA_MAX_DISTANCE_STATIC_M,
    PLASMA_STALL_TIMEOUT_S,
    PlasmaCoreAdapter,
    PlasmaCoreInputSource,
)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
NORMAL_SAMPLE = os.path.join(TEST_DIR, "normal_sample.jsonl")
PLASMA_SAMPLE = os.path.join(TEST_DIR, "plasma_sample.jsonl")


# lightweight mock processor used when --live is not passed (no Ollama required)
class MockSLMProcessor:

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def process_stream(
        self,
        prioritized_payload: dict,
        tts: Any = None,
        wait_for_tts: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        dets = prioritized_payload.get("detections", [])
        classes = [d.get("classification", {}).get("class", "unknown") for d in dets]
        risks = [d.get("semantic_relations", {}).get("risk_level", "low") for d in dets]
        dominant = "high" if "high" in risks else ("medium" if "medium" in risks else ("low" if risks else "default"))

        warning = f"[MOCK] Detections: {', '.join(classes)}" if classes else "[MOCK] Path clear."
        self.calls.append({"payload": prioritized_payload, "warning": warning, "risk": dominant})

        if tts is not None:
            tts.process_text_stream(warning, risk_level=dominant)
            if wait_for_tts:
                tts.wait_until_done(timeout=4.0)

        metrics = {
            "ttft_ms": 1.0,
            "ttfa_ms": 0.0,
            "slm_latency_ms": 2.0,
            "tts_latency_ms": 0.0,
            "audio_duration_s": 0.0,
            "latency_ms": 2.0,
            "dominant_risk": dominant,
        }
        return warning, metrics


# builds a pipeline using either the real Ollama SLM (--live) or the offline mock
def build_pipeline(live: bool, use_tts: bool, **kwargs: Any) -> FeedbackPipeline:
    if live:
        return FeedbackPipeline(use_tts=use_tts, **kwargs)

    # bypass Ollama connection check by replacing processor after init
    os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")
    os.environ.setdefault("OLLAMA_MODEL", "mock")
    pipeline = FeedbackPipeline(use_tts=use_tts, **kwargs)
    pipeline.processor = MockSLMProcessor()  # type: ignore[assignment]
    return pipeline


# tests the generic continuous stream mode (--stream) using the internal JSONL contract
def test_normal_stream(live: bool = False, use_tts: bool = False) -> None:
    print("\n" + "=" * 60)
    print(" TEST 1: Normal Stream Mode (DirectInputSource + run_stream)")
    print("=" * 60)

    pipeline = build_pipeline(live=live, use_tts=use_tts)
    source = DirectInputSource(path=NORMAL_SAMPLE, follow=False)

    try:
        run_stream(pipeline, source, label="StreamTest")
    finally:
        pipeline.shutdown()

    if not live:
        calls = pipeline.processor.calls  # type: ignore[attr-defined]
        assert len(calls) >= 1, "Expected at least one SLM announcement in normal stream mode."
        # low-confidence cone (0.40 < 0.60) must never pass validation
        for call in calls:
            classes = [d["classification"]["class"] for d in call["payload"]["detections"]]
            assert "cone" not in classes, f"Low-confidence cone should have been filtered: {classes}"
        print(f"PASSED normal stream test ({len(calls)} announcement(s) generated).")
    else:
        print("COMPLETED live normal stream test.")


# tests PlasmaCoreAdapter rules directly (deduplication, filtering, motion, null distance, OCR)
def test_plasma_adapter_rules() -> None:
    print("\n" + "=" * 60)
    print(" TEST 2: PlasmaCoreAdapter & OcrAnnouncer Unit Checks")
    print("=" * 60)

    source = PlasmaCoreInputSource(path=PLASMA_SAMPLE, follow=False)
    ocr = OcrAnnouncer(min_repeats=2, cooldown_s=10.0)
    frames: list[dict[str, Any]] = []
    spoken_ocr: list[str] = []

    while True:
        frame = source.get_frame()
        if frame is None:
            if source.is_finished():
                break
            continue
        frames.append(frame)
        spoken_ocr.extend(ocr.select(source.take_ocr_texts(), now=time.monotonic(), suppress=False))

    assert len(frames) == 6, f"Expected 6 frames from plasma_sample.jsonl, got {len(frames)}"

    # frame 0: confirmed person (id=1) kept; unconfirmed (id=2) and risk=0 (id=3) dropped; track_id=-1 converted to None
    f0_ids = [d["track_id"] for d in frames[0]["detections"]]
    assert 1 in f0_ids, f"Confirmed person (track 1) missing: {f0_ids}"
    assert 2 not in f0_ids, f"Unconfirmed bicycle (track 2) should be dropped: {f0_ids}"
    assert 3 not in f0_ids, f"risk=0 door (track 3) should be dropped: {f0_ids}"
    assert None in f0_ids, f"track_id=-1 should be converted to None for validator to drop: {f0_ids}"

    # frame 1: overlapping car (id=7, conf=0.61) and truck (id=8, conf=0.45) deduplicated to a single 'vehicle'
    f1_vehicles = [d for d in frames[1]["detections"] if d["classification"]["class"] == "vehicle"]
    assert len(f1_vehicles) == 1, f"Expected 1 deduplicated vehicle, got {len(f1_vehicles)}"
    assert f1_vehicles[0]["track_id"] == 7, "Most confident vehicle (track 7) should be kept."
    assert f1_vehicles[0]["semantic_relations"].get("surface_relation") == "on_crosswalk"

    # frame 2: track 7 approaching (5.9 m -> 4.2 m over 0.5 s) and stairs (id=9) with null distance
    f2_by_id = {d["track_id"]: d for d in frames[2]["detections"]}
    assert f2_by_id[7]["movement"].get("movement_state") == "approaching"
    assert f2_by_id[7]["movement"].get("approach_delta", 0.0) > 0.0
    assert "estimated_distance" not in f2_by_id[9]["spatial_metrics"], "Null distance should be omitted, not 0.0."

    # frames 3 & 4: stable OCR text 'EXIT' spoken once after 2 consecutive frames
    assert spoken_ocr == ["EXIT"], f"Expected OCR ['EXIT'], got {spoken_ocr}"

    # frame 5: empty heartbeat
    assert frames[5]["detections"] == [], "Heartbeat frame should produce empty detections."

    print("PASSED PlasmaCoreAdapter & OcrAnnouncer unit checks.")


# tests the full Plasma Core compatibility mode (--plasma) via run_stream
def test_plasma_stream(live: bool = False, use_tts: bool = False) -> None:
    print("\n" + "=" * 60)
    print(" TEST 3: Plasma Core Stream Mode (PlasmaCoreInputSource + run_stream)")
    print("=" * 60)

    pipeline = build_pipeline(
        live=live,
        use_tts=use_tts,
        confidence_threshold=0.0,
        min_persistence_frames=1,
        max_distance_static=PLASMA_MAX_DISTANCE_STATIC_M,
        max_distance_dynamic=PLASMA_MAX_DISTANCE_DYNAMIC_M,
    )
    source = PlasmaCoreInputSource(
        path=PLASMA_SAMPLE,
        follow=False,
        adapter=PlasmaCoreAdapter(),
    )

    spoken_direct: list[tuple[str, str]] = []
    original_speak = pipeline.speak

    def track_speak(text: str, risk_level: str = "low") -> None:
        spoken_direct.append((text, risk_level))
        original_speak(text, risk_level=risk_level)

    pipeline.speak = track_speak  # type: ignore[method-assign]

    try:
        run_stream(pipeline, source, stall_timeout_s=PLASMA_STALL_TIMEOUT_S, label="PlasmaTest")
    finally:
        pipeline.shutdown()

    if not live:
        calls = pipeline.processor.calls  # type: ignore[attr-defined]
        assert len(calls) >= 1, "Expected at least one SLM announcement in Plasma Core mode."
        # ensure track_id=None (originally -1) was dropped by DetectionValidator
        for call in calls:
            for det in call["payload"]["detections"]:
                assert det.get("track_id") is not None, "Untracked detection should have been dropped."
        print(f"PASSED Plasma Core stream test ({len(calls)} SLM announcement(s), {len(spoken_direct)} direct OCR/system speech).")
    else:
        print(f"COMPLETED live Plasma Core stream test ({len(spoken_direct)} direct OCR/system speech).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test normal --stream and --plasma compatibility modes")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the real Ollama server instead of the offline mock SLM",
    )
    parser.add_argument(
        "--tts",
        action="store_true",
        help="Enable Piper TTS audio synthesis during tests",
    )
    args = parser.parse_args()

    test_normal_stream(live=args.live, use_tts=args.tts)
    test_plasma_adapter_rules()
    test_plasma_stream(live=args.live, use_tts=args.tts)

    print("\nAll stream tests completed successfully.\n")


if __name__ == "__main__":
    main()
