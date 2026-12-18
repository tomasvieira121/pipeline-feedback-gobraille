from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any

from modules.input import (
    DirectInputSource,
    FrameInput,
    InputHandler,
    PLASMA_HFOV_DEG,
    PLASMA_MAX_DISTANCE_DYNAMIC_M,
    PLASMA_MAX_DISTANCE_STATIC_M,
    PLASMA_STALL_TIMEOUT_S,
    PlasmaCoreAdapter,
    PlasmaCoreInputSource,
    normalize_payload,
    validate_frame,
)
from modules.validation_prioritization import (
    MAX_DISTANCE_DYNAMIC,
    MAX_DISTANCE_STATIC,
    ValidationPrioritizationPipeline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FeedbackPipeline")


# Env util

# reads a .env file and injects variables into the environment
def load_env_file(filepath: str = ".env") -> None:
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip().strip("'").strip('"')
                    os.environ.setdefault(k.strip(), val)
        logger.info("Environment variables loaded from: %s", filepath)
    else:
        logger.debug(".env file not found at: %s", filepath)


# sanitizes a string so it can be safely used as a filename
def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)


# pipeline orchestrator

class FeedbackPipeline:

    def __init__(
        self,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
        run_baseline: bool = False,
        use_tts: bool = False,
        confidence_threshold: float = 0.60,
        min_persistence_frames: int = 2,
        max_missed_frames: int = 3,
        top_n: int = 3,
        max_distance_static: float = MAX_DISTANCE_STATIC,
        max_distance_dynamic: float = MAX_DISTANCE_DYNAMIC,
        wait_for_tts: bool = False,
    ) -> None:
        load_env_file()

        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.ollama_model = ollama_model or os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
        self.run_baseline = run_baseline
        self.use_tts = use_tts
        self.confidence_threshold = confidence_threshold
        self.min_persistence_frames = min_persistence_frames
        self.max_missed_frames = max_missed_frames
        self.top_n = top_n
        self.max_distance_static = max_distance_static
        self.max_distance_dynamic = max_distance_dynamic
        self.wait_for_tts = wait_for_tts

        # Initialize validation and prioritization 
        self.validation_pipeline = ValidationPrioritizationPipeline(
            confidence_threshold=self.confidence_threshold,
            min_persistence_frames=self.min_persistence_frames,
            max_missed_frames=self.max_missed_frames,
            top_n=self.top_n,
            max_distance_static=self.max_distance_static,
            max_distance_dynamic=self.max_distance_dynamic,
        )

        # Initialize SLM processor
        try:
            from modules.slm_processing import SLMProcessor
            self.processor = SLMProcessor(host=self.ollama_host, model=self.ollama_model)
        except Exception as e:
            logger.error("Failed to initialize SLMProcessor: %s", e)
            raise

        # Initialize TTS
        self.tts_engine = None
        if self.use_tts:
            try:
                from modules.tts_module import PiperStreamingTTS
                model_file = os.getenv("TTS_MODEL_FILE")
                config_file = os.getenv("TTS_CONFIG_FILE")
                self.tts_engine = PiperStreamingTTS(model_path=model_file, config_path=config_file)
                logger.info("PiperStreamingTTS initialized successfully.")
            except Exception as e:
                logger.warning(
                    "Could not initialize PiperStreamingTTS: %s. Continuing without audio synthesis.",
                    e,
                )
                self.use_tts = False
                self.tts_engine = None

    # clears tracking history and resets state
    def reset(self) -> None:
        self.validation_pipeline.reset()
        if self.tts_engine is not None:
            self.tts_engine.reset_audio_duration()
        gc.collect()

    # normalizes, validates and prioritizes a frame without calling the SLM
    def prepare_payload(
        self, raw_frame: dict[str, Any] | str | FrameInput
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        normalized_frame = normalize_payload(raw_frame)

        if self.run_baseline:
            return normalized_frame, normalized_frame, 0.0

        t_pipeline_start = time.perf_counter()
        prioritized_payload = self.validation_pipeline.process(normalized_frame)
        pipeline_time_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
        return normalized_frame, prioritized_payload, pipeline_time_ms

    # speaks a fixed text, bypassing the SLM
    def speak(self, text: str, risk_level: str = "low") -> None:
        logger.info("Direct speech [%s]: %s", risk_level, text)
        if self.tts_engine is not None:
            self.tts_engine.process_text_stream(text, risk_level=risk_level)

    # processes a single input frame through the pipeline
    def process_frame(self, raw_frame: dict[str, Any] | str | FrameInput) -> dict[str, Any]:
        normalized_frame, payload_to_slm, pipeline_time_ms = self.prepare_payload(raw_frame)
        return self.generate_warning(normalized_frame, payload_to_slm, pipeline_time_ms)

    # runs the SLM and TTS on an already prioritized payload
    def generate_warning(
        self,
        normalized_frame: dict[str, Any],
        payload_to_slm: dict[str, Any],
        pipeline_time_ms: float,
    ) -> dict[str, Any]:
        if self.tts_engine is not None:
            self.tts_engine.reset_audio_duration()

        warning_text = ""
        metrics: dict[str, Any] = {}

        try:
            warning_text, metrics = self.processor.process_stream(
                payload_to_slm,
                tts=self.tts_engine,
                wait_for_tts=self.wait_for_tts,
            )
            metrics["pipeline_processing_time_ms"] = round(pipeline_time_ms, 1)
            metrics["end_to_end_latency_ms"] = round(
                metrics.get("latency_ms", 0.0) + pipeline_time_ms, 1
            )
        except Exception as e:
            logger.error("Error during SLM inference: %s", e)
            warning_text = f"[INFERENCE ERROR: {e}]"
            metrics = {
                "ttft_ms": 0.0,
                "ttfa_ms": 0.0,
                "slm_latency_ms": 0.0,
                "tts_latency_ms": 0.0,
                "audio_duration_s": 0.0,
                "latency_ms": 0.0,
                "pipeline_processing_time_ms": round(pipeline_time_ms, 1),
                "end_to_end_latency_ms": 0.0,
                "error": str(e),
            }

        return {
            "raw_input": normalized_frame,
            "prioritized_payload": payload_to_slm,
            "warning_text": warning_text,
            "metrics": metrics,
        }

    # releases pipeline resources
    def shutdown(self) -> None:
        if self.tts_engine is not None:
            self.tts_engine.shutdown()
            self.tts_engine = None

    def __enter__(self) -> FeedbackPipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()


# continuous stream orchestration (shared by --stream and --plasma)

RISK_RANK: dict[str, int] = {"low": 1, "medium": 2, "high": 3}


# decides when the SLM should be called, so that continuous frame streams do not trigger one inference each
class EventGate:

    def __init__(
        self,
        min_interval_s: float = 1.0,
        high_interval_s: float = 3.0,
        repeat_interval_s: float = 8.0,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.high_interval_s = high_interval_s
        self.repeat_interval_s = repeat_interval_s
        self._announced: dict[int, int] = {}
        self._last_time: float = -1e9

    # clears the announcement state
    def reset(self) -> None:
        self._announced.clear()
        self._last_time = -1e9

    # true if the prioritized payload justifies a new warning
    def should_announce(self, payload: dict[str, Any], now: float) -> bool:
        detections = payload.get("detections", [])
        if not detections:
            self._announced.clear()  # empty scene, anything that returns is new
            return False

        ranks: dict[int, int] = {}
        for det in detections:
            level = det.get("semantic_relations", {}).get("risk_level", "low")
            ranks[det.get("track_id")] = RISK_RANK.get(level, 1)

        top_rank = max(ranks.values())
        elapsed = now - self._last_time
        has_news = any(
            tid not in self._announced or rank > self._announced[tid]
            for tid, rank in ranks.items()
        )

        if has_news:
            # a new high risk object does not wait for the minimum interval
            due = top_rank == RISK_RANK["high"] or elapsed >= self.min_interval_s
        elif top_rank == RISK_RANK["high"]:
            due = elapsed >= self.high_interval_s
        else:
            due = elapsed >= self.repeat_interval_s

        if due:
            self._announced = ranks
            self._last_time = now
        return due


# plasma core mode helpers

# fixed messages spoken when the plasma core stops or resumes writing lines
PLASMA_STALL_MESSAGE: str = "Attention. Vision system unavailable."
PLASMA_RECOVERED_MESSAGE: str = "Vision system restored."


# selects stable ocr texts and speaks them directly, without going through the SLM
class OcrAnnouncer:

    def __init__(self, min_repeats: int = 2, cooldown_s: float = 10.0) -> None:
        self.min_repeats = min_repeats
        self.cooldown_s = cooldown_s
        self._seen: dict[tuple, int] = {}
        self._last_spoken: dict[tuple, float] = {}

    # clears the text history
    def reset(self) -> None:
        self._seen.clear()
        self._last_spoken.clear()

    # returns the texts that should be spoken now
    def select(self, ocr_texts: list[dict[str, Any]], now: float, suppress: bool) -> list[str]:
        current_keys = set()
        to_speak: list[str] = []

        for item in ocr_texts:
            text = re.sub(r"\s+", " ", item["text"]).strip()
            if sum(c.isalnum() for c in text) < 2:
                continue  # too short to be reliable
            key = (item.get("track_id"), text.lower())
            current_keys.add(key)
            self._seen[key] = self._seen.get(key, 0) + 1

            if suppress or self._seen[key] < self.min_repeats:
                continue
            if now - self._last_spoken.get(key, -1e9) >= self.cooldown_s:
                self._last_spoken[key] = now
                to_speak.append(text)

        # texts not seen in this frame lose their stability count
        for key in list(self._seen.keys()):
            if key not in current_keys:
                del self._seen[key]
        return to_speak


# runs the SLM in a background thread, keeping only the most recent pending request
class AnnouncementWorker:

    def __init__(self, pipeline: FeedbackPipeline) -> None:
        self.pipeline = pipeline
        self._pending: tuple[dict, dict, float, float | None, float] | None = None
        self._busy = False
        self._running = True
        self._condition = threading.Condition()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._condition:
            return self._busy or self._pending is not None

    # schedules a warning, replacing a pending one that was not started yet
    # capture_age_ms is the age of the detection when the host received it, t_arrival is when the line was read
    def submit(
        self,
        normalized: dict,
        payload: dict,
        pipeline_time_ms: float,
        capture_age_ms: float | None,
        t_arrival: float,
    ) -> None:
        with self._condition:
            self._pending = (normalized, payload, pipeline_time_ms, capture_age_ms, t_arrival)
            self._condition.notify()

    def _worker(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and self._running:
                    self._condition.wait()
                if not self._running:
                    return
                job, self._pending = self._pending, None
                self._busy = True
            normalized, payload, pipeline_time_ms, capture_age_ms, t_arrival = job
            try:
                t_start = time.perf_counter()
                result = self.pipeline.generate_warning(normalized, payload, pipeline_time_ms)
                metrics = result["metrics"]

                # latency from the camera capture to the first audio (or first token without TTS)
                if "error" not in metrics:
                    wait_ms = (t_start - t_arrival) * 1000.0
                    first_output_ms = metrics.get("ttfa_ms") or metrics.get("ttft_ms", 0.0)
                    metrics["capture_age_ms"] = capture_age_ms
                    metrics["perception_wait_ms"] = round(wait_ms, 1)
                    metrics["capture_to_output_ms"] = round(
                        (capture_age_ms or 0.0) + wait_ms + first_output_ms, 1
                    )

                logger.info(
                    "Warning: \"%s\" | risk=%s | e2e=%s ms | capture-to-output=%s ms",
                    result["warning_text"],
                    metrics.get("dominant_risk", "N/A"),
                    metrics.get("end_to_end_latency_ms", 0.0),
                    metrics.get("capture_to_output_ms", "N/A"),
                )
            except Exception as e:
                logger.error("Announcement failed: %s", e)
            finally:
                with self._condition:
                    self._busy = False

    # waits for the pending and running warnings to finish
    def wait_idle(self, timeout: float = 30.0) -> None:
        start = time.perf_counter()
        while self.busy and time.perf_counter() - start < timeout:
            time.sleep(0.05)

    def shutdown(self) -> None:
        with self._condition:
            self._running = False
            self._condition.notify()


# reads a continuous JSONL stream and drives the pipeline by events
# works with the internal contract and with the plasma core adapter (source decides the format)
# stall_timeout_s is the maximum time without lines before a vision failure is announced (None disables it)
def run_stream(
    pipeline: FeedbackPipeline,
    source: DirectInputSource,
    stall_timeout_s: float | None = None,
    label: str = "Stream",
) -> None:
    handler = InputHandler(source)
    gate = EventGate()
    ocr = OcrAnnouncer()
    worker = AnnouncementWorker(pipeline)
    stalled = False

    # clears the state that depends on track ids, which restart with the source service
    def reset_tracking_state() -> None:
        pipeline.reset()
        gate.reset()
        ocr.reset()

    src_desc = "stdin" if source.path == "-" else (source.path or "push")
    logger.info("%s mode started (source: %s, follow: %s).", label, src_desc, source.follow)

    try:
        while True:
            frame = handler.fetch_next()

            if frame is None:
                if source.is_finished():
                    break
                # no line for too long is a vision failure, not a clear path
                if (
                    stall_timeout_s is not None
                    and not stalled
                    and source.seconds_since_last_line() > stall_timeout_s
                ):
                    stalled = True
                    logger.error("%s sem dados há mais de %.1f s.", label, stall_timeout_s)
                    pipeline.speak(PLASMA_STALL_MESSAGE, risk_level="high")
                continue

            restarted = source.consume_restart()
            if stalled or restarted:
                # the service may have restarted, old track ids are not valid
                reset_tracking_state()
            if stalled:
                stalled = False
                pipeline.speak(PLASMA_RECOVERED_MESSAGE, risk_level="low")

            now = time.monotonic()
            normalized, payload, pipeline_time_ms = pipeline.prepare_payload(frame)

            if gate.should_announce(payload, now):
                worker.submit(
                    normalized,
                    payload,
                    pipeline_time_ms,
                    source.last_capture_age_ms(),
                    source.last_frame_arrival,
                )

            # ocr texts are spoken directly, never over a high risk warning or a running SLM
            high_risk = any(
                d.get("semantic_relations", {}).get("risk_level") == "high"
                for d in payload.get("detections", [])
            )
            for text in ocr.select(source.take_ocr_texts(), now, suppress=high_risk or worker.busy):
                pipeline.speak(text, risk_level="low")

        worker.wait_idle()
    except KeyboardInterrupt:
        logger.info("%s mode interrupted.", label)
    finally:
        worker.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GoBraille Feedback Pipeline Entrypoint"
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run in baseline mode (bypasses validation and prioritization)",
        
    )
    parser.add_argument(
        "--tts",
        action="store_true",
        help="Enable streaming text-to-speech audio synthesis",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a JSON file containing a frame payload to process",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Ollama server host (default from .env or http://localhost:11434)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model name (default from .env or qwen2.5:1.5b)",
    )
    parser.add_argument(
        "--stream",
        type=str,
        nargs="?",
        const="-",
        default=None,
        help="Continuous mode: JSONL file path (one internal-format frame per line), or '-' (default) for stdin",
    )
    parser.add_argument(
        "--plasma",
        type=str,
        nargs="?",
        const="-",
        default=None,
        help="Plasma Core compatibility mode: JSONL file path, or '-' (default) for stdin",
    )
    parser.add_argument(
        "--watch",
        "--follow",
        dest="follow",
        action="store_true",
        help="Keep watching the JSONL file for new lines as it grows (like tail -f), for --stream and --plasma",
    )
    parser.add_argument(
        "--plasma-hfov",
        type=float,
        default=None,
        help="Horizontal field of view of the camera in degrees (default from .env PLASMA_HFOV_DEG or 69)",
    )
    args = parser.parse_args()

    if args.plasma is not None and args.stream is not None:
        parser.error("--plasma and --stream are mutually exclusive")

    if args.stream is not None:
        # generic continuous mode: same event driven loop, default thresholds, internal contract
        pipeline = FeedbackPipeline(
            ollama_host=args.host,
            ollama_model=args.model,
            run_baseline=args.baseline,
            use_tts=args.tts,
        )
        try:
            source = DirectInputSource(path=args.stream, follow=args.follow)
            run_stream(pipeline, source, label="Stream")
        finally:
            pipeline.shutdown()
        return

    if args.plasma is not None:
        # plasma core already filters by class and confirms tracks, so the local filters are relaxed
        # the distance limits follow the ranges of the plasma core classes (depth is only valid up to 15 m)
        pipeline = FeedbackPipeline(
            ollama_host=args.host,
            ollama_model=args.model,
            run_baseline=args.baseline,
            use_tts=args.tts,
            confidence_threshold=0.0,
            min_persistence_frames=1,
            max_distance_static=PLASMA_MAX_DISTANCE_STATIC_M,
            max_distance_dynamic=PLASMA_MAX_DISTANCE_DYNAMIC_M,
        )
        try:
            hfov = args.plasma_hfov or float(os.getenv("PLASMA_HFOV_DEG", PLASMA_HFOV_DEG))
            source = PlasmaCoreInputSource(
                path=args.plasma,
                follow=args.follow,
                adapter=PlasmaCoreAdapter(hfov_deg=hfov),
            )
            run_stream(pipeline, source, stall_timeout_s=PLASMA_STALL_TIMEOUT_S, label="Plasma Core")
        finally:
            pipeline.shutdown()
        return

    if not args.input:
        logger.error("No input payload provided. Please specify a JSON frame file using --input <path>.")
        parser.print_help()
        sys.exit(1)

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            frame_data = json.load(f)
        logger.info("Processing frame from file: %s", args.input)
    except Exception as e:
        logger.error("Failed to read input JSON file '%s': %s", args.input, e)
        sys.exit(1)

    pipeline = FeedbackPipeline(
        ollama_host=args.host,
        ollama_model=args.model,
        run_baseline=args.baseline,
        use_tts=args.tts,
        wait_for_tts=True,
    )

    try:
        result = pipeline.process_frame(frame_data)

        print("\n" + "=" * 60)
        print(" PIPELINE EXECUTION RESULT ")
        print("=" * 60)
        print(f"Warning Generated : \"{result['warning_text']}\"")
        print(f"Dominant Risk     : {result['metrics'].get('dominant_risk', 'N/A')}")
        print(f"End-to-End Latency: {result['metrics'].get('end_to_end_latency_ms', 0.0)} ms")
        print(f"TTFT (First Token): {result['metrics'].get('ttft_ms', 0.0)} ms")
        if pipeline.use_tts:
            print(f"TTFA (First Audio): {result['metrics'].get('ttfa_ms', 0.0)} ms")
        print("=" * 60 + "\n")

    finally:
        pipeline.shutdown()


if __name__ == "__main__":
    main()
