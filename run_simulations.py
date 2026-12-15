import gc
import json
import logging
import os
import sys
import urllib.request
from datetime import datetime

from main import FeedbackPipeline, load_env_file, sanitize_filename

# Simulation dataset loader logger
logger = logging.getLogger("SimulationLoader")


# loads all scenarios from the dataset file into a list of dicts (simulation input)
def load_scenarios(filepath: str = "scene_dataset.json") -> list[dict]:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            scenarios = json.load(f)
        logger.info("Successfully loaded %d scenarios from '%s'.", len(scenarios), filepath)
        return scenarios
    except FileNotFoundError:
        logger.error("Dataset file not found at path: %s", filepath)
        raise
    except json.JSONDecodeError as e:
        logger.error("Failed to parse JSON from '%s'. Error: %s", filepath, e)
        raise


# Backwards compatibility alias
loadScenarios = load_scenarios


def main():
    load_env_file()

    # model configuration from cli or environment
    if "--model" in sys.argv:
        try:
            m_idx = sys.argv.index("--model")
            if m_idx + 1 < len(sys.argv) and not sys.argv[m_idx + 1].startswith("--"):
                ollama_model = sys.argv[m_idx + 1]
            else:
                ollama_model = os.getenv("OLLAMA_MODEL")
        except (ValueError, IndexError):
            ollama_model = os.getenv("OLLAMA_MODEL")
    else:
        ollama_model = os.getenv("OLLAMA_MODEL")

    # host configuration from cli or environment
    if "--host" in sys.argv:
        try:
            h_idx = sys.argv.index("--host")
            if h_idx + 1 < len(sys.argv) and not sys.argv[h_idx + 1].startswith("--"):
                ollama_host = sys.argv[h_idx + 1]
            else:
                ollama_host = os.getenv("OLLAMA_HOST")
        except (ValueError, IndexError):
            ollama_host = os.getenv("OLLAMA_HOST")
    else:
        ollama_host = os.getenv("OLLAMA_HOST")

    # baseline configuration from env or command line arguments
    env_baseline = os.getenv("RUN_BASELINE", "false").strip().lower() in ("true", "1", "yes")
    cli_baseline = "--baseline" in sys.argv
    cli_pipeline = "--pipeline" in sys.argv

    if cli_baseline:
        run_baseline = True
    elif cli_pipeline:
        run_baseline = False
    else:
        run_baseline = env_baseline

    # tts configuration from env or command line arguments
    env_tts = os.getenv("USE_TTS", "false").strip().lower() in ("true", "1", "yes")
    cli_tts = "--tts" in sys.argv or "--enable-tts" in sys.argv
    cli_no_tts = "--no-tts" in sys.argv or "--disable-tts" in sys.argv

    if cli_tts:
        use_tts = True
    elif cli_no_tts:
        use_tts = False
    else:
        use_tts = env_tts

    mode_label = "BASELINE (Raw Unfiltered Input)" if run_baseline else "PIPELINE (Validated & Prioritized)"

    print("\n" + "=" * 80)
    print(" STARTING ASSISTED NAVIGATION SIMULATION ")
    print(f" Mode:          {mode_label}")
    print(f" SLM Model:     {ollama_model}")
    print(f" Ollama Host:   {ollama_host}")
    print(f" TTS Enabled:   {use_tts}")
    print("=" * 80 + "\n")

    # load dataset scenarios
    try:
        scenarios_definition = load_scenarios("scene_dataset.json")
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Failed to load scenarios: {e}")
        sys.exit(1)

    # instantiate pipeline orchestrator from main.py
    try:
        pipeline = FeedbackPipeline(
            ollama_host=ollama_host,
            ollama_model=ollama_model,
            run_baseline=run_baseline,
            use_tts=use_tts,
            confidence_threshold=0.60,
            min_persistence_frames=2,
            max_missed_frames=3,
            top_n=3,
            wait_for_tts=True,
        )
    except Exception as e:
        print(f"Failed to initialize FeedbackPipeline: {e}")
        sys.exit(1)

    # results container
    results_data = {
        "test_metadata": {
            "timestamp": datetime.now().isoformat(),
            "ollama_model": ollama_model,
            "ollama_host": ollama_host,
            "run_baseline": run_baseline,
            "use_tts": pipeline.use_tts,
            "execution_mode": "baseline" if run_baseline else "pipeline",
            "confidence_threshold": 0.60,
            "min_persistence_frames": 2,
            "max_missed_frames": 3,
            "top_n_detections": 3,
        },
        "scenarios": [],
    }

    # flat list for aggregate metric calculation at the end
    flat_frames_metrics = []

    # Pre-load SLM model into Ollama RAM (warm-up) to eliminate cold-start disk I/O skew
    print(f"Pre-loading model '{ollama_model}' into Ollama RAM (warm-up)...")
    try:
        host_url = (ollama_host or "http://localhost:11434").rstrip("/")
        req = urllib.request.Request(
            f"{host_url}/api/generate",
            data=json.dumps({"model": ollama_model, "prompt": "warmup", "keep_alive": "30m"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=120).read()
        print(f"Model '{ollama_model}' is warm in RAM. Starting benchmark.\n")
    except Exception as e:
        print(f"Notice: warm-up request failed or skipped: {e}. Proceeding with simulation.\n")

    try:
        # scenario execution
        for idx, sc_def in enumerate(scenarios_definition, start=1):
            print(f"\nScenario {idx}: {sc_def['name']}")
            print(f"   Description: {sc_def['description']}")
            print("-" * 80)

            pipeline.reset()

            frames = sc_def["frames"]
            scenario_log = {
                "scenario_index": idx,
                "scenario_name": sc_def["name"],
                "description": sc_def["description"],
                "ground_truth": sc_def.get("ground_truth", {}),
                "frames": [],
            }

            for f_idx, raw_frame in enumerate(frames, start=1):
                print(f"\n  [Frame {f_idx}/{len(frames)}] Processing...")

                frame_result = pipeline.process_frame(raw_frame)
                payload_to_slm = frame_result["prioritized_payload"]
                warning_text = frame_result["warning_text"]
                metrics = frame_result["metrics"]
                flat_frames_metrics.append(metrics)

                raw_dets_count = len(raw_frame.get("detections", []))
                sent_dets_count = len(payload_to_slm.get("detections", []))

                # log frame data
                frame_log = {
                    "frame_index": f_idx,
                    "raw_input": frame_result["raw_input"],
                    "prioritized_payload": payload_to_slm,
                    "warning_text": warning_text,
                    "metrics": metrics,
                }
                scenario_log["frames"].append(frame_log)

                # displays frame summary in the terminal
                if run_baseline:
                    print(f"     └─ Detections: {raw_dets_count} raw (baseline unfiltered)")
                else:
                    print(f"     └─ Detections: {raw_dets_count} raw ➔ {sent_dets_count} validated/prioritized")
                if "dominant_risk" in metrics:
                    print(f"     └─ Dominant Risk: '{metrics['dominant_risk'].upper()}'")
                print(f"     └─ TTFT (Client): {metrics.get('ttft_ms')} ms")
                if pipeline.use_tts:
                    print(f"     └─ TTFA (Audio):  {metrics.get('ttfa_ms')} ms")
                    print(f"     └─ SLM Latency:   {metrics.get('slm_latency_ms')} ms")
                    print(f"     └─ TTS Latency:   {metrics.get('tts_latency_ms')} ms")
                    print(f"     └─ Audio Duration:{metrics.get('audio_duration_s')} s")
                print(f"     └─ E2E Latency:  {metrics.get('end_to_end_latency_ms')} ms")
                print(f"     └─ Generated Warning: \"{warning_text}\"")

            results_data["scenarios"].append(scenario_log)
            gc.collect()
    finally:
        pipeline.shutdown()

    # test metrics calculation
    successful_frames = [f for f in flat_frames_metrics if "error" not in f]
    if successful_frames:
        avg_ttft = sum(f["ttft_ms"] for f in successful_frames) / len(successful_frames)
        avg_ttfa = sum(f.get("ttfa_ms", 0.0) for f in successful_frames) / len(successful_frames) if pipeline.use_tts else 0.0
        avg_slm_lat = sum(f.get("slm_latency_ms", f["latency_ms"]) for f in successful_frames) / len(successful_frames)
        avg_tts_lat = sum(f.get("tts_latency_ms", 0.0) for f in successful_frames) / len(successful_frames) if pipeline.use_tts else 0.0
        avg_audio_dur = sum(f.get("audio_duration_s", 0.0) for f in successful_frames) / len(successful_frames) if pipeline.use_tts else 0.0
        avg_latency = sum(f["end_to_end_latency_ms"] for f in successful_frames) / len(successful_frames)
        total_tokens = sum(f["response_tokens"] for f in successful_frames)
    else:
        avg_ttft = avg_ttfa = avg_slm_lat = avg_tts_lat = avg_audio_dur = avg_latency = 0.0
        total_tokens = 0

    results_data["test_summary"] = {
        "total_scenarios": len(scenarios_definition),
        "total_frames": len(flat_frames_metrics),
        "use_tts": pipeline.use_tts,
        "avg_ttft_ms": round(avg_ttft, 1),
        "avg_ttfa_ms": round(avg_ttfa, 1) if pipeline.use_tts else None,
        "avg_slm_latency_ms": round(avg_slm_lat, 1),
        "avg_tts_latency_ms": round(avg_tts_lat, 1) if pipeline.use_tts else 0.0,
        "avg_audio_duration_s": round(avg_audio_dur, 2) if pipeline.use_tts else 0.0,
        "avg_end_to_end_latency_ms": round(avg_latency, 1),
        "total_tokens_generated": total_tokens,
        "successful_inferences": len(successful_frames),
        "failed_inferences": len(flat_frames_metrics) - len(successful_frames),
    }

    # Free Ollama model from RAM before loading PyTorch/BERTScore
    try:
        host_url = (ollama_host or "http://localhost:11434").rstrip("/")
        req = urllib.request.Request(
            f"{host_url}/api/generate",
            data=json.dumps({"model": ollama_model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:
        print(f"Warning: could not unload Ollama model before BERTScore: {e}")
    gc.collect()

    # evaluate BERTScore
    print("\nRunning BERTScore evaluation...")
    predictions = []
    references = []
    eval_pairs_info = []  # keep track of which scenario this corresponds to

    for sc in results_data["scenarios"]:
        gt = sc.get("ground_truth", {})
        ideal_warning = gt.get("ideal_warning_frame_3")
        # Ensure scenario has at least 3 frames for frame 3 evaluation
        if ideal_warning and len(sc["frames"]) >= 3:
            frame_3 = sc["frames"][2]  # frame_index 3
            warning_text = frame_3.get("warning_text", "")
            if warning_text and not warning_text.startswith("[INFERENCE ERROR"):
                predictions.append(warning_text)
                references.append(ideal_warning)
                eval_pairs_info.append(sc["scenario_index"])

    bert_scores = {}
    if predictions and references:
        try:
            from response_evaluation import calculate_bertscore
            bert_scores = calculate_bertscore(predictions, references, lang="en")
            results_data["test_summary"]["bertscore"] = {
                "avg_precision": round(bert_scores.get("avg_precision", 0.0), 4),
                "avg_recall": round(bert_scores.get("avg_recall", 0.0), 4),
                "avg_f1": round(bert_scores.get("avg_f1", 0.0), 4),
            }
            # Add specific scores to the scenario
            for i, sc_idx in enumerate(eval_pairs_info):
                for sc in results_data["scenarios"]:
                    if sc["scenario_index"] == sc_idx:
                        sc["frames"][2]["metrics"]["bertscore"] = {
                            "precision": round(bert_scores["precision"][i], 4),
                            "recall": round(bert_scores["recall"][i], 4),
                            "f1": round(bert_scores["f1"][i], 4),
                        }
        except Exception as e:
            print(f"Failed to calculate BERTScore: {e}")

    # output results file
    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    sanitized_model = sanitize_filename(ollama_model or "unknown_model")
    baseline_suffix = "_baseline" if run_baseline else ""
    tts_suffix = "_tts" if pipeline.use_tts else ""
    base_suffix = f"{sanitized_model}{baseline_suffix}{tts_suffix}.json"

    results_filename = f"{timestamp_str}_results_{base_suffix}"
    metrics_filename = f"{timestamp_str}_test_metrics_{base_suffix}"

    results_filepath = os.path.join(results_dir, results_filename)
    metrics_filepath = os.path.join(results_dir, metrics_filename)

    with open(results_filepath, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)

    # Save test metrics separately
    test_metrics_data = {
        "test_metadata": results_data["test_metadata"],
        "test_summary": results_data["test_summary"],
    }
    with open(metrics_filepath, "w", encoding="utf-8") as f:
        json.dump(test_metrics_data, f, indent=2, ensure_ascii=False)

    # final terminal output
    print("\n" + "=" * 80)
    print(" SIMULATION EXECUTION REPORT ")
    print("=" * 80)
    print(f"Results Log: {results_filepath}")
    print(f"Metrics Log: {metrics_filepath}")
    print(f"Mode:        {mode_label}")
    print(f"Model:       {ollama_model}")
    print(f"TTS:         {'ENABLED' if pipeline.use_tts else 'DISABLED'}")
    print(f"Average TTFT (Time-to-First-Token):  {results_data['test_summary']['avg_ttft_ms']} ms")
    if pipeline.use_tts:
        print(f"Average TTFA (Time-to-First-Audio):  {results_data['test_summary']['avg_ttfa_ms']} ms")
        print(f"Average SLM Latency:                {results_data['test_summary']['avg_slm_latency_ms']} ms")
        print(f"Average TTS Latency:                {results_data['test_summary']['avg_tts_latency_ms']} ms")
        print(f"Average Audio Duration:             {results_data['test_summary']['avg_audio_duration_s']} s")
    print(f"Average End-to-End Latency:         {results_data['test_summary']['avg_end_to_end_latency_ms']} ms")
    print(f"Total Generated Tokens:             {results_data['test_summary']['total_tokens_generated']}")
    print(f"Successful / Total Inferences:      {results_data['test_summary']['successful_inferences']} / {results_data['test_summary']['total_frames']}")

    if "bertscore" in results_data["test_summary"]:
        print(f"BERTScore Avg F1:                   {results_data['test_summary']['bertscore']['avg_f1']}")

    print("-" * 80)

    det_col_header = "Raw (Base)" if run_baseline else "Raw ➔ Val"
    if pipeline.use_tts:
        print(f"{'Scenario':<10} | {'Frame':<5} | {det_col_header:<12} | {'Risk':<8} | {'TTFT (ms)':<10} | {'TTFA (ms)':<10} | {'SLM (ms)':<9} | {'TTS (ms)':<9} | {'Dur (s)':<8} | {'E2E Lat (ms)':<12}")
    else:
        print(f"{'Scenario':<10} | {'Frame':<5} | {det_col_header:<12} | {'Risk':<8} | {'TTFT (ms)':<10} | {'SLM (ms)':<9} | {'E2E Lat (ms)':<12}")
    print("-" * (105 if pipeline.use_tts else 80))
    for sc in results_data["scenarios"]:
        sc_num = sc["scenario_index"]
        for fr in sc["frames"]:
            f_num = fr["frame_index"]
            raw_c = len(fr["raw_input"].get("detections", []))
            val_c = len(fr["prioritized_payload"].get("detections", []))
            det_str = f"{raw_c} (raw)" if run_baseline else f"{raw_c} ➔ {val_c}"
            m = fr["metrics"]
            risk = m.get("dominant_risk", "N/A")
            ttft = m.get("ttft_ms", 0.0)
            ttfa = m.get("ttfa_ms", 0.0)
            slm_lat = m.get("slm_latency_ms", m.get("latency_ms", 0.0))
            tts_lat = m.get("tts_latency_ms", 0.0)
            dur = m.get("audio_duration_s", 0.0)
            e2e = m.get("end_to_end_latency_ms", 0.0)
            if pipeline.use_tts:
                print(f"Scenario {sc_num:<2} | {f_num:<5} | {det_str:<12} | {risk:<8} | {ttft:<10.1f} | {ttfa:<10.1f} | {slm_lat:<9.1f} | {tts_lat:<9.1f} | {dur:<8.2f} | {e2e:<12.1f}")
            else:
                print(f"Scenario {sc_num:<2} | {f_num:<5} | {det_str:<12} | {risk:<8} | {ttft:<10.1f} | {slm_lat:<9.1f} | {e2e:<12.1f}")

    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
