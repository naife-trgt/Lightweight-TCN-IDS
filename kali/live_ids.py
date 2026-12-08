
# ============================================================
# ASAMA 47 - GERCEK ZAMANLI LIGHTWEIGHT TCN IDS PROTOTIPI
# ============================================================

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

from scapy.all import sniff
from flow_manager import FlowManager
from tcn_inference import TCNInference

BASE = Path(__file__).resolve().parent


def run_ids(interface, duration):

    manager = FlowManager()
    engine = TCNInference()

    process = psutil.Process()

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    log_dir = BASE / "ids_logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=False)

    stats = {
        "classified_windows": 0,
        "benign_predictions": 0,
        "ddos_predictions": 0
    }

    pipeline_times = []
    acquisition_times = []

    peak_rss = process.memory_info().rss

    cpu_before = process.cpu_times()

    start = time.perf_counter()

    with open(
        log_dir / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as prediction_file, open(
        log_dir / "experimental_alerts.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as alert_file:

        columns = [
            "timestamp_utc",
            "flow_id",
            "protocol",
            "prediction",
            "attack_score",
            "acquisition_ms",
            "normalization_ms",
            "inference_ms",
            "pipeline_ms"
        ]

        prediction_writer = csv.DictWriter(
            prediction_file,
            fieldnames=columns
        )

        alert_writer = csv.DictWriter(
            alert_file,
            fieldnames=columns
        )

        prediction_writer.writeheader()
        alert_writer.writeheader()

        def handle_packet(packet):

            nonlocal peak_rss

            window = manager.process_packet(packet)

            if window is None:
                return

            output = engine.predict(
                window["window"]
            )

            prediction = int(
                output["predictions"][0]
            )

            score = float(
                output["probabilities"][0]
            )

            label = (
                "DDoS"
                if prediction == 1
                else "BENIGN"
            )

            stats["classified_windows"] += 1

            pipeline_times.append(
                output["pipeline_ms"]
            )

            acquisition_times.append(
                window["acquisition_ms"]
            )

            entry = {
                "timestamp_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "flow_id": window["flow_id"],

                "protocol": window["protocol"],

                "prediction": label,

                "attack_score": score,

                "acquisition_ms":
                    window["acquisition_ms"],

                "normalization_ms":
                    output["normalization_ms"],

                "inference_ms":
                    output["inference_ms"],

                "pipeline_ms":
                    output["pipeline_ms"]
            }

            prediction_writer.writerow(entry)
            prediction_file.flush()

            if prediction == 1:

                stats["ddos_predictions"] += 1

                alert_writer.writerow(entry)
                alert_file.flush()

                status = "EXPERIMENTAL ALERT"

            else:

                stats["benign_predictions"] += 1

                status = "NORMAL PREDICTION"

            peak_rss = max(
                peak_rss,
                process.memory_info().rss
            )

            print(
                f"[{status}] "
                f"Flow: {window['flow_id']} | "
                f"{window['protocol']} | "
                f"Score: {score:.6f} | "
                f"Pipeline: "
                f"{output['pipeline_ms']:.6f} ms",
                flush=True
            )

        print("=" * 70)
        print("LIGHTWEIGHT TCN - LIVE IDS PROTOTYPE")
        print("=" * 70)

        print("Interface:", interface)
        print("Duration:", duration, "seconds")
        print("Model: lightweight_tcn_w2.onnx")
        print("Provider:", engine.session.get_providers())
        print("Threshold: 0.25")
        print("Window size: 2")
        print("Mode: Passive monitoring")
        print("Automatic blocking: DISABLED")
        print("External generalization: NOT VERIFIED")

        print(
            "\nWARNING: Experimental prototype. "
            "Known false alarm limitation."
        )

        print("\nMonitoring started...\n", flush=True)

        try:

            sniff(
                iface=interface,
                prn=handle_packet,
                store=False,
                promisc=False,
                timeout=duration
            )

        except KeyboardInterrupt:

            print("\nMonitoring stopped by user.")

    elapsed = time.perf_counter() - start

    cpu_after = process.cpu_times()

    cpu_seconds = (
        cpu_after.user - cpu_before.user
        + cpu_after.system - cpu_before.system
    )

    peak_rss = max(
        peak_rss,
        process.memory_info().rss
    )

    def summarize(values):

        if not values:
            return None

        return {
            "count": len(values),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values))
        }

    assert stats["classified_windows"] == (
        stats["benign_predictions"]
        + stats["ddos_predictions"]
    )

    report = {
        "run_id": run_id,
        "interface": interface,
        "capture_seconds": elapsed,

        "model": "lightweight_tcn_w2.onnx",
        "threshold": 0.25,
        "window_size": 2,

        "total_packets":
            manager.stats["total_packets"],

        "valid_packets":
            manager.stats["valid_packets"],

        "skipped_packets":
            manager.stats["skipped_packets"],

        "flow_statistics":
            dict(manager.stats),

        **stats,

        "pipeline_latency_ms":
            summarize(pipeline_times),

        "acquisition_latency_ms":
            summarize(acquisition_times),

        "average_process_cpu_percent":
            100 * cpu_seconds / max(elapsed, 1e-9),

        "observed_peak_rss_mib":
            peak_rss / (1024 ** 2),

        "live_network_capture": True,
        "ground_truth_available": False,

        "automatic_blocking": False,
        "payload_content_saved": False,

        "external_generalization_verified": False,

        "source_flow_equivalence_verified": False,

        "known_false_alarm_limitation": True,

        "experimental_prototype": True,

        "model_modified": False,
        "threshold_modified": False,
        "scaler_modified": False
    }

    with open(
        log_dir / "session_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("IDS SESSION REPORT")
    print("=" * 70)

    print(json.dumps(
        report,
        indent=4,
        allow_nan=False
    ))

    print("\nLog directory:", log_dir)

    print("LIVE IDS PROTOTYPE: COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interface",
        default="eth0"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        choices=range(1, 301),
        metavar="1-300"
    )

    args = parser.parse_args()

    run_ids(
        args.interface,
        args.duration
    )

