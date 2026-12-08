
import json
import time
import platform

import numpy as np
import psutil
import onnxruntime as ort

from pathlib import Path
from tcn_inference import TCNInference

BASE = Path(__file__).resolve().parent

engine = TCNInference()
process = psutil.Process()

with np.load(
    BASE / "w2_test_raw.npz",
    allow_pickle=False
) as data:

    X = data["X"]
    y = data["y"].reshape(-1)

assert X.shape == (285008, 4, 2)

print("=" * 65)
print("NIHAI KALI LINUX PERFORMANS TESTI")
print("=" * 65)

print("Platform:", platform.platform())
print("ONNX Runtime:", ort.__version__)
print("Logical CPU:", psutil.cpu_count())
print("Test samples:", len(X))
print("Model size (bytes):",
      (BASE / "lightweight_tcn_w2.onnx").stat().st_size)

# 1. Model isitma

for _ in range(200):
    engine.predict(X[:1])

print("\nWarmup: PASS")

# 2. Tek pencere gecikme testi

rng = np.random.default_rng(42)

indices = rng.choice(
    len(X),
    size=5000,
    replace=False
)

latencies = []

peak_rss = process.memory_info().rss

cpu_before = process.cpu_times()
start = time.perf_counter()

for index in indices:

    output = engine.predict(X[index:index + 1])

    latencies.append(output["pipeline_ms"])

    peak_rss = max(
        peak_rss,
        process.memory_info().rss
    )

elapsed = time.perf_counter() - start
cpu_after = process.cpu_times()

cpu_seconds = (
    cpu_after.user - cpu_before.user
    + cpu_after.system - cpu_before.system
)

single_report = {
    "measurements": len(latencies),
    "mean_ms": float(np.mean(latencies)),
    "std_ms": float(np.std(latencies)),
    "min_ms": float(np.min(latencies)),
    "p50_ms": float(np.percentile(latencies, 50)),
    "p95_ms": float(np.percentile(latencies, 95)),
    "p99_ms": float(np.percentile(latencies, 99)),
    "max_ms": float(np.max(latencies)),
    "average_process_cpu_percent":
        100 * cpu_seconds / elapsed,
    "observed_peak_rss_mib":
        peak_rss / (1024 ** 2)
}

print("\nSINGLE WINDOW BENCHMARK")
print(json.dumps(single_report, indent=4))

# 3. Toplu isleme ve performans testi

batch_reports = []

for batch_size in [32, 512, 4096]:

    repetitions = []

    for repetition in range(3):

        predictions = []

        cpu_before = process.cpu_times()
        start = time.perf_counter()

        for i in range(0, len(X), batch_size):

            output = engine.predict(
                X[i:i + batch_size]
            )

            predictions.append(
                output["predictions"]
            )

        elapsed = time.perf_counter() - start
        cpu_after = process.cpu_times()

        pred = np.concatenate(predictions)

        tn = int(np.sum((y == 0) & (pred == 0)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        fn = int(np.sum((y == 1) & (pred == 0)))
        tp = int(np.sum((y == 1) & (pred == 1)))

        assert [tn, fp, fn, tp] == [
            12637, 170, 2, 272199
        ]

        cpu_seconds = (
            cpu_after.user - cpu_before.user
            + cpu_after.system - cpu_before.system
        )

        repetitions.append({
            "elapsed_seconds": elapsed,
            "windows_per_second": len(X) / elapsed,
            "average_process_cpu_percent":
                100 * cpu_seconds / elapsed
        })

    entry = {
        "batch_size": batch_size,
        "repetitions": repetitions,
        "median_windows_per_second": float(
            np.median([
                r["windows_per_second"]
                for r in repetitions
            ])
        ),
        "confusion_matrix_match": True
    }

    batch_reports.append(entry)

    print(
        f"\nBatch {batch_size}: "
        f"{entry['median_windows_per_second']:.2f} "
        "windows/s | METRICS: PASS"
    )

# 4. Nihai rapor

report = {
    "platform": platform.platform(),
    "onnxruntime_version": ort.__version__,
    "logical_cpu_count": psutil.cpu_count(),
    "model_size_bytes":
        (BASE / "lightweight_tcn_w2.onnx").stat().st_size,
    "test_samples": len(X),
    "threshold": 0.25,
    "single_window_benchmark": single_report,
    "batch_benchmarks": batch_reports,
    "confusion_matrix": {
        "tn": 12637,
        "fp": 170,
        "fn": 2,
        "tp": 272199
    },
    "live_network_capture": False,
    "external_generalization_verified": False,
    "model_modified": False,
    "threshold_modified": False,
    "scaler_modified": False
}

with open(
    BASE / "final_kali_benchmark_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        allow_nan=False
    )

print("\nRapor kaydedildi.")
print("FINAL KALI BENCHMARK: PASS")
