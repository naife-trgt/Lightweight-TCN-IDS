
import json
import hashlib
import time
import platform

import numpy as np
import onnxruntime as ort

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


print("=" * 70)
print("KALI LINUX LIGHTWEIGHT TCN VERIFICATION")
print("=" * 70)

print("Platform:", platform.platform())
print("ONNX Runtime:", ort.__version__)

# Dosya bütünlüğü

with open(
    ROOT / "package_manifest.json",
    encoding="utf-8"
) as f:

    manifest = json.load(f)

for name, expected_hash in manifest["files"].items():

    assert sha256_file(
        ROOT / name
    ) == expected_hash, f"Hash mismatch: {name}"

print("Package integrity: PASS")

# Model yapılandırması

with open(
    ROOT / "deployment_config.json",
    encoding="utf-8"
) as f:

    config = json.load(f)

with open(
    ROOT / config["scaler_file"],
    encoding="utf-8"
) as f:

    scaler = json.load(f)

assert config["window_size"] == 2

assert config["decision_threshold"] == 0.25

assert scaler["feature_order"] == [
    "Packet Length",
    "Payload Length",
    "TTL",
    "IAT"
]

assert scaler["iat_transform"] == "log1p"
assert scaler["iat_input_unit"] == "seconds"

mean = np.asarray(
    scaler["mean"],
    dtype=np.float64
).reshape(1, 4, 1)

std = np.asarray(
    scaler["std"],
    dtype=np.float64
).reshape(1, 4, 1)

assert (std > 0).all()


def preprocess(raw):

    x = raw.astype(
        np.float64,
        copy=True
    )

    x[:, 3, :] = np.log1p(
        x[:, 3, :] * scaler["iat_scale"]
    )

    x = (x - mean) / std

    return np.ascontiguousarray(
        x.astype(np.float32)
    )


# ONNX Runtime CPU oturumu

options = ort.SessionOptions()

options.intra_op_num_threads = 2
options.inter_op_num_threads = 1

options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

session = ort.InferenceSession(

    str(ROOT / config["model_file"]),

    sess_options=options,

    providers=["CPUExecutionProvider"]
)

print("Provider:", session.get_providers())

# Test verilerini yükle

with np.load(
    ROOT / "w2_test_raw.npz",
    allow_pickle=False
) as data:

    X_raw = data["X"]
    y = data["y"]
    protocol = data["protocol_id"]
    flow_ids = data["flow_id"]

with np.load(
    ROOT / "w2_reference_predictions.npz",
    allow_pickle=False
) as ref:

    assert np.array_equal(ref["y"], y)

    assert np.array_equal(
        ref["protocol_id"], protocol
    )

    assert np.array_equal(
        ref["flow_id"], flow_ids
    )

    reference_predictions = ref["predictions"]

    reference_logits = ref["logits"]

assert X_raw.shape == (285008, 4, 2)

# Çıkarım

outputs = []

start_time = time.perf_counter()

for start in range(0, len(X_raw), 4096):

    xb = preprocess(
        X_raw[start:start + 4096]
    )

    logits = session.run(
        [config["output_name"]],
        {config["input_name"]: xb}
    )[0]

    assert np.isfinite(logits).all()

    outputs.append(logits)

logits = np.concatenate(outputs)

elapsed = time.perf_counter() - start_time

predictions = (
    logits >= config["logit_threshold"]
).astype(np.uint8)

different = int(
    (predictions != reference_predictions).sum()
)

max_difference = float(
    np.abs(logits - reference_logits).max()
)

agreement = float(
    (predictions == reference_predictions).mean()
)

# Performans metrikleri

tn = int(((y == 0) & (predictions == 0)).sum())
fp = int(((y == 0) & (predictions == 1)).sum())
fn = int(((y == 1) & (predictions == 0)).sum())
tp = int(((y == 1) & (predictions == 1)).sum())

accuracy = (tn + tp) / len(y)

specificity = tn / (tn + fp)
recall = tp / (tp + fn)

balanced_accuracy = (
    specificity + recall
) / 2

attack_f1 = 2 * tp / (2 * tp + fp + fn)

benign_f1 = 2 * tn / (2 * tn + fp + fn)

macro_f1 = (attack_f1 + benign_f1) / 2

report = {
    "platform": platform.platform(),
    "onnxruntime_version": ort.__version__,
    "test_samples": len(y),
    "threshold": config["decision_threshold"],
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "macro_f1": macro_f1,
    "attack_recall": recall,
    "fpr": fp / (fp + tn),
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,
    "prediction_agreement": agreement,
    "different_predictions": different,
    "max_logit_difference": max_difference,
    "numerical_match": bool(
        np.allclose(
            logits,
            reference_logits,
            atol=1e-4,
            rtol=1e-4
        )
    ),
    "batch_pipeline_seconds": elapsed,
    "live_network_capture": False
}

print("\nTEST RESULTS")

for key, value in report.items():
    print(f"{key:28s}: {value}")

with open(
    ROOT / "kali_verification_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=4)

assert report["numerical_match"]

assert different == 0, (
    "Reference prediction mismatch!"
)

assert [tn, fp, fn, tp] == [
    12637, 170, 2, 272199
]

print("\nKALI LINUX VERIFICATION: PASS")
