
import json
import numpy as np

from pathlib import Path
from tcn_inference import TCNInference

BASE = Path(__file__).resolve().parent

engine = TCNInference()

print("=" * 65)
print("ASAMA 43 - MODEL VE VERI DAGILIMI ANALIZI")
print("=" * 65)

# 1. Bagimsiz test verilerini yukle.

with np.load(
    BASE / "w2_test_raw.npz",
    allow_pickle=False
) as data:

    print("NPZ keys:", data.files)

    X = data["X"]
    y = data["y"].reshape(-1)
    protocols = data["protocol_id"].reshape(-1)

assert X.shape == (285008, 4, 2)
assert len(y) == len(X)
assert len(protocols) == len(X)

print("Test shape:", X.shape)
print("Test dtype:", X.dtype)

# 2. Yeni inference modulunu tum test
#    verileri uzerinde dogrula.

predictions = []

for start in range(0, len(X), 4096):

    result = engine.predict(
        X[start:start + 4096]
    )

    predictions.append(
        result["predictions"]
    )

predictions = np.concatenate(predictions)

tn = int(np.sum((y == 0) & (predictions == 0)))
fp = int(np.sum((y == 0) & (predictions == 1)))
fn = int(np.sum((y == 1) & (predictions == 0)))
tp = int(np.sum((y == 1) & (predictions == 1)))

expected = [12637, 170, 2, 272199]
actual = [tn, fp, fn, tp]

print("\nYENI INFERENCE MODULU DOGRULAMASI")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

metrics_match = actual == expected

print("Confusion matrix match:", metrics_match)

# 3. Normal test trafiginin dagilimini incele.

def summarize(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "count": int(values.size),
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max())
    }


def summarize_windows(windows):

    return {
        "packet_length_bytes":
            summarize(windows[:, 0, :]),

        "payload_length_bytes":
            summarize(windows[:, 1, :]),

        "ttl":
            summarize(windows[:, 2, :]),

        "second_packet_iat_ms":
            summarize(
                windows[:, 3, 1].astype(
                    np.float64
                ) * 1000
            )
    }


report = {
    "test_confusion_matrix_match": metrics_match,

    "confusion_matrix": {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    },

    "reference_benign": {},

    "captured_windows": {},

    "model_modified": False,

    "threshold_modified": False,

    "scaler_modified": False,

    "ground_truth_live_available": False
}

for name, protocol_id in [
    ("TCP", 6),
    ("UDP", 17)
]:

    mask = (
        (y == 0)
        & (protocols == protocol_id)
    )

    windows = X[mask]

    if len(windows):

        report["reference_benign"][name] = (
            summarize_windows(windows)
        )

# 4. Kali'de yakalanan pencereleri incele.

with open(
    BASE / "flow_window_report.json",
    encoding="utf-8"
) as f:

    capture_report = json.load(f)

samples = capture_report["sample_windows"]

for protocol in ["TCP", "UDP"]:

    selected = [

        sample["features"]

        for sample in samples

        if sample["protocol"] == protocol
    ]

    if selected:

        windows = np.asarray(
            selected,
            dtype=np.float32
        )

        report["captured_windows"][protocol] = (
            summarize_windows(windows)
        )

# 5. Sonuclari kaydet.

print("\nVERI DAGILIMI KARSILASTIRMASI")

print(json.dumps(
    report,
    indent=4,
    allow_nan=False
))

with open(
    BASE / "distribution_audit_report.json",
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

if metrics_match:

    print("INFERENCE METRIC CHECK: PASS")

else:

    print("INFERENCE METRIC CHECK: FAIL")

print("DISTRIBUTION AUDIT: COMPLETED")
