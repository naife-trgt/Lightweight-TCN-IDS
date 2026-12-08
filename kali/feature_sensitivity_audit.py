
import json
import numpy as np

from pathlib import Path
from tcn_inference import TCNInference

BASE = Path(__file__).resolve().parent

engine = TCNInference()

print("=" * 65)
print("ASAMA 44 - OZELLIK DUYARLILIK ANALIZI")
print("=" * 65)

# -----------------------------------------------------
# 1. Referans veriler
# -----------------------------------------------------

with np.load(
    BASE / "w2_test_raw.npz",
    allow_pickle=False
) as data:

    X = data["X"]
    y = data["y"].reshape(-1)
    protocols = data["protocol_id"].reshape(-1)

assert X.shape == (285008, 4, 2)

with open(
    BASE / "flow_window_report.json",
    encoding="utf-8"
) as f:

    capture = json.load(f)

samples = capture["sample_windows"]

assert len(samples) > 0

groups = {
    "Length_and_Payload": [0, 1],
    "TTL": [2],
    "IAT": [3]
}

results = []

# -----------------------------------------------------
# 2. Referans ozelliklerle duyarlilik analizi
# -----------------------------------------------------

for sample in samples:

    protocol = sample["protocol"]

    protocol_id = 6 if protocol == "TCP" else 17

    reference = X[
        (y == 0)
        & (protocols == protocol_id)
    ]

    assert len(reference) > 0

    raw = np.asarray(
        sample["features"],
        dtype=np.float32
    ).reshape(1, 4, 2)

    original = raw.copy()

    baseline = engine.predict(raw)

    baseline_logit = float(
        baseline["logits"][0]
    )

    print("\n" + "-" * 65)

    print("Akis:", sample["flow_id"])
    print("Protokol:", protocol)
    print("Referans sayisi:", len(reference))
    print("Orijinal logit:", baseline_logit)

    entry = {
        "flow_id": sample["flow_id"],
        "protocol": protocol,
        "reference_count": len(reference),
        "baseline_logit": baseline_logit,
        "feature_groups": {}
    }

    for name, indices in groups.items():

        # Yalnizca analiz icin gecici veri kopyasi.
        diagnostic = np.repeat(
            raw,
            len(reference),
            axis=0
        )

        diagnostic[:, indices, :] = (
            reference[:, indices, :]
        )

        changes = []

        for start in range(
            0, len(diagnostic), 4096
        ):

            output = engine.predict(
                diagnostic[start:start + 4096]
            )

            changes.append(
                output["logits"].astype(
                    np.float64
                ) - baseline_logit
            )

        changes = np.concatenate(changes)

        summary = {
            "median_logit_change":
                float(np.median(changes)),

            "mean_logit_change":
                float(changes.mean()),

            "median_absolute_change":
                float(np.median(
                    np.abs(changes)
                )),

            "p25_logit_change":
                float(np.percentile(
                    changes, 25
                )),

            "p75_logit_change":
                float(np.percentile(
                    changes, 75
                ))
        }

        entry["feature_groups"][name] = summary

        print(
            f"{name:22s} | "
            f"Median change: "
            f"{summary['median_logit_change']:+.6f} | "
            f"Median absolute: "
            f"{summary['median_absolute_change']:.6f}"
        )

    assert np.array_equal(raw, original)

    results.append(entry)

# -----------------------------------------------------
# 3. Genel duyarlilik ozeti
# -----------------------------------------------------

overall = {}

for name in groups:

    overall[name] = float(
        np.mean([
            result["feature_groups"][name][
                "median_absolute_change"
            ]
            for result in results
        ])
    )

ranking = sorted(
    overall.items(),
    key=lambda item: item[1],
    reverse=True
)

print("\n" + "=" * 65)
print("GENEL OZELLIK DUYARLILIK SIRALAMASI")
print("=" * 65)

for rank, (name, value) in enumerate(
    ranking, start=1
):

    print(
        f"{rank}. {name:22s}: "
        f"{value:.6f}"
    )

# -----------------------------------------------------
# 4. Rapor
# -----------------------------------------------------

report = {
    "analysis_type":
        "offline_feature_sensitivity",

    "captured_window_count":
        len(results),

    "reference_split":
        "TEST",

    "reference_label":
        "BENIGN",

    "feature_group_sensitivity":
        overall,

    "results":
        results,

    "synthetic_diagnostic_only":
        True,

    "model_modified":
        False,

    "threshold_modified":
        False,

    "scaler_modified":
        False,

    "original_data_modified":
        False,

    "live_network_capture":
        False,

    "external_generalization_verified":
        False
}

with open(
    BASE / "feature_sensitivity_report.json",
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

print("FEATURE SENSITIVITY AUDIT: COMPLETED")
