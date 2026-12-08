
# ============================================================
# ASAMA 42 - NORMALIZASYON VE ONNX TCN SINIFLANDIRMA
# ============================================================

import json
import time

from pathlib import Path

import numpy as np
import onnxruntime as ort

from feature_extractor import FEATURE_ORDER


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "lightweight_tcn_w2.onnx"
SCALER_PATH = BASE_DIR / "w2_scaler.json"

THRESHOLD = 0.25

LOGIT_THRESHOLD = float(
    np.log(THRESHOLD / (1.0 - THRESHOLD))
)


# ------------------------------------------------------------
# 1. TCN siniflandirma sinifi
# ------------------------------------------------------------

class TCNInference:

    def __init__(self):

        with open(
            SCALER_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            self.scaler = json.load(f)

        assert self.scaler["feature_order"] == FEATURE_ORDER

        assert self.scaler["fit_split"] == "TRAIN"

        assert self.scaler["iat_input_unit"] == "seconds"

        assert self.scaler["iat_scale"] == 1000000

        assert self.scaler["iat_transform"] == "log1p"

        self.mean = np.asarray(
            self.scaler["mean"],
            dtype=np.float64
        ).reshape(1, 4, 1)

        self.std = np.asarray(
            self.scaler["std"],
            dtype=np.float64
        ).reshape(1, 4, 1)

        assert np.isfinite(self.mean).all()
        assert np.isfinite(self.std).all()
        assert (self.std > 0).all()

        options = ort.SessionOptions()

        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1

        start = time.perf_counter_ns()

        self.session = ort.InferenceSession(

            str(MODEL_PATH),

            sess_options=options,

            providers=[
                "CPUExecutionProvider"
            ]
        )

        self.session_load_ms = (
            time.perf_counter_ns() - start
        ) / 1e6

        model_input = self.session.get_inputs()[0]

        self.input_name = model_input.name

        self.output_name = (
            self.session.get_outputs()[0].name
        )

        assert self.input_name == "packet_window"
        assert model_input.shape[1:] == [4, 2]
        assert model_input.type == "tensor(float)"


    # --------------------------------------------------------
    # 2. Normalizasyon
    # --------------------------------------------------------

    def normalize(self, raw_window):

        raw = np.asarray(
            raw_window,
            dtype=np.float32
        )

        if (
            raw.ndim != 3
            or raw.shape[1:] != (4, 2)
            or raw.shape[0] == 0
        ):

            raise ValueError(
                "Beklenen boyut: (N, 4, 2)"
            )

        if not np.isfinite(raw).all():

            raise ValueError(
                "Non-finite input"
            )

        if (raw < 0).any():

            raise ValueError(
                "Negative raw feature"
            )

        if not (raw[:, 3, 0] == 0).all():

            raise ValueError(
                "First IAT must be zero"
            )

        # Colab ile ayni sayisal islem sirasi.

        transformed = raw.astype(
            np.float64,
            copy=True
        )

        transformed[:, 3, :] = np.log1p(

            transformed[:, 3, :]
            * 1000000.0
        )

        normalized = (

            transformed - self.mean

        ) / self.std

        normalized = np.ascontiguousarray(

            normalized,

            dtype=np.float32
        )

        assert np.isfinite(normalized).all()

        return normalized


    # --------------------------------------------------------
    # 3. Model tahmini
    # --------------------------------------------------------

    def predict(self, raw_window):

        start = time.perf_counter_ns()

        normalized = self.normalize(
            raw_window
        )

        normalization_end = (
            time.perf_counter_ns()
        )

        logits = self.session.run(

            [self.output_name],

            {
                self.input_name: normalized
            }

        )[0].reshape(-1)

        inference_end = (
            time.perf_counter_ns()
        )

        assert logits.size == normalized.shape[0]
        assert np.isfinite(logits).all()

        logits64 = logits.astype(np.float64)

        # Sayisal olarak kararli sigmoid.

        probabilities = np.exp(
            -np.logaddexp(0.0, -logits64)
        )

        predictions = (

            logits64 >= LOGIT_THRESHOLD

        ).astype(np.uint8)

        end = time.perf_counter_ns()

        return {

            "logits": logits,

            "probabilities": probabilities,

            "predictions": predictions,

            "normalization_ms": (
                normalization_end - start
            ) / 1e6,

            "inference_ms": (
                inference_end
                - normalization_end
            ) / 1e6,

            "pipeline_ms": (
                end - start
            ) / 1e6
        }


# ------------------------------------------------------------
# 4. Birim testleri
# ------------------------------------------------------------

def run_unit_tests(engine):

    print("=" * 65)
    print("TCN INFERENCE BIRIM TESTLERI")
    print("=" * 65)

    raw = np.array([

        [
            [74, 60],
            [0, 2],
            [64, 128],
            [0, 0.001]
        ]

    ], dtype=np.float32)

    original = raw.copy()

    normalized = engine.normalize(raw)

    assert normalized.shape == (1, 4, 2)
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()

    print("Normalizasyon boyut ve tip testi: PASS")

    assert np.array_equal(raw, original)

    print("Ham verinin korunmasi: PASS")

    expected_iat = (

        np.log1p(float(raw[0, 3, 1]) * 1e6)

        - engine.mean[0, 3, 0]

    ) / engine.std[0, 3, 0]

    np.testing.assert_allclose(

        normalized[0, 3, 1],

        expected_iat,

        atol=1e-6,

        rtol=1e-6
    )

    print("IAT donusum testi: PASS")

    try:

        engine.normalize(
            np.zeros((1, 2, 4))
        )

    except ValueError:

        print("Hatali boyut kontrolu: PASS")

    else:

        raise AssertionError(
            "Invalid shape accepted"
        )

    negative = raw.copy()
    negative[0, 3, 1] = -1

    try:

        engine.normalize(negative)

    except ValueError:

        print("Negatif deger kontrolu: PASS")

    else:

        raise AssertionError(
            "Negative IAT accepted"
        )

    result = engine.predict(raw)

    assert result["predictions"].shape == (1,)

    assert (
        (result["probabilities"] >= 0)
        & (result["probabilities"] <= 1)
    ).all()

    print("ONNX model cikti testi: PASS")

    batch = np.repeat(raw, 4, axis=0)

    batch_result = engine.predict(batch)

    np.testing.assert_allclose(

        batch_result["logits"],

        np.repeat(result["logits"], 4),

        rtol=1e-4,

        atol=1e-4
    )

    assert (

        batch_result["predictions"]

        == result["predictions"][0]

    ).all()

    print("Tekli ve toplu tahmin uyumu: PASS")

    print("\nTUM BIRIM TESTLERI BASARILI")


# ------------------------------------------------------------
# 5. Gercek agdan kaydedilen pencerelerin testi
# ------------------------------------------------------------

def test_recorded_windows(engine):

    report_path = (

        BASE_DIR / "flow_window_report.json"
    )

    with open(
        report_path,
        "r",
        encoding="utf-8"
    ) as f:

        flow_report = json.load(f)

    samples = flow_report["sample_windows"]

    if not samples:

        raise RuntimeError(
            "Recorded window not found"
        )

    raw_batch = np.asarray(

        [
            sample["features"]
            for sample in samples
        ],

        dtype=np.float32
    )

    batch_result = engine.predict(
        raw_batch
    )

    # Zaman olcumunden once modeli isit.

    for _ in range(100):

        engine.predict(raw_batch[:1])

    results = []

    print("\n" + "=" * 65)
    print("KAYITLI GERCEK AG PENCERELERININ TESTI")
    print("=" * 65)

    for i, sample in enumerate(samples):

        result = engine.predict(

            raw_batch[i:i+1]
        )

        np.testing.assert_allclose(

            result["logits"][0],

            batch_result["logits"][i],

            atol=1e-4,

            rtol=1e-4
        )

        prediction = int(
            result["predictions"][0]
        )

        assert prediction == int(
            batch_result["predictions"][i]
        )

        label = (
            "DDoS"
            if prediction == 1
            else "BENIGN"
        )

        probability = float(
            result["probabilities"][0]
        )

        entry = {

            "flow_id": sample["flow_id"],

            "protocol": sample["protocol"],

            "prediction": label,

            "attack_probability": probability,

            "logit": float(
                result["logits"][0]
            ),

            "acquisition_ms":
                sample["acquisition_ms"],

            "normalization_ms":
                result["normalization_ms"],

            "inference_ms":
                result["inference_ms"],

            "pipeline_ms":
                result["pipeline_ms"]
        }

        results.append(entry)

        print(

            f"Akis: {entry['flow_id']} | "

            f"{entry['protocol']} | "

            f"Tahmin: {label} | "

            f"Skor: {probability:.6f} | "

            f"Pipeline: "
            f"{entry['pipeline_ms']:.6f} ms"
        )

    report = {

        "model": MODEL_PATH.name,

        "provider":
            engine.session.get_providers(),

        "onnxruntime_version":
            ort.__version__,

        "threshold": THRESHOLD,

        "logit_threshold": LOGIT_THRESHOLD,

        "session_load_ms":
            engine.session_load_ms,

        "tested_windows": len(results),

        "benign_predictions": sum(

            r["prediction"] == "BENIGN"
            for r in results
        ),

        "ddos_predictions": sum(

            r["prediction"] == "DDoS"
            for r in results
        ),

        "mean_pipeline_ms": float(

            np.mean([
                r["pipeline_ms"]
                for r in results
            ])
        ),

        "batch_single_agreement": True,

        "source_flow_equivalence_verified": False,

        "ground_truth_available": False,

        "live_network_capture": False,

        "results": results
    }

    print("\n" + "=" * 65)
    print("NIHAI TCN SINIFLANDIRMA SONUCLARI")
    print("=" * 65)

    print(json.dumps(

        report,

        indent=4,

        allow_nan=False
    ))

    with open(

        BASE_DIR / "tcn_inference_report.json",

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

    print("TCN INFERENCE ENTEGRASYONU: PASS")


# ------------------------------------------------------------
# 6. Program girisi
# ------------------------------------------------------------

if __name__ == "__main__":

    engine = TCNInference()

    run_unit_tests(engine)

    test_recorded_windows(engine)
