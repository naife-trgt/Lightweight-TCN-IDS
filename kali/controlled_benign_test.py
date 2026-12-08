
import json
from pathlib import Path

from scapy.all import IP, TCP, sniff

from flow_manager import FlowManager, get_flow_key
from tcn_inference import TCNInference


BASE = Path(__file__).resolve().parent

INTERFACE = "eth0"
LOCAL_IP = "192.168.217.132"

TEST_PORTS = set(range(45100, 45110))
CAPTURE_DURATION = 120

manager = FlowManager()
engine = TCNInference()

observed_connections = {}
results = {}


def handle_packet(packet):

    if IP not in packet:
        return

    ip = packet[IP]
    tcp = ip.payload

    if not isinstance(tcp, TCP):
        return

    # Yalnizca belirlenen test baglantilarini izle.

    if ip.src == LOCAL_IP:

        local_port = int(tcp.sport)

        outgoing = True

    elif ip.dst == LOCAL_IP:

        local_port = int(tcp.dport)

        outgoing = False

    else:
        return

    if local_port not in TEST_PORTS:
        return

    if local_port in results:
        return

    key = get_flow_key(packet)

    flags = int(tcp.flags)

    syn = bool(flags & 0x02)
    ack = bool(flags & 0x10)

    # Baglantinin ilk giden SYN paketini gozlemle.

    if outgoing and syn and not ack:

        observed_connections.setdefault(
            local_port,
            key
        )

    if observed_connections.get(local_port) != key:
        return

    window = manager.process_packet(packet)

    if window is None:
        return

    output = engine.predict(window["window"])

    prediction = int(output["predictions"][0])

    label = "DDoS" if prediction == 1 else "BENIGN"

    result = {
        "local_port": local_port,

        "protocol": "TCP",

        "prediction": label,

        "attack_score": float(
            output["probabilities"][0]
        ),

        "logit": float(
            output["logits"][0]
        ),

        "acquisition_ms":
            window["acquisition_ms"],

        "pipeline_ms":
            output["pipeline_ms"]
    }

    results[local_port] = result

    print(
        f"Port: {local_port} | "
        f"Tahmin: {label} | "
        f"Skor: {result['attack_score']:.6f} | "
        f"IAT: {result['acquisition_ms']:.6f} ms",
        flush=True
    )


print("=" * 65)
print("KONTROLLU NORMAL TRAFIK TESTI")
print("=" * 65)

print("Interface:", INTERFACE)
print("Local IP:", LOCAL_IP)
print("Beklenen baglanti sayisi:", len(TEST_PORTS))
print("Test portlari: 45100-45109")
print("Paket yakalama basladi...", flush=True)

try:

    sniff(
        iface=INTERFACE,

        prn=handle_packet,

        store=False,

        promisc=False,

        timeout=CAPTURE_DURATION,

        stop_filter=lambda packet: (
            len(results) == len(TEST_PORTS)
        )
    )

except KeyboardInterrupt:

    print("\nTest kullanici tarafindan durduruldu.")


entries = [
    results[port]
    for port in sorted(results)
]

benign = sum(
    item["prediction"] == "BENIGN"
    for item in entries
)

ddos = sum(
    item["prediction"] == "DDoS"
    for item in entries
)

report = {

    "expected_connections": len(TEST_PORTS),

    "observed_connections":
        len(observed_connections),

    "classified_windows": len(entries),

    "benign_predictions": benign,

    "ddos_predictions": ddos,

    "missing_ports": sorted(
        TEST_PORTS - set(results)
    ),

    "ground_truth_expected": "BENIGN",

    "curl_confirmation_required": True,

    "model_modified": False,

    "threshold_modified": False,

    "scaler_modified": False,

    "payload_content_saved": False,

    "results": entries
}

assert benign + ddos == len(entries)

print("\n" + "=" * 65)
print("KONTROLLU NORMAL TRAFIK SONUCLARI")
print("=" * 65)

print(json.dumps(
    report,
    indent=4,
    allow_nan=False
))

with open(
    BASE / "controlled_benign_report.json",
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
print("CONTROLLED BENIGN TEST: COMPLETED")
