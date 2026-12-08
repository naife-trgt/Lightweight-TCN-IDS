
import json
import numpy as np

from pathlib import Path
from scapy.all import IP, UDP, DNS, sniff

from flow_manager import FlowManager
from tcn_inference import TCNInference

BASE = Path(__file__).resolve().parent

INTERFACE = "eth0"
LOCAL_IP = "192.168.217.132"
DNS_SERVER = "192.168.217.2"

TEST_PORTS = set(range(45200, 45210))
CAPTURE_DURATION = 120

manager = FlowManager()
engine = TCNInference()

requests = {}
results = {}
invalid_ports = set()


def handle_packet(packet):

    if IP not in packet or DNS not in packet:
        return

    ip = packet[IP]
    udp = ip.payload

    if not isinstance(udp, UDP):
        return

    dns = packet[DNS]

    outgoing = (
        ip.src == LOCAL_IP
        and ip.dst == DNS_SERVER
        and udp.dport == 53
        and dns.qr == 0
    )

    incoming = (
        ip.src == DNS_SERVER
        and ip.dst == LOCAL_IP
        and udp.sport == 53
        and dns.qr == 1
    )

    if not outgoing and not incoming:
        return

    port = int(
        udp.sport if outgoing else udp.dport
    )

    if port not in TEST_PORTS:
        return

    if port in results or port in invalid_ports:
        return

    # DNS sorgusunu kaydet.

    if outgoing:

        if port in requests:

            invalid_ports.add(port)
            return

        requests[port] = int(dns.id)

        manager.process_packet(packet)

        return

    # DNS cevabini ilgili sorguyla eslestir.

    if port not in requests:
        return

    if requests[port] != int(dns.id):
        return

    if int(dns.rcode) != 0 or int(dns.tc) != 0:

        invalid_ports.add(port)
        return

    window = manager.process_packet(packet)

    if window is None:
        return

    output = engine.predict(
        window["window"]
    )

    prediction = int(
        output["predictions"][0]
    )

    label = (
        "DDoS" if prediction == 1
        else "BENIGN"
    )

    entry = {

        "local_port": port,

        "protocol": "UDP",

        "dns_transaction_id": int(dns.id),

        "dns_request_response_match": True,

        "dns_response_code": int(dns.rcode),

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
            output["pipeline_ms"],

        "raw_features":
            window["window"][0].tolist()
    }

    results[port] = entry

    print(
        f"Port: {port} | "
        f"DNS match: PASS | "
        f"Tahmin: {label} | "
        f"Skor: {entry['attack_score']:.6f} | "
        f"IAT: {entry['acquisition_ms']:.6f} ms",
        flush=True
    )


# -----------------------------------------------------
# CANLI TEST
# -----------------------------------------------------

print("=" * 65)
print("KONTROLLU UDP NORMAL TRAFIK TESTI")
print("=" * 65)

print("Interface:", INTERFACE)
print("Local IP:", LOCAL_IP)
print("DNS Server:", DNS_SERVER)
print("Test ports: 45200-45209")
print("Expected requests:", len(TEST_PORTS))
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


# -----------------------------------------------------
# SONUCLAR
# -----------------------------------------------------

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

count = len(entries)

report = {

    "expected_dns_requests":
        len(TEST_PORTS),

    "observed_dns_requests":
        len(requests),

    "classified_windows": count,

    "benign_predictions": benign,

    "ddos_predictions": ddos,

    "observed_false_alarm_rate": (
        ddos / count
        if count else None
    ),

    "mean_acquisition_ms": (
        float(np.mean([
            item["acquisition_ms"]
            for item in entries
        ]))
        if count else None
    ),

    "mean_pipeline_ms": (
        float(np.mean([
            item["pipeline_ms"]
            for item in entries
        ]))
        if count else None
    ),

    "missing_ports": sorted(
        TEST_PORTS - set(results)
    ),

    "invalid_ports":
        sorted(invalid_ports),

    "ground_truth_expected": "BENIGN",

    "dig_confirmation_required": True,

    "model_modified": False,

    "threshold_modified": False,

    "scaler_modified": False,

    "payload_content_saved": False,

    "source_flow_equivalence_verified": False,

    "results": entries
}

assert benign + ddos == count

print("\n" + "=" * 65)
print("KONTROLLU UDP TEST SONUCLARI")
print("=" * 65)

print(json.dumps(
    report,
    indent=4,
    allow_nan=False
))

with open(
    BASE / "controlled_udp_report.json",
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

if count == len(TEST_PORTS):

    print("UDP TEST COVERAGE: PASS")

else:

    print("UDP TEST COVERAGE: INCOMPLETE")

print("CONTROLLED UDP TEST: COMPLETED")
