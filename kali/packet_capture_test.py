
# =====================================================
# ASAMA 38 - CANLI PAKET YAKALAMA TESTI
# =====================================================

from scapy.all import sniff, IP, TCP, UDP
from collections import Counter
import time
import json

INTERFACE = "eth0"
CAPTURE_DURATION = 30

stats = Counter({
    "total_packets": 0,
    "ipv4_packets": 0,
    "tcp_packets": 0,
    "udp_packets": 0,
    "other_packets": 0
})


def process_packet(packet):

    stats["total_packets"] += 1

    if IP not in packet:
        stats["other_packets"] += 1
        return

    stats["ipv4_packets"] += 1

    ip = packet[IP]
    transport = ip.payload

    if isinstance(transport, TCP):

        protocol = "TCP"
        stats["tcp_packets"] += 1

    elif isinstance(transport, UDP):

        protocol = "UDP"
        stats["udp_packets"] += 1

    else:

        stats["other_packets"] += 1
        return

    # Yalnizca ilk 20 TCP/UDP paketini goster.
    number = (
        stats["tcp_packets"]
        + stats["udp_packets"]
    )

    if number <= 20:

        print(
            f"Paket: {number:3d} | "
            f"Protokol: {protocol:3s} | "
            f"Captured Length: {len(packet):5d} | "
            f"IP Length: {ip.len:5d} | "
            f"TTL: {ip.ttl:3d}",
            flush=True
        )


print("=" * 70)
print("CANLI PAKET YAKALAMA TESTI")
print("=" * 70)

print("Ag arayuzu:", INTERFACE)
print("Test suresi:", CAPTURE_DURATION, "saniye")
print("Paket yakalama basladi...\n")

start = time.perf_counter()

try:

    sniff(
        iface=INTERFACE,
        prn=process_packet,
        store=False,
        promisc=False,
        timeout=CAPTURE_DURATION
    )

except KeyboardInterrupt:

    print("\nTest kullanici tarafindan durduruldu.")

elapsed = time.perf_counter() - start

report = {
    "interface": INTERFACE,
    "capture_seconds": elapsed,
    **dict(stats),
    "observed_packets_per_second":
        stats["total_packets"] / max(elapsed, 1e-9),
    "model_inference_used": False,
    "packet_payload_saved": False
}

print("\n" + "=" * 70)
print("PAKET YAKALAMA SONUCLARI")
print("=" * 70)

for key, value in report.items():

    print(f"{key:30s}: {value}")

assert stats["total_packets"] == (
    stats["tcp_packets"]
    + stats["udp_packets"]
    + stats["other_packets"]
)

with open(
    "packet_capture_test_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(report, f, indent=4)

print("\nRapor kaydedildi.")

if stats["tcp_packets"] + stats["udp_packets"] > 0:

    print("PAKET YAKALAMA TESTI: BASARILI")

else:

    print("HENUZ TCP/UDP TRAFIGI GOZLEMLENMEDI.")

print("=" * 70)

