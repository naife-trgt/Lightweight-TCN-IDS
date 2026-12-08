
# ============================================================
# ASAMA 40 - PAKET OZELLIK CIKARIM MODULU
# ============================================================

import math
import json
import argparse

from collections import Counter

import numpy as np

from scapy.all import (
    Ether, IP, TCP, UDP, Raw, sniff
)

FEATURE_ORDER = [
    "Packet Length",
    "Payload Length",
    "TTL",
    "IAT"
]


# ------------------------------------------------------------
# 1. Paket ozelliklerini cikar
# ------------------------------------------------------------

def extract_packet(packet):

    if IP not in packet:
        raise ValueError("non_ipv4")

    ip = packet[IP]

    # Parcalanmis paketleri bu prototipte kullanma.
    if ip.frag != 0 or ip.flags.MF:
        raise ValueError("fragmented_packet")

    transport = ip.payload

    if isinstance(transport, TCP):

        protocol = "TCP"
        protocol_id = 6

    elif isinstance(transport, UDP):

        protocol = "UDP"
        protocol_id = 17

    else:

        raise ValueError("unsupported_transport")

    packet_length = len(packet)

    payload_length = len(
        bytes(transport.payload)
    )

    ttl = int(ip.ttl)

    timestamp = float(packet.time)

    ip_length = int(ip.len)

    if not math.isfinite(timestamp):
        raise ValueError("invalid_timestamp")

    if len(bytes(ip)) < ip_length:
        raise ValueError("truncated_ip_packet")

    if not 0 <= ttl <= 255:
        raise ValueError("invalid_ttl")

    if not 0 <= payload_length <= packet_length:
        raise ValueError("invalid_payload_length")

    return {
        "protocol": protocol,
        "protocol_id": protocol_id,
        "packet_length": packet_length,
        "payload_length": payload_length,
        "ttl": ttl,
        "timestamp": timestamp,
        "ip_length": ip_length
    }


# ------------------------------------------------------------
# 2. Tek paket icin dort ozellik
# ------------------------------------------------------------

def build_feature_vector(record, previous_timestamp=None):

    if previous_timestamp is None:

        iat = 0.0

    else:

        iat = (
            record["timestamp"]
            - previous_timestamp
        )

        if iat < 0:
            raise ValueError("negative_iat")

    vector = np.array([

        record["packet_length"],

        record["payload_length"],

        record["ttl"],

        iat

    ], dtype=np.float32)

    if not np.isfinite(vector).all():

        raise ValueError("non_finite_features")

    return vector


# ------------------------------------------------------------
# 3. Sentetik paketlerle birim testleri
# ------------------------------------------------------------

def run_unit_tests():

    print("=" * 65)
    print("OZELLIK CIKARIM BIRIM TESTLERI")
    print("=" * 65)

    # Paketler sadece bellekte olusturulur.
    # Ag uzerinden gonderilmez.

    tcp_packet = Ether(bytes(
        Ether()
        / IP(
            src="192.0.2.1",
            dst="192.0.2.2",
            ttl=64
        )
        / TCP(sport=12345, dport=443)
        / Raw(b"TESTDATA")
    ))

    tcp_packet.time = 1000.0

    tcp_record = extract_packet(tcp_packet)

    assert tcp_record["packet_length"] == 62
    assert tcp_record["payload_length"] == 8
    assert tcp_record["ttl"] == 64
    assert tcp_record["protocol_id"] == 6

    print("TCP ozellik testi: PASS")

    udp_packet = Ether(bytes(
        Ether()
        / IP(
            src="192.0.2.1",
            dst="192.0.2.2",
            ttl=128
        )
        / UDP(sport=12345, dport=54321)
        / Raw(b"TESTDATA")
    ))

    udp_packet.time = 1000.001

    udp_record = extract_packet(udp_packet)

    assert udp_record["packet_length"] == 50
    assert udp_record["payload_length"] == 8
    assert udp_record["ttl"] == 128
    assert udp_record["protocol_id"] == 17

    print("UDP ozellik testi: PASS")

    vector1 = build_feature_vector(tcp_record)

    assert vector1.dtype == np.float32
    assert vector1.shape == (4,)
    assert vector1[3] == 0

    print("Ilk paket IAT testi: PASS")

    vector2 = build_feature_vector(
        udp_record,
        previous_timestamp=1000.0
    )

    assert np.isclose(
        vector2[3],
        0.001,
        atol=1e-8
    )

    print("IAT hesaplama testi: PASS")

    assert np.array_equal(
        vector1[:3],
        [62, 8, 64]
    )

    assert np.array_equal(
        vector2[:3],
        [50, 8, 128]
    )

    print("Ozellik sirasi testi: PASS")

    try:

        build_feature_vector(
            tcp_record,
            previous_timestamp=1001.0
        )

    except ValueError:

        print("Negatif IAT kontrolu: PASS")

    else:

        raise AssertionError(
            "Negatif IAT kabul edildi!"
        )

    print("\nTUM BIRIM TESTLERI BASARILI")


# ------------------------------------------------------------
# 4. Canli ozellik cikarma testi
# ------------------------------------------------------------

def run_live_test(interface, duration):

    stats = Counter()

    records = []

    def process_packet(packet):

        stats["total_packets"] += 1

        try:

            record = extract_packet(packet)

        except ValueError as error:

            stats["skipped_packets"] += 1
            stats[str(error)] += 1

            return

        stats["valid_packets"] += 1

        stats[
            record["protocol"].lower() + "_packets"
        ] += 1

        # Butun uygun paketlerde MTU kontrolu.
        if record["ip_length"] > 1500:

            stats["ip_length_above_mtu"] += 1

        records.append(record)

        if len(records) <= 20:

            print(
                f"Paket: {len(records):3d} | "
                f"{record['protocol']:3s} | "
                f"Length: "
                f"{record['packet_length']:5d} | "
                f"Payload: "
                f"{record['payload_length']:5d} | "
                f"TTL: {record['ttl']:3d}",
                flush=True
            )

    print("\n" + "=" * 65)
    print("CANLI OZELLIK CIKARIM TESTI")
    print("=" * 65)

    print("Interface:", interface)
    print("Duration:", duration)

    sniff(

        iface=interface,

        prn=process_packet,

        store=False,

        promisc=False,

        timeout=duration
    )

    assert stats["total_packets"] == (
        stats["valid_packets"]
        + stats["skipped_packets"]
    )

    report = {

        "interface": interface,

        "duration_seconds": duration,

        "feature_order": FEATURE_ORDER,

        "total_packets":
            stats["total_packets"],

        "valid_packets":
            stats["valid_packets"],

        "skipped_packets":
            stats["skipped_packets"],

        "tcp_packets":
            stats["tcp_packets"],

        "udp_packets":
            stats["udp_packets"],

        "ip_length_above_mtu":
            stats["ip_length_above_mtu"],

        "skip_reasons": {
            key: stats[key]
            for key in [
                "non_ipv4",
                "fragmented_packet",
                "unsupported_transport",
                "truncated_ip_packet",
                "invalid_timestamp",
                "invalid_ttl",
                "invalid_payload_length"
            ]
        },

        "feature_summary": {},

        "payload_content_saved": False,

        "model_inference_used": False,

        "live_flow_iat_calculated": False
    }

    if records:

        for key in [
            "packet_length",
            "payload_length",
            "ttl",
            "ip_length"
        ]:

            values = np.array([
                record[key]
                for record in records
            ])

            report["feature_summary"][key] = {

                "min": int(values.min()),

                "max": int(values.max()),

                "mean": float(values.mean())
            }

        report["zero_payload_packets"] = sum(

            record["payload_length"] == 0

            for record in records
        )

    print("\n" + "=" * 65)
    print("NIHAI OZELLIK CIKARIM SONUCLARI")
    print("=" * 65)

    print(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        )
    )

    with open(
        "feature_extraction_report.json",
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

    if records:

        print("CANLI OZELLIK CIKARIMI: PASS")

    else:

        print("UYGUN PAKET GOZLEMLENMEDI")


# ------------------------------------------------------------
# 5. Program girisi
# ------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true"
    )

    parser.add_argument(
        "--interface",
        default="eth0"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=30
    )

    args = parser.parse_args()

    run_unit_tests()

    if args.live:

        run_live_test(
            args.interface,
            args.duration
        )

