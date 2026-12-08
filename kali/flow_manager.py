
# ============================================================
# ASAMA 41 - TCP/UDP AKIS VE PENCERE OLUSTURMA
# ============================================================

import argparse
import json
import time

from collections import Counter, OrderedDict

import numpy as np

from scapy.all import Ether, IP, TCP, UDP, sniff

from feature_extractor import (
    extract_packet,
    build_feature_vector,
    FEATURE_ORDER
)

WINDOW_SIZE = 2
IDLE_TIMEOUT = 60.0
MAX_FLOWS = 10000


# ------------------------------------------------------------
# 1. Cift yonlu akis anahtari
# ------------------------------------------------------------

def get_flow_key(packet):

    ip = packet[IP]
    transport = ip.payload

    endpoint_a = (
        str(ip.src),
        int(transport.sport)
    )

    endpoint_b = (
        str(ip.dst),
        int(transport.dport)
    )

    endpoints = tuple(
        sorted([endpoint_a, endpoint_b])
    )

    protocol = int(ip.proto)

    return (
        protocol,
        endpoints[0],
        endpoints[1]
    )


# ------------------------------------------------------------
# 2. Akis yoneticisi
# ------------------------------------------------------------

class FlowManager:

    def __init__(
        self,
        idle_timeout=IDLE_TIMEOUT,
        max_flows=MAX_FLOWS
    ):

        if idle_timeout <= 0 or max_flows < 1:
            raise ValueError("Invalid configuration")

        self.idle_timeout = idle_timeout
        self.max_flows = max_flows

        self.flows = OrderedDict()
        self.stats = Counter()

        self.next_flow_id = 0

    def new_flow(self, key, timestamp):

        if len(self.flows) >= self.max_flows:

            self.flows.popitem(last=False)

            self.stats["capacity_evictions"] += 1

        self.next_flow_id += 1

        state = {

            "flow_id": self.next_flow_id,

            "first_timestamp": timestamp,

            "last_timestamp": timestamp,

            "vectors": [],

            "window_created": False,

            "fin_directions": set()
        }

        self.flows[key] = state

        self.stats["flows_created"] += 1

        return state

    def process_packet(self, packet):

        self.stats["total_packets"] += 1

        try:

            record = extract_packet(packet)

        except ValueError as error:

            self.stats["skipped_packets"] += 1

            self.stats[str(error)] += 1

            return None

        self.stats["valid_packets"] += 1

        key = get_flow_key(packet)

        timestamp = record["timestamp"]

        transport = packet[IP].payload

        is_tcp = isinstance(transport, TCP)

        flags = (
            int(transport.flags)
            if is_tcp else 0
        )

        syn = bool(flags & 0x02)
        ack = bool(flags & 0x10)
        fin = bool(flags & 0x01)
        rst = bool(flags & 0x04)

        direction = (
            str(packet[IP].src),
            int(transport.sport)
        )

        state = self.flows.get(key)

        # Eski zaman damgalarini kabul etme.

        if state is not None:

            gap = (
                timestamp
                - state["last_timestamp"]
            )

            if gap < 0:

                self.stats["negative_iat_packets"] += 1

                return None

            # Hareketsizlik zaman asimi.

            if gap > self.idle_timeout:

                del self.flows[key]

                self.stats["timeout_resets"] += 1

                state = None

            # TCP kapanisindan sonra yeni SYN.

            elif (
                is_tcp
                and syn
                and not ack
                and state["fin_directions"]
            ):

                del self.flows[key]

                self.stats["tcp_session_resets"] += 1

                state = None

        if state is None:

            state = self.new_flow(
                key,
                timestamp
            )

        result = None

        # Her oturumda sadece ilk iki paketi kullan.

        if not state["window_created"]:

            previous_timestamp = (
                state["last_timestamp"]
                if state["vectors"]
                else None
            )

            vector = build_feature_vector(
                record,
                previous_timestamp
            )

            state["vectors"].append(vector)

            if len(state["vectors"]) == WINDOW_SIZE:

                # (2, 4) -> (4, 2)
                matrix = np.stack(
                    state["vectors"],
                    axis=1
                )

                # Model girisi: (1, 4, 2)
                window = np.ascontiguousarray(
                    matrix[np.newaxis, :, :]
                )

                assert window.shape == (1, 4, 2)
                assert window.dtype == np.float32
                assert np.isfinite(window).all()
                assert window[0, 3, 0] == 0
                assert window[0, 3, 1] >= 0

                state["window_created"] = True

                # Pencere olustuktan sonra
                # ozellikleri bellekte tutma.
                state["vectors"].clear()

                self.stats["windows_created"] += 1

                self.stats[
                    record["protocol"].lower()
                    + "_windows"
                ] += 1

                result = {

                    "flow_id": state["flow_id"],

                    "protocol": record["protocol"],

                    "window": window,

                    "acquisition_ms": (
                        timestamp
                        - state["first_timestamp"]
                    ) * 1000
                }

        else:

            self.stats[
                "packets_after_window"
            ] += 1

        state["last_timestamp"] = timestamp

        self.flows.move_to_end(key)

        # TCP oturum kapanis kontrolu.

        if is_tcp:

            if fin:

                state["fin_directions"].add(
                    direction
                )

            closed = (
                rst
                or (
                    ack
                    and not fin
                    and len(
                        state["fin_directions"]
                    ) == 2
                )
            )

            if closed:

                del self.flows[key]

                self.stats[
                    "tcp_sessions_closed"
                ] += 1

        return result


# ------------------------------------------------------------
# 3. Bellekte olusturulan test paketleri
# ------------------------------------------------------------

def make_packet(
    timestamp,
    protocol="TCP",
    reverse=False,
    sport=12345,
    dport=443,
    flags="A"
):

    src = "192.0.2.1"
    dst = "192.0.2.2"

    if reverse:

        src, dst = dst, src
        sport, dport = dport, sport

    transport = (
        TCP(
            sport=sport,
            dport=dport,
            flags=flags
        )
        if protocol == "TCP"
        else UDP(
            sport=sport,
            dport=dport
        )
    )

    packet = Ether(bytes(

        Ether(
            src="02:00:00:00:00:01",
            dst="02:00:00:00:00:02"
        )

        / IP(
            src=src,
            dst=dst,
            ttl=64
        )

        / transport
    ))

    packet.time = timestamp

    return packet


# ------------------------------------------------------------
# 4. Birim testleri
# ------------------------------------------------------------

def run_unit_tests():

    print("=" * 65)
    print("AKIS YONETIMI BIRIM TESTLERI")
    print("=" * 65)

    manager = FlowManager()

    p1 = make_packet(1000.0)
    p2 = make_packet(1000.001, reverse=True)

    assert get_flow_key(p1) == get_flow_key(p2)

    print("Cift yonlu akis anahtari: PASS")

    assert manager.process_packet(p1) is None

    result = manager.process_packet(p2)

    assert result is not None

    assert result["window"].shape == (1, 4, 2)

    print("Iki paketlik pencere: PASS")

    assert result["window"][0, 3, 0] == 0

    assert np.isclose(
        result["window"][0, 3, 1],
        0.001,
        atol=1e-8
    )

    print("Akis ici IAT: PASS")

    assert manager.process_packet(
        make_packet(1000.002)
    ) is None

    assert manager.stats["windows_created"] == 1

    print("Tekrarlanan pencere engelleme: PASS")

    assert manager.process_packet(
        make_packet(
            1000.003,
            protocol="UDP"
        )
    ) is None

    udp_result = manager.process_packet(
        make_packet(
            1000.004,
            protocol="UDP",
            reverse=True
        )
    )

    assert udp_result is not None

    assert udp_result["protocol"] == "UDP"

    print("TCP ve UDP ayrimi: PASS")

    assert manager.process_packet(
        make_packet(
            1000.005,
            sport=12346
        )
    ) is None

    print("Farkli portlarin ayrilmasi: PASS")

    assert manager.process_packet(
        make_packet(1061.0)
    ) is None

    assert manager.stats["timeout_resets"] == 1

    result = manager.process_packet(
        make_packet(1061.001)
    )

    assert result is not None

    print("Zaman asimi ve yeni pencere: PASS")

    assert manager.process_packet(
        make_packet(1060.0)
    ) is None

    assert manager.stats[
        "negative_iat_packets"
    ] == 1

    print("Negatif IAT engelleme: PASS")

    manager.process_packet(
        make_packet(
            1061.002,
            flags="R"
        )
    )

    assert get_flow_key(
        make_packet(1061.003)
    ) not in manager.flows

    assert manager.process_packet(
        make_packet(1061.004)
    ) is None

    print("TCP oturum kapanisi: PASS")

    small = FlowManager(max_flows=2)

    for port in [10001, 10002, 10003]:

        small.process_packet(
            make_packet(
                2000.0,
                sport=port
            )
        )

    assert len(small.flows) == 2

    assert small.stats[
        "capacity_evictions"
    ] == 1

    print("Bellek kapasitesi siniri: PASS")

    print("\nTUM BIRIM TESTLERI BASARILI")


# ------------------------------------------------------------
# 5. Canli pencere olusturma testi
# ------------------------------------------------------------

def run_live_test(interface, duration):

    manager = FlowManager()

    sample_windows = []

    acquisition_sum = 0.0
    acquisition_max = 0.0

    def handle_packet(packet):

        nonlocal acquisition_sum
        nonlocal acquisition_max

        result = manager.process_packet(packet)

        if result is None:
            return

        acquisition_ms = result["acquisition_ms"]

        acquisition_sum += acquisition_ms

        acquisition_max = max(
            acquisition_max,
            acquisition_ms
        )

        # Sadece ilk 10 pencereyi sakla.
        # IP adresi veya payload icerigi saklanmaz.

        if len(sample_windows) < 10:

            sample = {

                "flow_id": result["flow_id"],

                "protocol": result["protocol"],

                "shape": list(
                    result["window"].shape
                ),

                "features":
                    result["window"][0].tolist(),

                "acquisition_ms":
                    acquisition_ms
            }

            sample_windows.append(sample)

            print(
                f"\nAkis: {result['flow_id']} | "
                f"{result['protocol']} | "
                f"IAT: {acquisition_ms:.6f} ms"
            )

            print(result["window"][0])

    print("\n" + "=" * 65)
    print("CANLI AKIS VE PENCERE TESTI")
    print("=" * 65)

    print("Interface:", interface)
    print("Duration:", duration)
    print("Window size:", WINDOW_SIZE)

    start = time.perf_counter()

    sniff(
        iface=interface,
        prn=handle_packet,
        store=False,
        promisc=False,
        timeout=duration
    )

    elapsed = time.perf_counter() - start

    stats = manager.stats

    assert stats["total_packets"] == (
        stats["valid_packets"]
        + stats["skipped_packets"]
    )

    assert stats["windows_created"] == (
        stats["tcp_windows"]
        + stats["udp_windows"]
    )

    assert len(manager.flows) <= MAX_FLOWS

    count = stats["windows_created"]

    report = {

        "interface": interface,

        "capture_seconds": elapsed,

        "window_size": WINDOW_SIZE,

        "feature_order": FEATURE_ORDER,

        "window_shape": [1, 4, 2],

        "idle_timeout_seconds": IDLE_TIMEOUT,

        "max_flows": MAX_FLOWS,

        "total_packets":
            stats["total_packets"],

        "valid_packets":
            stats["valid_packets"],

        "skipped_packets":
            stats["skipped_packets"],

        "flows_created":
            stats["flows_created"],

        "windows_created": count,

        "tcp_windows":
            stats["tcp_windows"],

        "udp_windows":
            stats["udp_windows"],

        "packets_after_window":
            stats["packets_after_window"],

        "negative_iat_packets":
            stats["negative_iat_packets"],

        "timeout_resets":
            stats["timeout_resets"],

        "capacity_evictions":
            stats["capacity_evictions"],

        "tcp_sessions_closed":
            stats["tcp_sessions_closed"],

        "tracked_flows_at_end":
            len(manager.flows),

        "mean_acquisition_ms": (
            acquisition_sum / count
            if count else None
        ),

        "max_acquisition_ms": (
            acquisition_max
            if count else None
        ),

        "source_flow_equivalence_verified": False,

        "model_inference_used": False,

        "payload_content_saved": False,

        "sample_windows": sample_windows
    }

    print("\n" + "=" * 65)
    print("AKIS VE PENCERE TEST SONUCLARI")
    print("=" * 65)

    print(json.dumps(
        report,
        indent=4,
        allow_nan=False
    ))

    with open(
        "flow_window_report.json",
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

    if count > 0:

        print("CANLI PENCERE OLUSTURMA: PASS")

    else:

        print("HENUZ TAM PENCERE OLUSMADI")


# ------------------------------------------------------------
# 6. Program girisi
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
