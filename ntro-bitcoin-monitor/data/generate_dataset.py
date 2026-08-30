"""
Research-grade synthetic Bitcoin investigation dataset generator (v2).
Implements the design in dataset_design_spec.md:
  - 6 wallet types (personal, merchant, exchange, mining_pool, otc_broker, criminal)
  - 8 criminal typologies (fan_in, fan_out, peeling_chain, mixer,
    rapid_passthrough, circular, dormant_activation, structuring)
  - Confidence-scored, reasoned ground truth
  - A fully separate adversarial/ set with evasion-mutated typologies
  - Extended network/IP metadata (connection duration, node version,
    ISP, hosting provider, cloud flag, geo coords)

Run: python generate_dataset.py
"""

import ipaddress
import json
import os
import random
import string
import uuid
from datetime import datetime, timedelta

import geoip2.database
import geoip2.errors
import pandas as pd
from faker import Faker

fake = Faker()

BASE = os.path.dirname(__file__)
ENRICHMENT_DIR = os.path.join(BASE, "..", "enrichment")
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 6, 30)

# ---------------- real-world network reference data ----------------
# Tor exit IPs: live snapshot of the official Tor Project bulk exit list
# (https://check.torproject.org/torbulkexitlist). Hosting/cloud IPs: live
# snapshot of AWS's and GCP's officially published IP-range feeds, sampled
# down for repo size (see enrichment/hosting_ip_ranges.json "_source").
# Every IP below is resolved through the real local MaxMind GeoLite2-City
# .mmdb (same file the enrichment pipeline uses) instead of Faker, so
# country/lat/long in ip_metadata.csv reflect what that real database
# actually says for that real IP.
with open(os.path.join(ENRICHMENT_DIR, "tor_exit_nodes.txt")) as _f:
    REAL_TOR_IPS = [line.strip() for line in _f if line.strip()]

with open(os.path.join(ENRICHMENT_DIR, "hosting_ip_ranges.json")) as _f:
    _hosting_raw = json.load(_f)
HOSTING_RANGES = {k: v for k, v in _hosting_raw.items() if k != "_source"}

_geo_reader = geoip2.database.Reader(os.path.join(ENRICHMENT_DIR, "GeoLite2-City.mmdb"))


def geo_lookup(ip):
    """Real GeoLite2-City lookup. Returns (country, lat, lon) or None if the
    real database has no entry for this real IP (kept honest — GeoLite2-City
    does not carry ASN, so callers set asn from the known real provider ASN
    for hosting IPs, and leave it null for Tor/normal IPs like a real
    City-only lookup would)."""
    try:
        resp = _geo_reader.city(ip)
        if resp.country.iso_code is None:
            return None
        lat = resp.location.latitude if resp.location.latitude is not None else 0.0
        lon = resp.location.longitude if resp.location.longitude is not None else 0.0
        return resp.country.iso_code, round(lat, 4), round(lon, 4)
    except (geoip2.errors.AddressNotFoundError, ValueError):
        return None


def random_ip_in_prefix(prefix):
    net = ipaddress.ip_network(prefix, strict=False)
    if net.num_addresses <= 2:
        return str(net.network_address)
    offset = random.randint(1, net.num_addresses - 2)
    return str(net.network_address + offset)


def random_public_ipv4():
    ip = ipaddress.IPv4Address(random.randint(1, 2**32 - 2))
    if ip.is_global and not ip.is_multicast and not ip.is_reserved and not ip.is_link_local:
        return str(ip)
    return None

SCRIPT_TYPES_NORMAL = ["P2WPKH", "P2PKH", "P2SH", "P2TR"]
SCRIPT_TYPES_NORMAL_W = [0.55, 0.25, 0.15, 0.05]
SCRIPT_TYPES_CRIMINAL = ["P2WPKH", "P2PKH", "P2SH", "P2TR", "P2SH-MULTISIG"]
SCRIPT_TYPES_CRIMINAL_W = [0.30, 0.15, 0.25, 0.05, 0.25]

WALLET_TYPES_NORMAL = ["personal", "merchant", "exchange", "mining_pool", "otc_broker"]
WALLET_TYPES_NORMAL_W = [0.70, 0.12, 0.08, 0.04, 0.06]

BITCOIN_PORTS = [8333, 8332, 18333]
NODE_VERSIONS = ["/Satoshi:25.0.0/", "/Satoshi:24.0.1/", "/Satoshi:26.0.0/",
                  "/Satoshi:25.1.0/", "/btcd:0.23.3/"]

# Base confidence per typology: reflects how distinguishable each pattern
# genuinely is from legitimate look-alike behavior in real investigations.
# Blatant, hard-to-fake structural signals (peeling, rapid pass-through,
# circular) get high base confidence. Typologies that overlap with
# plausible legitimate behavior (structuring can look like routine micro
# -payments, dormant reactivation can be a legitimate user returning) get
# lower base confidence. A small random jitter is added and clipped.
BASE_CONFIDENCE = {
    "fan_in": 0.88, "fan_out": 0.88, "peeling_chain": 0.93,
    "mixer": 0.82, "rapid_passthrough": 0.95, "circular": 0.90,
    "dormant_activation": 0.72, "structuring": 0.75,
}


def confidence_for(pattern_type, evasive=False):
    base = BASE_CONFIDENCE[pattern_type]
    if evasive:
        base -= 0.15  # evasive variants are, by design, harder to be sure about
    val = base + random.uniform(-0.05, 0.05)
    return round(max(0.5, min(0.99, val)), 3)


# ---------------- generic helpers ----------------

def gen_wallet_id():
    return "bc1q" + "".join(random.choices(string.hexdigits.lower(), k=38))


def gen_txid():
    return uuid.uuid4().hex + uuid.uuid4().hex[:32]


def random_time(start=START_DATE, end=END_DATE):
    delta = end - start
    seconds = random.randint(0, int(delta.total_seconds()))
    return start + timedelta(seconds=seconds)


def lognormal_amount(mu=-2.0, sigma=1.2, min_amt=0.0001, max_amt=15.0):
    val = random.lognormvariate(mu, sigma)
    return max(min_amt, min(max_amt, round(val, 8)))


def pick_script_type(criminal):
    if criminal:
        return random.choices(SCRIPT_TYPES_CRIMINAL, weights=SCRIPT_TYPES_CRIMINAL_W, k=1)[0]
    return random.choices(SCRIPT_TYPES_NORMAL, weights=SCRIPT_TYPES_NORMAL_W, k=1)[0]


def build_utxo(primary_from, primary_to, primary_amount, fee, wallet_pool,
                extra_in_prob=0.3, extra_out_prob=0.3):
    inputs = [primary_from]
    input_amounts = [round(primary_amount + fee, 8)]
    if wallet_pool and random.random() < extra_in_prob:
        candidates = [w for w in wallet_pool if w != primary_from]
        if candidates:
            extra_addr = random.choice(candidates)
            extra_amt = round(random.uniform(0.001, 0.5), 8)
            inputs.append(extra_addr)
            input_amounts.append(extra_amt)
    outputs = [primary_to]
    output_amounts = [primary_amount]
    total_in = round(sum(input_amounts), 8)
    remaining = round(total_in - primary_amount - fee, 8)
    if remaining > 0.0001 and random.random() < extra_out_prob:
        outputs.append(primary_from)
        output_amounts.append(remaining)
    elif remaining > 0.0001:
        output_amounts[0] = round(output_amounts[0] + remaining, 8)
    return inputs, input_amounts, outputs, output_amounts


# ---------------- dataset builder ----------------

class DatasetBuilder:
    """Encapsulates one self-contained dataset universe (main or adversarial)."""

    def __init__(self, seed, n_normal_wallets, n_ips):
        random.seed(seed)
        Faker.seed(seed)
        self.wallets = []          # dicts
        self.ground_truth = []     # dicts
        self.transactions = []     # dicts
        self.network_logs = []     # dicts
        self.tx_ip_map = []        # dicts
        self.cluster_counter = 0
        self._build_ip_pool(n_ips)
        self._build_normal_wallets(n_normal_wallets)

    # ---- IP pool (real Tor exits, real AWS/GCP ranges, real GeoLite2 lookups) ----
    def _build_ip_pool(self, n_ips, tor_frac=0.08, vpn_hosting_frac=0.12, cloud_frac=0.10):
        rows = []
        n_tor = int(n_ips * tor_frac)
        n_hosting = int(n_ips * (vpn_hosting_frac + cloud_frac))
        n_normal = n_ips - n_tor - n_hosting

        # Real Tor exit IPs, real country/lat/long from the local GeoLite2 db.
        # asn stays null: GeoLite2-City genuinely doesn't carry ASN data.
        for ip in random.sample(REAL_TOR_IPS, min(n_tor, len(REAL_TOR_IPS))):
            geo = geo_lookup(ip)
            country, lat, lon = geo if geo else (None, 0.0, 0.0)
            rows.append({
                "ip_address": ip, "country": country, "asn": None,
                "isp": "", "hosting_provider": "",
                "is_vpn": False, "is_tor_exit": True, "is_cloud_provider": False,
                "latitude": lat, "longitude": lon,
            })

        # Real AWS/GCP IP ranges. asn/isp are the real, known provider values;
        # a random share is flagged as VPN rather than plain cloud since
        # commercial VPN exit infra commonly rides on the same cloud ranges.
        providers = list(HOSTING_RANGES.keys())
        for _ in range(n_hosting):
            provider = random.choice(providers)
            info = HOSTING_RANGES[provider]
            ip = random_ip_in_prefix(random.choice(info["prefixes"]))
            geo = geo_lookup(ip)
            country, lat, lon = geo if geo else (None, 0.0, 0.0)
            is_vpn = random.random() < 0.4
            rows.append({
                "ip_address": ip, "country": country, "asn": info["asn"],
                "isp": info["isp"], "hosting_provider": provider,
                "is_vpn": is_vpn, "is_tor_exit": False, "is_cloud_provider": not is_vpn,
                "latitude": lat, "longitude": lon,
            })

        # Real random public IPv4s, kept only if the real GeoLite2 db can
        # actually resolve them (so country/lat/long are never fabricated).
        attempts, max_attempts = 0, n_normal * 50
        while len([r for r in rows if not r["is_tor_exit"] and not r["hosting_provider"]]) < n_normal and attempts < max_attempts:
            attempts += 1
            ip = random_public_ipv4()
            if ip is None:
                continue
            geo = geo_lookup(ip)
            if geo is None:
                continue
            country, lat, lon = geo
            rows.append({
                "ip_address": ip, "country": country, "asn": None,
                "isp": fake.company(), "hosting_provider": "",
                "is_vpn": False, "is_tor_exit": False, "is_cloud_provider": False,
                "latitude": lat, "longitude": lon,
            })

        self.ip_df = pd.DataFrame(rows).drop_duplicates(subset="ip_address").reset_index(drop=True)
        self.normal_ip_pool = self.ip_df[~self.ip_df.is_tor_exit & ~self.ip_df.is_vpn]["ip_address"].tolist()
        self.suspicious_ip_pool = self.ip_df[self.ip_df.is_tor_exit | self.ip_df.is_vpn]["ip_address"].tolist()
        self.all_ip_pool = self.normal_ip_pool + self.suspicious_ip_pool
        self.tor_nodes_df = self.ip_df[self.ip_df.is_tor_exit][["ip_address", "country", "asn"]].reset_index(drop=True)

    # ---- normal wallets & lifecycle behavior ----
    def _build_normal_wallets(self, n):
        self.normal_wallet_ids = [gen_wallet_id() for _ in range(n)]
        for w in self.normal_wallet_ids:
            self.wallets.append({"wallet_id": w, "wallet_type": random.choices(
                WALLET_TYPES_NORMAL, weights=WALLET_TYPES_NORMAL_W, k=1)[0]})
            self.ground_truth.append({
                "wallet_id": w, "label": "normal", "pattern_type": "none",
                "cluster_id": "", "reason": "No suspicious structural or timing pattern observed.",
                "confidence": round(random.uniform(0.9, 0.99), 3),
            })

    def add_wallet(self, wallet_id, wallet_type, label, pattern_type, cluster_id, reason, confidence):
        self.wallets.append({"wallet_id": wallet_id, "wallet_type": wallet_type})
        self.ground_truth.append({
            "wallet_id": wallet_id, "label": label, "pattern_type": pattern_type,
            "cluster_id": cluster_id, "reason": reason, "confidence": confidence,
        })

    def log_network(self, txid, ts, criminal=False, extra_conn=0):
        n_events = 1 + extra_conn
        primary_written = False
        for _ in range(n_events):
            if criminal and random.random() < 0.65:
                src_ip = random.choice(self.suspicious_ip_pool)
            else:
                src_ip = random.choice(self.all_ip_pool)
            dst_candidates = [ip for ip in self.normal_ip_pool if ip != src_ip] or self.all_ip_pool
            dst_ip = random.choice(dst_candidates)
            duration_ms = random.randint(50, 4000) if not criminal else random.randint(20, 1500)
            self.network_logs.append({
                "log_id": uuid.uuid4().hex, "txid": txid, "timestamp": ts,
                "src_ip": src_ip, "src_port": random.randint(1024, 65000),
                "dst_ip": dst_ip, "dst_port": random.choice(BITCOIN_PORTS),
                "protocol": "bitcoin-p2p",
                "connection_duration_ms": duration_ms,
                "node_version": random.choice(NODE_VERSIONS),
            })
            if not primary_written:
                self.tx_ip_map.append({"txid": txid, "ip_address": src_ip})
                primary_written = True

    def add_tx(self, from_w, to_w, ts, amount, fee, criminal, wallet_pool):
        inputs, in_amts, outputs, out_amts = build_utxo(from_w, to_w, amount, fee, wallet_pool)
        txid = gen_txid()
        self.transactions.append({
            "txid": txid, "timestamp": ts,
            "input_addresses": json.dumps(inputs), "input_amounts": json.dumps(in_amts),
            "output_addresses": json.dumps(outputs), "output_amounts": json.dumps(out_amts),
            "fee_btc": fee, "script_type": pick_script_type(criminal),
            "primary_from_wallet": from_w, "primary_to_wallet": to_w, "primary_amount_btc": amount,
        })
        return txid

    def new_cluster_id(self, prefix):
        self.cluster_counter += 1
        return f"cluster_{prefix}_{self.cluster_counter}"

    # ---------------- normal transaction generation ----------------
    def generate_normal_activity(self, n_tx):
        for _ in range(n_tx):
            a, b = random.sample(self.normal_wallet_ids, 2)
            ts = random_time()
            fee = round(random.uniform(0.00001, 0.0005), 8)
            txid = self.add_tx(a, b, ts, lognormal_amount(), fee, criminal=False, wallet_pool=self.normal_wallet_ids)
            self.log_network(txid, ts, criminal=False)

    # ---------------- 8 criminal typologies ----------------

    def gen_fan_in(self, evasive=False):
        cid = self.new_cluster_id("fanin")
        n_in = random.randint(2, 4) if evasive else random.randint(5, 10)
        collector = gen_wallet_id()
        senders = [gen_wallet_id() for _ in range(n_in)]
        window_minutes = random.randint(180, 720) if evasive else random.randint(10, 30)
        self.add_wallet(collector, "criminal", "criminal", "fan_in", cid,
                         f"Collector wallet received funds from {n_in} distinct wallets within a "
                         f"{window_minutes}-minute window.", confidence_for("fan_in", evasive))
        window_start = random_time(START_DATE, END_DATE - timedelta(days=1))
        for s in senders:
            self.add_wallet(s, "criminal", "criminal", "fan_in", cid,
                             "Sender wallet in a fan-in collection cluster.", confidence_for("fan_in", evasive))
            amt = lognormal_amount(mu=(0.0 if evasive else 0.2), sigma=0.6, max_amt=(3 if evasive else 5))
            ts = window_start + timedelta(minutes=random.randint(0, window_minutes))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            txid = self.add_tx(s, collector, ts, amt, fee, criminal=True, wallet_pool=senders)
            self.log_network(txid, ts, criminal=not evasive)

    def gen_fan_out(self, evasive=False):
        cid = self.new_cluster_id("fanout")
        n_out = random.randint(2, 4) if evasive else random.randint(5, 10)
        source = gen_wallet_id()
        receivers = [gen_wallet_id() for _ in range(n_out)]
        window_minutes = random.randint(180, 720) if evasive else random.randint(10, 30)
        self.add_wallet(source, "criminal", "criminal", "fan_out", cid,
                         f"Source wallet distributed funds to {n_out} distinct wallets within a "
                         f"{window_minutes}-minute window.", confidence_for("fan_out", evasive))
        ts0 = random_time(START_DATE, END_DATE - timedelta(days=1))
        for r in receivers:
            self.add_wallet(r, "criminal", "criminal", "fan_out", cid,
                             "Receiver wallet in a fan-out distribution cluster.", confidence_for("fan_out", evasive))
            amt = lognormal_amount(mu=(0.0 if evasive else 0.2), sigma=0.6, max_amt=(3 if evasive else 5))
            ts = ts0 + timedelta(minutes=random.randint(0, window_minutes))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            txid = self.add_tx(source, r, ts, amt, fee, criminal=True, wallet_pool=receivers)
            self.log_network(txid, ts, criminal=not evasive)

    def gen_peeling_chain(self, evasive=False):
        cid = self.new_cluster_id("peel")
        hops = random.randint(3, 4) if evasive else random.randint(6, 10)
        chain = [gen_wallet_id() for _ in range(hops)]
        peel_wallets = [gen_wallet_id() for _ in range(hops - 1)]
        peel_frac = (random.uniform(0.35, 0.5) if evasive else random.uniform(0.03, 0.08))
        for w in chain + peel_wallets:
            self.add_wallet(w, "criminal", "criminal", "peeling_chain", cid,
                             f"Wallet in a {hops}-hop peeling chain retaining ~{round(peel_frac*100)}% at each hop.",
                             confidence_for("peeling_chain", evasive))
        t = random_time(START_DATE, END_DATE - timedelta(days=2))
        remaining = lognormal_amount(mu=1.2, sigma=0.5, max_amt=12)
        for i in range(hops - 1):
            peel_amt = round(remaining * peel_frac, 8)
            remaining = round(remaining - peel_amt, 8)
            fee_main = round(random.uniform(0.00001, 0.0002), 8)
            txid_main = self.add_tx(chain[i], chain[i + 1], t, remaining, fee_main, criminal=True, wallet_pool=chain)
            self.log_network(txid_main, t, criminal=not evasive)
            # Evasive delay is randomized across a wide band that straddles
            # compute_tx_stats's 1-hour velocity_score window (some hops land
            # inside it, most don't) -- a fixed floor above 1h would make the
            # forwarding leg undetectable by construction rather than merely
            # harder to catch.
            hop_gap = timedelta(minutes=random.randint(15, 720)) if evasive else timedelta(seconds=random.randint(5, 60))
            t_peel = t + hop_gap
            fee_peel = round(random.uniform(0.00001, 0.0002), 8)
            txid_peel = self.add_tx(chain[i], peel_wallets[i], t_peel, peel_amt, fee_peel, criminal=True, wallet_pool=chain)
            self.log_network(txid_peel, t_peel, criminal=not evasive)
            t += (timedelta(days=random.randint(1, 3)) if evasive else timedelta(hours=random.randint(2, 12)))

    def gen_mixer(self, evasive=False):
        cid = self.new_cluster_id("mixer")
        n_in = random.randint(3, 5) if evasive else random.randint(6, 12)
        n_out = random.randint(3, 5) if evasive else random.randint(6, 12)
        n_hops = random.randint(1, 2)
        hop_wallets = [gen_wallet_id() for _ in range(n_hops)]
        senders = [gen_wallet_id() for _ in range(n_in)]
        receivers = [gen_wallet_id() for _ in range(n_out)]
        for w in hop_wallets + senders + receivers:
            self.add_wallet(w, "criminal", "criminal", "mixer", cid,
                             f"Wallet routed through a mixing cluster with {n_hops} intermediate hop wallet(s), "
                             "amounts decorrelated between input and output legs.",
                             confidence_for("mixer", evasive))
        base_t = random_time(START_DATE, END_DATE - timedelta(days=3))
        entry = hop_wallets[0]
        exit_ = hop_wallets[-1]
        for s in senders:
            ts = base_t + timedelta(hours=random.randint(0, 48))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            txid = self.add_tx(s, entry, ts, lognormal_amount(mu=0.3, sigma=0.7, max_amt=6), fee,
                                criminal=True, wallet_pool=senders)
            self.log_network(txid, ts, criminal=not evasive, extra_conn=(0 if evasive else 1))
        if n_hops == 2:
            ts = base_t + timedelta(hours=random.randint(20, 40))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            txid = self.add_tx(entry, exit_, ts, lognormal_amount(mu=0.5, sigma=0.6, max_amt=8), fee,
                                criminal=True, wallet_pool=hop_wallets)
            self.log_network(txid, ts, criminal=not evasive)
        delay_lo, delay_hi = (24, 72) if evasive else (49, 120)
        for r in receivers:
            ts = base_t + timedelta(hours=random.randint(delay_lo, delay_hi))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            txid = self.add_tx(exit_, r, ts, lognormal_amount(mu=(0.1 if evasive else 0.2), sigma=0.9, max_amt=6),
                                fee, criminal=True, wallet_pool=receivers)
            self.log_network(txid, ts, criminal=not evasive, extra_conn=(0 if evasive else 1))

    def gen_rapid_passthrough(self, evasive=False):
        cid = self.new_cluster_id("rapid")
        chain = [gen_wallet_id() for _ in range(random.randint(3, 5))]
        for w in chain:
            self.add_wallet(w, "criminal", "criminal", "rapid_passthrough", cid,
                             "Wallet forwarded the large majority of received funds "
                             + ("within hours (evasive delay)." if evasive else "within minutes of receipt."),
                             confidence_for("rapid_passthrough", evasive))
        t = random_time(START_DATE, END_DATE - timedelta(days=1))
        amount = lognormal_amount(mu=0.5, sigma=0.8, max_amt=8)
        for i in range(len(chain) - 1):
            fee = round(random.uniform(0.00001, 0.0002), 8)
            amt = round(amount * random.uniform(0.90, 0.99), 8)
            txid = self.add_tx(chain[i], chain[i + 1], t, amt, fee, criminal=True, wallet_pool=chain)
            self.log_network(txid, t, criminal=not evasive)
            # See gen_peeling_chain: straddle the 1-hour velocity_score
            # window instead of always exceeding it.
            gap = timedelta(minutes=random.randint(20, 360)) if evasive else timedelta(seconds=random.randint(30, 240))
            t += gap

    def gen_circular(self, evasive=False):
        cid = self.new_cluster_id("circular")
        n = random.randint(3, 5)
        loop = [gen_wallet_id() for _ in range(n)]
        for w in loop:
            self.add_wallet(w, "criminal", "criminal", "circular", cid,
                             f"Wallet is part of a {n}-hop circular transaction loop that returns funds "
                             "to the originating wallet.", confidence_for("circular", evasive))
        t = random_time(START_DATE, END_DATE - timedelta(days=1))
        amount = lognormal_amount(mu=0.4, sigma=0.7, max_amt=6)
        for i in range(n):
            frm = loop[i]
            to = loop[(i + 1) % n]
            fee = round(random.uniform(0.00001, 0.0002), 8)
            amount = round(amount - fee, 8)
            txid = self.add_tx(frm, to, t, amount, fee, criminal=True, wallet_pool=loop)
            self.log_network(txid, t, criminal=not evasive)
            # See gen_peeling_chain: straddle the 1-hour velocity_score
            # window instead of always exceeding it.
            t += (timedelta(minutes=random.randint(20, 720)) if evasive else timedelta(minutes=random.randint(5, 45)))

    def gen_dormant_activation(self, evasive=False):
        cid = self.new_cluster_id("dormant")
        wallet = gen_wallet_id()
        counterparties = [gen_wallet_id() for _ in range(random.randint(3, 6))]
        first_ts = random_time(START_DATE, START_DATE + timedelta(days=20))
        gap_days = random.randint(20, 45) if evasive else random.randint(90, 150)
        burst_start = first_ts + timedelta(days=gap_days)
        burst_start = min(burst_start, END_DATE - timedelta(days=2))
        n_burst = random.randint(3, 5) if evasive else random.randint(6, 12)
        self.add_wallet(wallet, "criminal", "criminal", "dormant_activation", cid,
                         f"Wallet was dormant for {gap_days} days then processed {n_burst} transactions "
                         "in a short burst.", confidence_for("dormant_activation", evasive))
        for cp in counterparties:
            self.add_wallet(cp, "criminal", "criminal", "dormant_activation", cid,
                             "Counterparty wallet involved in a dormant-reactivation burst.",
                             confidence_for("dormant_activation", evasive))
        # small initial tx to establish first_seen, then the burst
        fee0 = round(random.uniform(0.00001, 0.0002), 8)
        txid0 = self.add_tx(wallet, random.choice(counterparties), first_ts,
                             lognormal_amount(max_amt=2), fee0, criminal=True, wallet_pool=counterparties)
        self.log_network(txid0, first_ts, criminal=not evasive)
        burst_span_minutes = random.randint(720, 2880) if evasive else random.randint(20, 90)
        for _ in range(n_burst):
            cp = random.choice(counterparties)
            ts = burst_start + timedelta(minutes=random.randint(0, burst_span_minutes))
            fee = round(random.uniform(0.00001, 0.0003), 8)
            amt = lognormal_amount(mu=0.1, sigma=0.7, max_amt=5)
            if random.random() < 0.5:
                txid = self.add_tx(wallet, cp, ts, amt, fee, criminal=True, wallet_pool=counterparties)
            else:
                txid = self.add_tx(cp, wallet, ts, amt, fee, criminal=True, wallet_pool=counterparties)
            self.log_network(txid, ts, criminal=not evasive)

    def gen_structuring(self, evasive=False):
        cid = self.new_cluster_id("structuring")
        source = gen_wallet_id()
        total_amount = lognormal_amount(mu=1.5, sigma=0.4, max_amt=10, min_amt=2.0)
        threshold = 0.3  # synthetic "reporting-like" threshold each sub-transfer stays under
        n_parts = max(4, int(total_amount / (threshold * random.uniform(0.5, 0.9))))
        n_parts = min(n_parts, 4 if evasive else 25)
        receivers = [gen_wallet_id() for _ in range(n_parts)]
        self.add_wallet(source, "criminal", "criminal", "structuring", cid,
                         f"Source wallet split {round(total_amount, 3)} BTC into {n_parts} sub-threshold "
                         "transfers to distinct wallets.", confidence_for("structuring", evasive))
        span_days = random.randint(10, 30) if evasive else random.randint(1, 3)
        t0 = random_time(START_DATE, END_DATE - timedelta(days=span_days + 1))
        remaining = total_amount
        for i, r in enumerate(receivers):
            self.add_wallet(r, "criminal", "criminal", "structuring", cid,
                             "Receiver wallet in a structuring/smurfing distribution.",
                             confidence_for("structuring", evasive))
            part = round(min(remaining, threshold * random.uniform(0.4, 0.95)), 8)
            remaining = round(remaining - part, 8)
            ts = t0 + timedelta(days=random.uniform(0, span_days))
            fee = round(random.uniform(0.00001, 0.0002), 8)
            txid = self.add_tx(source, r, ts, max(part, 0.0005), fee, criminal=True, wallet_pool=receivers)
            self.log_network(txid, ts, criminal=not evasive,
                              extra_conn=(0 if evasive else (1 if i % 3 == 0 else 0)))

    # ---------------- finalize / write ----------------
    def finalize(self):
        wallets_df = pd.DataFrame(self.wallets).drop_duplicates(subset="wallet_id").reset_index(drop=True)
        tx_df = pd.DataFrame(self.transactions)
        gt_df = pd.DataFrame(self.ground_truth).drop_duplicates(subset="wallet_id").reset_index(drop=True)
        net_df = pd.DataFrame(self.network_logs)
        map_df = pd.DataFrame(self.tx_ip_map).drop_duplicates(subset="txid").reset_index(drop=True)

        # derive lifecycle fields for wallets from actual transaction involvement
        involve_ts = {}
        for row in self.transactions:
            ts = row["timestamp"]
            for addr in json.loads(row["input_addresses"]) + json.loads(row["output_addresses"]):
                lo, hi = involve_ts.get(addr, (ts, ts))
                involve_ts[addr] = (min(lo, ts), max(hi, ts))

        created_at, last_active_at, dormancy_days = [], [], []
        for w in wallets_df["wallet_id"]:
            if w in involve_ts:
                lo, hi = involve_ts[w]
            else:
                lo = hi = random_time()
            created_at.append(lo)
            last_active_at.append(hi)
            dormancy_days.append((hi - lo).days)
        wallets_df["created_at"] = created_at
        wallets_df["last_active_at"] = last_active_at
        wallets_df["dormancy_days"] = dormancy_days

        # typical script type & avg tx size, derived from primary_from role
        by_from = tx_df.groupby("primary_from_wallet")
        typical_script = by_from["script_type"].agg(lambda s: s.mode().iat[0] if not s.mode().empty else "P2WPKH")
        avg_size = by_from["primary_amount_btc"].mean()
        wallets_df["typical_script_type"] = wallets_df["wallet_id"].map(typical_script).fillna("P2WPKH")
        wallets_df["avg_tx_size_btc"] = wallets_df["wallet_id"].map(avg_size).fillna(round(tx_df["primary_amount_btc"].mean(), 8))

        return wallets_df, tx_df, gt_df, net_df, map_df


def write_universe(name, wallets_df, tx_df, gt_df, net_df, map_df, ip_df, tor_df):
    out = os.path.join(BASE, name)
    bdir, ndir, mdir = os.path.join(out, "blockchain"), os.path.join(out, "network"), os.path.join(out, "mapping")
    for d in (bdir, ndir, mdir):
        os.makedirs(d, exist_ok=True)
    wallets_df.to_csv(os.path.join(bdir, "wallets.csv"), index=False)
    tx_df.to_csv(os.path.join(bdir, "transactions.csv"), index=False)
    gt_df.to_csv(os.path.join(bdir, "ground_truth.csv"), index=False)
    net_df.to_csv(os.path.join(ndir, "network_logs.csv"), index=False)
    ip_df.to_csv(os.path.join(ndir, "ip_metadata.csv"), index=False)
    tor_df.to_csv(os.path.join(ndir, "tor_nodes.csv"), index=False)
    map_df.to_csv(os.path.join(mdir, "transaction_network_map.csv"), index=False)
    print(f"[{name}] wallets={len(wallets_df)} tx={len(tx_df)} net_logs={len(net_df)} "
          f"criminal={(gt_df['label']=='criminal').sum()} normal={(gt_df['label']=='normal').sum()}")


def build_main():
    b = DatasetBuilder(seed=42, n_normal_wallets=700, n_ips=400)
    b.generate_normal_activity(n_tx=2200)
    for _ in range(10): b.gen_fan_in()
    for _ in range(10): b.gen_fan_out()
    for _ in range(10): b.gen_peeling_chain()
    for _ in range(8): b.gen_mixer()
    for _ in range(12): b.gen_rapid_passthrough()
    for _ in range(8): b.gen_circular()
    for _ in range(10): b.gen_dormant_activation()
    for _ in range(10): b.gen_structuring()
    wallets_df, tx_df, gt_df, net_df, map_df = b.finalize()
    write_universe(".", wallets_df, tx_df, gt_df, net_df, map_df, b.ip_df, b.tor_nodes_df)
    return b


def build_adversarial():
    b = DatasetBuilder(seed=99, n_normal_wallets=150, n_ips=120)
    b.generate_normal_activity(n_tx=400)
    for _ in range(4): b.gen_fan_in(evasive=True)
    for _ in range(4): b.gen_fan_out(evasive=True)
    for _ in range(4): b.gen_peeling_chain(evasive=True)
    for _ in range(3): b.gen_mixer(evasive=True)
    for _ in range(5): b.gen_rapid_passthrough(evasive=True)
    for _ in range(3): b.gen_circular(evasive=True)
    for _ in range(4): b.gen_dormant_activation(evasive=True)
    for _ in range(4): b.gen_structuring(evasive=True)
    wallets_df, tx_df, gt_df, net_df, map_df = b.finalize()
    write_universe("adversarial", wallets_df, tx_df, gt_df, net_df, map_df, b.ip_df, b.tor_nodes_df)
    return b


if __name__ == "__main__":
    print("Building MAIN dataset...")
    main_b = build_main()
    print("\nBuilding ADVERSARIAL dataset (held-out, evasive typologies)...")
    adv_b = build_adversarial()
    print("\nDONE.")
