"""
GeoIP/ASN + Tor/VPN-hosting enrichment, fully offline.

country comes from the local MaxMind GeoLite2-City.mmdb via geoip2.
asn comes from the local MaxMind GeoLite2-ASN.mmdb, looked up alongside City
(GeoLite2-City does not carry ASN data on its own).
is_tor comes from a local one-IP-per-line exit-node list.
is_vpn_hosting comes from a hardcoded list of real-world hosting/VPN ASNs.

No network calls anywhere in this module.
"""

import geoip2.database
import geoip2.errors
import pandas as pd

from pathlib import Path

_ENRICHMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ENRICHMENT_DIR.parent

MMDB_PATH = _ENRICHMENT_DIR / "GeoLite2-City.mmdb"
ASN_MMDB_PATH = _ENRICHMENT_DIR / "GeoLite2-ASN.mmdb"
TOR_LIST_PATH = _ENRICHMENT_DIR / "tor_exit_nodes.txt"
TOR_NODES_PARQUET = _REPO_ROOT / "data" / "processed" / "tor_nodes.parquet"

# Real-world hosting/VPN provider ASNs: AWS, Google Cloud, Azure, DigitalOcean,
# OVH, Hetzner, Vultr/Choopa, M247.
VPN_HOSTING_ASNS = {16509, 15169, 8075, 14061, 16276, 24940, 20473, 9009}

print(f"[geoip_lookup] VPN/hosting ASN list: {sorted(VPN_HOSTING_ASNS)}")


def _load_tor_exit_ips() -> set:
    """Load the local Tor exit-node IP set, deriving the plain-text list
    from data/processed/tor_nodes.parquet the first time if it doesn't
    already exist (that parquet is itself a local, offline file -- no
    network call). Falls back to an empty placeholder with a loud warning
    only if neither source is available."""
    if TOR_LIST_PATH.exists():
        ips = {
            line.strip()
            for line in TOR_LIST_PATH.read_text().splitlines()
            if line.strip()
        }
        print(f"[geoip_lookup] Loaded {len(ips)} Tor exit IPs from {TOR_LIST_PATH}")
        return ips

    if TOR_NODES_PARQUET.exists():
        tor_df = pd.read_parquet(TOR_NODES_PARQUET)
        ips = set(tor_df["ip_address"].astype(str))
        TOR_LIST_PATH.write_text("\n".join(sorted(ips)) + "\n")
        print(
            f"[geoip_lookup] Derived {len(ips)} Tor exit IPs from "
            f"{TOR_NODES_PARQUET} -> wrote {TOR_LIST_PATH}"
        )
        return ips

    TOR_LIST_PATH.write_text("")
    print(
        "[geoip_lookup] WARNING: no Tor exit-node data found "
        f"(neither {TOR_LIST_PATH} nor {TOR_NODES_PARQUET} exist). "
        "Created an empty placeholder -- is_tor will be all-False until "
        "a real list is dropped in."
    )
    return set()


TOR_EXIT_IPS = _load_tor_exit_ips()

if not MMDB_PATH.exists():
    raise FileNotFoundError(
        f"MaxMind GeoLite2-City.mmdb not found at {MMDB_PATH}. "
        "GeoIP enrichment requires this local file -- it is not downloaded "
        "or faked automatically. Place the real .mmdb at this exact path "
        "and re-run."
    )

if not ASN_MMDB_PATH.exists():
    raise FileNotFoundError(
        f"MaxMind GeoLite2-ASN.mmdb not found at {ASN_MMDB_PATH}. "
        "is_vpn_hosting depends on ASN data, which GeoLite2-City does not "
        "carry -- it is not downloaded or faked automatically. Place the "
        "real .mmdb at this exact path and re-run."
    )

_reader = geoip2.database.Reader(str(MMDB_PATH))
_asn_reader = geoip2.database.Reader(str(ASN_MMDB_PATH))

_cache: dict = {}


def lookup_ip(ip: str) -> dict:
    """Cached offline lookup: {country, asn, is_tor, is_vpn_hosting}.
    Returns nulls for country/asn (never raises) on lookup failure or a
    malformed IP string."""
    if ip in _cache:
        return _cache[ip]

    result = {
        "country": None,
        "asn": None,
        "is_tor": ip in TOR_EXIT_IPS,
        "is_vpn_hosting": False,
    }

    try:
        city_resp = _reader.city(ip)
        result["country"] = city_resp.country.iso_code
    except (geoip2.errors.AddressNotFoundError, ValueError, TypeError):
        pass

    try:
        asn_resp = _asn_reader.asn(ip)
        asn_num = asn_resp.autonomous_system_number
        result["asn"] = asn_num
        if asn_num is not None and asn_num in VPN_HOSTING_ASNS:
            result["is_vpn_hosting"] = True
    except (geoip2.errors.AddressNotFoundError, ValueError, TypeError):
        pass

    _cache[ip] = result
    return result
