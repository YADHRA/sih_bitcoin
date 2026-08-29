"""
GeoIP/ASN enrichment.
Looks up each IP in ip_metadata.csv / network_logs.csv against the offline
MaxMind GeoLite2 .mmdb files (Country + ASN) via the geoip2 library.
Adds: country, asn, asn_org columns.

TODO: implement
"""
