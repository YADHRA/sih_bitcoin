"""
Assembles the final ML feature table: amount stats, timing/velocity,
GeoIP/Tor flags, graph-derived features (reads data/processed/features.parquet).
Output: X (feature matrix) + y (from ground_truth.csv; adversarial set kept
separate and NEVER used in training).

TODO: implement
"""
