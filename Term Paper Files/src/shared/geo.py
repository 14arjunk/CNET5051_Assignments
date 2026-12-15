"""Geographic helpers shared by stages 20, 30 and 40.

Moved from the class repo (logic unchanged):
  distances_km   old src/13_city_spatial_null.py
"""

import numpy as np


def distances_km(lat, lon) -> np.ndarray:
    """Great-circle (haversine) distances in km between all pairs of points.

    lat, lon: 1-D arrays of degrees, one entry per school (node order).
    Returns the n x n distance matrix (zero diagonal), Earth radius 6371 km.
    Old src/13_city_spatial_null.py distances_km (unchanged)."""
    la1, lo1 = np.deg2rad(lat)[:, None], np.deg2rad(lon)[:, None]
    la2, lo2 = la1.T, lo1.T
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def distances_km_between(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle (haversine) distances in km from every point of set 1 (rows) to every
    point of set 2 (columns): an n1 x n2 matrix, Earth radius 6371 km.

    Added 2026-12-14 for stage 40 (home-to-school distances). Same formula and operation
    order as distances_km, so it equals distances_km(r_[lat1, lat2], r_[lon1, lon2])[:n1, n1:]
    bit for bit (checked with np.array_equal on every ANF, IQQ, LSC, VAP and CCP grade
    network, old step 21's stacked computation), without building the (n1 + n2)^2 matrix."""
    la1, lo1 = np.deg2rad(lat1)[:, None], np.deg2rad(lon1)[:, None]
    la2, lo2 = np.deg2rad(lat2)[None, :], np.deg2rad(lon2)[None, :]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))
