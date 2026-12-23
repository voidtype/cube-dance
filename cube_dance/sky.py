"""Topocentric star directions for a fixed show time. Only evaluated at scene creation."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

CATALOGUE = Path(__file__).with_name("assets") / "stars.npy"


def star_field(sky):
    """Rows of world direction, visual magnitude and temperature in kelvin."""
    if not sky:
        return np.empty((0, 5), "f4")
    when = sky["when"]
    if when.utcoffset() is None:
        raise ValueError("sky.when needs a UTC offset")
    days = (when - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400
    t = days / 36525
    ra, dec, mag, kelvin = np.load(CATALOGUE).T.astype(float)
    # Precession from the catalogue's J2000 equator to the date (IAU 1976).
    zeta, z, theta = np.deg2rad(
        np.array(
            [
                2306.2181 + 0.30188 * t + 0.017998 * t * t,
                2306.2181 + 1.09468 * t + 0.018203 * t * t,
                2004.3109 - 0.42665 * t - 0.041833 * t * t,
            ]
        )
        * t
        / 3600
    )
    a, d = np.deg2rad(ra) + zeta, np.deg2rad(dec)
    x = np.cos(d) * np.cos(a)
    ra = z + np.arctan2(np.cos(d) * np.sin(a), np.cos(theta) * x - np.sin(theta) * np.sin(d))
    dec = np.arcsin(np.sin(theta) * x + np.cos(theta) * np.sin(d))

    # Local mean sidereal angle, using UTC as the approximation to UT1.
    lst = (280.46061837 + 360.98564736629 * days + 0.000387933 * t * t + sky["longitude"]) % 360
    h = np.deg2rad(lst) - ra
    lat = np.deg2rad(sky["latitude"])
    east = -np.cos(dec) * np.sin(h)
    north = np.sin(dec) * np.cos(lat) - np.cos(dec) * np.cos(h) * np.sin(lat)
    up = np.sin(dec) * np.sin(lat) + np.cos(dec) * np.cos(h) * np.cos(lat)
    az = np.deg2rad(sky["crowd_bearing"])
    right = north * np.sin(az) - east * np.cos(az)
    forward = north * np.cos(az) + east * np.sin(az)
    return np.column_stack([right, up, forward, mag, kelvin])[up > 0].astype("f4")
