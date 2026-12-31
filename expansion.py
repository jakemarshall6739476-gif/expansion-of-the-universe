"""Turns the H function from cosmology.py into the size of the universe over time."""
import numpy as np
from scipy.integrate import cumulative_trapezoid

from cosmology import H, inverse_H

BILLION_YEARS = 977.79  # converts 1 / (km/s/Mpc) into billions of years


def size_over_time(H0, Om, start=-7.0, end=15.0, steps=221):
    """Size and growth speed at evenly spaced times. Today is time 0, size 1, speed 1."""
    size = np.geomspace(0.05, 12, 6000)
    z = 1 / size - 1
    # A small change in size takes d(size) / (size * H) of time to happen.
    time = cumulative_trapezoid(inverse_H(z, H0, Om) / size, size, initial=0) * BILLION_YEARS
    time = time - np.interp(1.0, size, time)
    speed = H(z, H0, Om) * size / H0

    when = np.linspace(start, end, steps)
    return when, np.interp(when, time, size), np.interp(when, time, speed)
