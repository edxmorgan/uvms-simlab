"""Outward arithmetic for Bernstein derivative control hulls."""
import numpy as np


def derivative_control_bounds(controls, order):
    """Bound absolute derivatives including coefficient differencing roundoff."""
    lower = np.asarray(controls, float)
    upper = lower.copy()
    result = []
    for _ in range(order):
        degree = lower.shape[-1]-1
        next_lower = np.nextafter(lower[..., 1:]-upper[..., :-1], -np.inf)
        next_upper = np.nextafter(upper[..., 1:]-lower[..., :-1], np.inf)
        lower = np.nextafter(degree*next_lower, -np.inf)
        upper = np.nextafter(degree*next_upper, np.inf)
        result.append(np.maximum(np.abs(lower), np.abs(upper)).max(axis=-1))
    return tuple(result)
