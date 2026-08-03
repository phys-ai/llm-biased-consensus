import numpy as np


DEFAULT_KERNEL = (0.15, 0.7, 0.15)


def smooth_curve(values, kernel=DEFAULT_KERNEL):
    """Apply one gentle, centered smoothing pass while preserving array length."""
    values = np.asarray(values, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if values.ndim != 1:
        raise ValueError("smooth_curve expects a one-dimensional sequence")
    if kernel.ndim != 1 or len(kernel) % 2 != 1:
        raise ValueError("kernel must be a one-dimensional sequence of odd length")
    if len(values) < 3:
        return values.copy()
    kernel = kernel / kernel.sum()
    radius = len(kernel) // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def smooth_band(mean, uncertainty, kernel=DEFAULT_KERNEL):
    """Smooth a mean and both uncertainty boundaries with the same kernel."""
    mean = np.asarray(mean, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    if mean.shape != uncertainty.shape:
        raise ValueError("mean and uncertainty must have the same shape")
    return (
        smooth_curve(mean, kernel),
        smooth_curve(mean - uncertainty, kernel),
        smooth_curve(mean + uncertainty, kernel),
    )
