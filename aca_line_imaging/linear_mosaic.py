"""Noise-weighted linear combination of fields already on a common grid.  Pure numpy."""
import numpy as np


def combine(cubes, pbs, sigmas, pb_min: float):
    """Mosaic cubes (x, y, channel) with primary beams (x, y) and per-field noises.

        M = sum_i w_i (F_i / pb_i) / sum_i w_i,   w_i = pb_i^2 / sigma_i^2,   pb_i >= pb_min

    A pixel a field leaves blank (NaN) in a channel gets zero weight in that channel.  Returns
    (mosaic, noise, weight, nfields): the mosaic and the expected noise 1/sqrt(sum w) are NaN where
    nothing contributes; weight and nfields are per-pixel maps.
    """
    shape = np.asarray(cubes[0]).shape
    numerator = np.zeros(shape)
    weight_per_channel = np.zeros(shape)
    weight = np.zeros(shape[:2])
    nfields = np.zeros(shape[:2], int)
    for cube, pb, sigma in zip(cubes, pbs, sigmas):
        cube = np.asarray(cube, float)
        pb = np.nan_to_num(np.asarray(pb, float))
        covered = pb >= pb_min
        w = np.where(covered, pb ** 2 / sigma ** 2, 0.0)
        weight += w
        nfields += covered
        valid = np.isfinite(cube) & covered[:, :, None]
        w_channel = np.where(valid, w[:, :, None], 0.0)
        corrected = np.nan_to_num(cube) / np.where(covered, pb, 1.0)[:, :, None]
        numerator += np.where(valid, w_channel * corrected, 0.0)
        weight_per_channel += w_channel
    has_data = weight_per_channel > 0
    mosaic = np.where(has_data, numerator / np.where(has_data, weight_per_channel, 1.0), np.nan)
    noise = np.where(weight > 0, 1.0 / np.sqrt(np.where(weight > 0, weight, 1.0)), np.nan)
    return mosaic, noise, weight, nfields
