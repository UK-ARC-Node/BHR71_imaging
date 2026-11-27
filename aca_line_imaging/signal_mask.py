"""Fixed signal mask for the finishing pass, built once per field and line from the stage-1 cube.

mask = stage-1 clean mask
       OR (smoothed restored image above nsigma in this channel and in a channel `neighbour` away,
           islands of at least one beam, dilated by half a beam)
restricted to the cleaned primary-beam region.  The noise of the smoothed cube is measured on the
identically smoothed residual in line-free channels.
"""
import numpy as np
from scipy import ndimage

from . import images
from .config import velocity_kms

FWHM_TO_SIGMA = 2.3548


def build(prefix: str, rest_frequency: float, line_free_velocity: float, pb_clean: float,
          nsigma: float, smooth_factor: float, neighbour: int) -> dict:
    """Returns {'mask', 'stage1', 'sigma_smoothed', 'fwhm_pixels'} for the cube at `prefix`."""
    image, _ = images.read(prefix + '.image')
    residual, _ = images.read(prefix + '.residual')
    stage1 = images.read(prefix + '.mask')[0] > 0.5
    pb, _ = images.read(prefix + '.pb')
    nchan = image.shape[2]
    good = pb[:, :, nchan // 2] >= pb_clean
    velocity = velocity_kms(images.channel_frequencies(prefix + '.image'), rest_frequency)
    free = np.abs(velocity) > line_free_velocity

    fwhm = images.beam_fwhm_pixels(prefix + '.image')
    beam_area = np.pi * fwhm ** 2 / (4.0 * np.log(2.0))
    kernel_sigma = np.sqrt(smooth_factor ** 2 - 1.0) * fwhm / FWHM_TO_SIGMA   # takes the beam to smooth_factor x FWHM

    def smoothed(cube, channels):
        return np.stack([ndimage.gaussian_filter(np.nan_to_num(cube[:, :, c]), kernel_sigma) for c in channels], axis=2)

    smooth_image = smoothed(image, range(nchan))
    sigma = images.robust_sigma(smoothed(residual, np.nonzero(free)[0])[good])
    detected = (smooth_image > nsigma * sigma) & good[:, :, None]

    radius = fwhm / 2.0
    reach = int(np.ceil(radius))
    ky, kx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    disc = (ky ** 2 + kx ** 2) <= radius ** 2
    signal = np.zeros_like(detected)
    for c in range(nchan):
        repeated = np.zeros_like(good)
        for k in (c - neighbour, c + neighbour):
            if 0 <= k < nchan:
                repeated |= detected[:, :, k]
        labels, count = ndimage.label(detected[:, :, c] & repeated)
        if count:
            sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, count + 1))
            keep = np.isin(labels, 1 + np.nonzero(sizes >= beam_area)[0])
            signal[:, :, c] = ndimage.binary_dilation(keep, structure=disc) & good
    stage1 &= good[:, :, None]
    return dict(mask=stage1 | signal, stage1=stage1, sigma_smoothed=sigma, fwhm_pixels=fwhm)
