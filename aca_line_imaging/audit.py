"""Per-plane audit of a cleaned cube: is each channel converged, and is residual emission left outside the mask?

The residual is measured through a hexagonal grid of beam-sized apertures.  Each aperture's noise comes
from the line-free channels, and an aperture counts as significant only when it is above 4 sigma in a
channel *and*, with the same sign, two channels away (velocity coherence).  Plane statuses:

  no-data           the plane holds no finite data
  blank             empty mask and nothing significant anywhere
  missed            empty mask but significant emission present
  above-threshold   residual peak inside the mask above 1.05 times the threshold
  residual-limited  at threshold inside the mask, but coherent emission outside it
  converged         at threshold, nothing coherent outside the mask
"""
import numpy as np

from . import images
from .config import velocity_kms

SIGNIFICANCE = 4.0
NEIGHBOUR = 2


def audit(prefix: str, rest_frequency: float, line_free_velocity: float, pb_clean: float,
          mask_path: str = None, sigma: float = None, threshold_sigma: float = 2.0) -> dict:
    """Audit the cube at `prefix` (.image .residual .mask .pb .model); returns {'meta', 'planes'}."""
    residual, _ = images.read(prefix + '.residual')
    model, _ = images.read(prefix + '.model')
    pb, _ = images.read(prefix + '.pb')
    mask = images.read(mask_path or prefix + '.mask')[0] > 0.5
    nchan = residual.shape[2]
    velocity = velocity_kms(images.channel_frequencies(prefix + '.image'), rest_frequency)
    free = np.abs(velocity) > line_free_velocity
    good = pb[:, :, nchan // 2] >= pb_clean
    if sigma is None:
        sigma = images.robust_sigma(residual[:, :, free][good])
    threshold = threshold_sigma * sigma

    fwhm = images.beam_fwhm_pixels(prefix + '.image')
    beam_pixels = images.beam_area_pixels(prefix + '.image')
    apertures = _aperture_grid(good, fwhm)
    flux = np.array([_aperture_sums(residual[:, :, c], apertures) for c in range(nchan)]) / beam_pixels
    mask_fraction = np.array([_aperture_sums(mask[:, :, c].astype(float), apertures) for c in range(nchan)])
    mask_fraction /= np.array([len(a) for a in apertures])
    sigma_ap = np.nanstd(flux[free], axis=0) if free.any() else np.full(len(apertures), np.nan)
    sigma_ap = np.where(sigma_ap > 0, sigma_ap, np.nan)
    z = flux / sigma_ap[None, :]
    coherent = _velocity_coherent(z)

    planes = []
    for c in range(nchan):
        in_mask = mask[:, :, c] & good
        plane_residual = residual[:, :, c]
        finite = np.isfinite(plane_residual[good]).any() and np.nanmax(np.abs(plane_residual[good])) > 0
        inside, outside = mask_fraction[c] > 0.5, mask_fraction[c] <= 0.5
        coherent_out = int(np.sum(coherent[c] & outside))
        coherent_in = int(np.sum(coherent[c] & inside))
        peak = float(np.nanmax(np.abs(plane_residual[in_mask]))) if in_mask.any() else None
        if not finite:
            status = 'no-data'
        elif not in_mask.any():
            status = 'missed' if coherent_out + coherent_in > 0 else 'blank'
        elif peak > threshold * 1.05:
            status = 'above-threshold'
        elif coherent_out > 0:
            status = 'residual-limited'
        else:
            status = 'converged'
        positive_out = coherent[c] & outside & (flux[c] > 0)
        negative_out = coherent[c] & outside & (flux[c] < 0)
        planes.append(dict(
            chan=c, velocity=float(velocity[c]), status=status, inmask_absmax=peak, masksum=int(in_mask.sum()),
            coherent_out=coherent_out, coherent_in=coherent_in, max_ap_z=float(np.nanmax(np.abs(z[c]))),
            coherent_positive_flux_out=float(np.nansum(np.where(positive_out, flux[c], 0.0))),
            coherent_negative_flux_out=float(np.nansum(np.where(negative_out, flux[c], 0.0))),
            model_sum=float(np.nansum(model[:, :, c][good]))))
    counts = {}
    for plane in planes:
        counts[plane['status']] = counts.get(plane['status'], 0) + 1
    meta = dict(prefix=prefix, sigma=float(sigma), threshold=float(threshold), n_apertures=len(apertures),
                fwhm_pixels=float(fwhm), n_line_free=int(free.sum()), counts=counts)
    return dict(meta=meta, planes=planes)


def _aperture_grid(good, fwhm: float):
    """Flat pixel indices of beam-diameter apertures on a hexagonal grid, fully inside the good region."""
    radius = fwhm / 2.0
    nx, ny = good.shape
    xx, yy = np.mgrid[:nx, :ny]
    apertures = []
    for row, y0 in enumerate(np.arange(radius, ny - radius, fwhm * np.sqrt(3) / 2)):
        for x0 in np.arange(radius + (row % 2) * fwhm / 2, nx - radius, fwhm):
            inside = (xx - x0) ** 2 + (yy - y0) ** 2 <= radius ** 2
            if good[inside].all():
                apertures.append(np.nonzero(inside.ravel())[0])
    return apertures


def _aperture_sums(plane, apertures):
    flat = plane.ravel()
    return np.array([np.nansum(flat[a]) for a in apertures])


def _velocity_coherent(z):
    """Significant in this channel and, with the same sign, NEIGHBOUR channels away."""
    nchan = z.shape[0]
    coherent = np.zeros(z.shape, bool)
    for c in range(nchan):
        same_sign = np.zeros(z.shape[1], bool)
        for k in (c - NEIGHBOUR, c + NEIGHBOUR):
            if 0 <= k < nchan:
                same_sign |= (np.abs(z[k]) > SIGNIFICANCE) & (np.sign(z[k]) == np.sign(z[c]))
        coherent[c] = (np.abs(z[c]) > SIGNIFICANCE) & same_sign
    return coherent
