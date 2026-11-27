"""Quality checks on the assembled products: a per-field cube report and a per-line mosaic figure."""
import json
import os

import matplotlib
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import audit, images
from .assemble import feather_prefix, final_prefix
from .config import velocity_kms
from .planning import ensure_dir, field_dir, finish_parameters, mosaic_prefix, qa_prefix

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  (backend must be chosen first)



def field_report(cfg, line, field) -> str:
    """Audit the final cube and plot flux spectra and residual statistics; skipped once the report exists."""
    out = qa_prefix(cfg, line, field)
    if os.path.exists(out + '.json'):
        return 'skipped'
    ensure_dir(os.path.dirname(out))
    prefix = final_prefix(cfg, line, field)
    tp_prefix = feather_prefix(cfg, line, field)
    has_tp = os.path.isdir(tp_prefix + '.feather.pbcor')
    report = audit.audit(prefix, line.rest_frequency, cfg.project['line_free_velocity'], cfg.project['pb_clean'],
                         threshold_sigma=finish_parameters(cfg, line)['threshold_sigma'])
    with open(os.path.join(field_dir(cfg, line, field), 'audit_final.json'), 'w') as handle:
        json.dump(report, handle)
    sigma = report['meta']['sigma']

    pb, _ = images.read(prefix + '.pb')
    residual, _ = images.read(prefix + '.residual')
    mask = images.read(prefix + '.mask')[0] > 0.5
    nchan = pb.shape[2]
    velocity = velocity_kms(images.channel_frequencies(prefix + '.image'), line.rest_frequency)
    inside = pb >= cfg.project['pb_clean']
    spectra = {'7m': _flux_spectrum(prefix + '.image.pbcor', inside)}
    if has_tp:
        spectra['TP'] = _flux_spectrum(tp_prefix + '.tp', inside)
        spectra['7m+TP'] = _flux_spectrum(tp_prefix + '.feather.pbcor', inside)
    residual_in = np.array([np.nanmax(np.abs(residual[:, :, c][inside[:, :, c] & mask[:, :, c]]))
                            if (inside[:, :, c] & mask[:, :, c]).any() else np.nan for c in range(nchan)])
    residual_out = np.array([np.nanmax(residual[:, :, c][inside[:, :, c] & ~mask[:, :, c]]) for c in range(nchan)])
    noise_out = np.array([images.robust_sigma(residual[:, :, c][inside[:, :, c] & ~mask[:, :, c]]) for c in range(nchan)])

    summary = dict(sigma_jybeam=sigma, threshold_jybeam=report['meta']['threshold'], counts=report['meta']['counts'],
                   velocity=velocity.tolist(), flux_jy={k: v.tolist() for k, v in spectra.items()},
                   residual_in_mask=residual_in.tolist(), residual_out_mask=residual_out.tolist(),
                   noise_out_mask=noise_out.tolist())
    if has_tp:
        bright = _bright_channels(spectra['TP'], velocity, cfg.project['line_free_velocity'])
        summary['feather_tp_flux_ratio'] = (float(spectra['7m+TP'][bright].sum() / spectra['TP'][bright].sum())
                                            if bright.any() else None)
    with open(out + '.json', 'w') as handle:
        json.dump(summary, handle)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name, flux in spectra.items():
        axes[0].plot(velocity, flux, lw=0.8, label=name)
    axes[0].set_yscale('symlog', linthresh=10)
    axes[0].set_ylabel(f'flux within pb >= {cfg.project["pb_clean"]} (Jy)')
    axes[0].legend(fontsize=8)
    axes[1].plot(velocity, residual_in / sigma, lw=0.7, label='peak |residual| inside mask')
    axes[1].plot(velocity, residual_out / sigma, lw=0.7, label='peak residual outside mask')
    axes[1].plot(velocity, noise_out / sigma, lw=0.7, label='noise outside mask')
    axes[1].axhline(report['meta']['threshold'] / sigma, color='k', lw=0.5, ls='--')
    axes[1].set_yscale('log')
    axes[1].set_ylabel(f'units of sigma ({sigma * 1e3:.0f} mJy/beam)')
    axes[1].set_xlabel('velocity (km/s)')
    axes[1].legend(fontsize=8)
    title = f'{line.name} field {field.name}: {report["meta"]["counts"]}'
    if has_tp:
        title += f'; feathered/TP flux {summary["feather_tp_flux_ratio"]:.3f}'
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out + '.png', dpi=110)
    plt.close(fig)
    print(f'  {title}', flush=True)
    return 'done'


def mosaic_report(cfg, line, v0: float, v1: float) -> str:
    """Moment-0 maps of the mosaics over [v0, v1] km/s with the noise and field-count maps."""
    out = qa_prefix(cfg, line) + '.png'
    if os.path.exists(out):
        return 'skipped'
    ensure_dir(os.path.dirname(out))
    product = mosaic_prefix(cfg, line)
    panels = []
    for tag in ('7m', '7mTP'):
        path = f'{product}_{tag}.pbcor.fits'
        if os.path.exists(path):
            panels.append((f'{tag} moment 0 ({v0:.0f} to {v1:.0f} km/s)', _moment0(path, line.rest_frequency, v0, v1)))
    header = fits.getheader(f'{product}_7m.pbcor.fits')
    noise = fits.getdata(f'{product}_7m.noise.fits')
    nfields = fits.getdata(f'{product}_7m.nfields.fits').astype(float)
    panels += [('noise per channel (mJy/beam)', noise * 1e3), ('number of fields', np.where(nfields > 0, nfields, np.nan))]
    wcs = WCS(header).celestial
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 9), subplot_kw=dict(projection=wcs))
    top = np.nanpercentile(panels[0][1], 99.5)
    for axis, (title, data) in zip(np.atleast_1d(axes), panels):
        options = dict(vmin=0, vmax=top, cmap='inferno') if 'moment' in title else dict(cmap='viridis')
        image = axis.imshow(data, origin='lower', **options)
        axis.set_title(title, fontsize=9)
        plt.colorbar(image, ax=axis, fraction=0.05)
    fig.suptitle(f'{cfg.project["name"]} {line.name} mosaic', fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return 'done'


def _flux_spectrum(path: str, inside):
    data, _ = images.read(path)
    beam_pixels = images.beam_area_pixels(path)
    return np.array([np.nansum(data[:, :, c][inside[:, :, c]]) for c in range(data.shape[2])]) / beam_pixels


def _moment0(path: str, rest_frequency: float, v0: float, v1: float):
    header = fits.getheader(path)
    data = fits.getdata(path)
    frequency = header['CRVAL3'] + (np.arange(data.shape[0]) + 1 - header['CRPIX3']) * header['CDELT3']
    velocity = velocity_kms(frequency, rest_frequency)
    selected = (velocity >= min(v0, v1)) & (velocity <= max(v0, v1))
    return np.nansum(data[selected], axis=0) * abs(velocity[1] - velocity[0])


def _bright_channels(tp_flux, velocity, line_free_velocity: float):
    """Channels whose total-power flux is well above the line-free scatter and at least a tenth of the peak."""
    tp_flux = np.nan_to_num(np.asarray(tp_flux, float))
    scatter = images.robust_sigma(tp_flux[np.abs(velocity) > line_free_velocity])
    return tp_flux > max(10.0 * scatter, 0.1 * tp_flux.max())
