"""Assemble one field of one line: choose the accepted batch versions, join them, feather with
total power, smooth to the common beam and export FITS products with a noise estimate."""
import glob
import json
import os

import numpy as np
from casatasks import exportfits, feather, impbcor, importfits, imregrid, imsmooth

from . import images
from .acceptance import accept_finish
from .config import velocity_kms
from .planning import common_beam, ensure_dir, export_prefix, field_dir, finish_dir, finish_parameters, stage1_dir
from .prepare import batches, concatenate_batches

NOISE_PB = 0.5      # primary-beam level above which the line-free noise is measured


def final_prefix(cfg, line, field) -> str:
    return os.path.join(field_dir(cfg, line, field), f'{line.name}_{field.name}.7m')


def feather_prefix(cfg, line, field) -> str:
    return os.path.join(field_dir(cfg, line, field), f'{line.name}_{field.name}.7mTP')


def run(cfg, line, field) -> str:
    """Assemble one field; skipped once its noise file (the last product) exists."""
    out = export_prefix(cfg, line, field)
    if os.path.exists(out + '_noise.json'):
        return 'skipped'
    ensure_dir(os.path.dirname(out))
    os.chdir(ensure_dir(field_dir(cfg, line, field)))
    selection = select_batches(cfg, line, field)
    with open(os.path.join(field_dir(cfg, line, field), 'selection.json'), 'w') as handle:
        json.dump(selection, handle, indent=1)
    for entry in selection:
        print(f'  {entry["batch"]}: {entry["why"]}', flush=True)

    prefix = final_prefix(cfg, line, field)
    concatenate_batches(cfg, line, field, [e['dir'] for e in selection], prefix)
    tp_prefix = None
    if _tp_cubes(cfg, line):
        tp_prefix = feather_prefix(cfg, line, field)
        feather_total_power(cfg, line, prefix, tp_prefix)
    export_field(cfg, line, prefix, tp_prefix, out)
    return 'done'


def select_batches(cfg, line, field):
    """Per batch: the finishing-pass version when it exists and is accepted, else stage 1."""
    tolerance = finish_parameters(cfg, line)['accept_tolerance']
    selection = []
    for batch in batches(cfg, line):
        s1 = stage1_dir(cfg, line, field, batch)
        if not os.path.exists(os.path.join(s1, 'DONE')):
            raise RuntimeError(f'stage 1 not finished: {s1}')
        chosen, why = s1, 'stage 1'
        fin = finish_dir(cfg, line, field, batch)
        if os.path.exists(os.path.join(fin, 'DONE')):
            chosen, why = fin, 'finished'
        elif os.path.exists(os.path.join(fin, 'REVIEW')):
            with open(os.path.join(fin, 'state.json')) as handle:
                accepted, reason = accept_finish(json.load(handle), tolerance)
            if accepted:
                chosen, why = fin, f'finished, accepted: {reason}'
            else:
                why = f'stage 1 (finishing rejected: {reason})'
        selection.append(dict(batch=os.path.basename(s1), dir=chosen, why=why))
    return selection


def feather_total_power(cfg, line, prefix: str, out: str):
    """Weight-combine the TP cubes onto the 7m grid, multiply by the 7m primary beam, feather, PB-correct."""
    images.remove(*glob.glob(out + '.*'))
    template = prefix + '.pb'
    pb, shape = images.read(template)
    numerator = denominator = None
    tp_beam = None
    for cube in _tp_cubes(cfg, line):
        weight = cube[:-len(cfg.project['tp_cube_suffix'])] + cfg.project['tp_weight_suffix']
        regridded = []
        for source, tag in ((cube, 'cube'), (weight, 'weight')):
            tmp = f'{out}.tmp_{tag}'
            importfits(fitsimage=source, imagename=tmp, overwrite=True)
            try:
                imregrid(imagename=tmp, template=template, output=tmp + '.rg', asvelocity=False, overwrite=True)
            except RuntimeError:
                break
            if not os.path.isdir(tmp + '.rg'):
                break
            regridded.append(images.read(tmp + '.rg')[0])
        if len(regridded) < 2:
            print(f'  TP cube {os.path.basename(cube)} does not overlap this field', flush=True)
            continue
        tp_beam = images.beam(f'{out}.tmp_cube')
        data, w = regridded
        w = np.where(np.isfinite(data) & np.isfinite(w) & (w > 0), w, 0.0)
        data = np.where(w > 0, data, 0.0)
        numerator = data * w if numerator is None else numerator + data * w
        denominator = w if denominator is None else denominator + w
        print(f'  TP cube {os.path.basename(cube)} used', flush=True)
    if tp_beam is None:
        raise RuntimeError(f'no total-power cube overlaps {prefix}')
    combined = np.where(denominator > 0, numerator / np.maximum(denominator, 1e-30), 0.0)
    velocity = velocity_kms(images.channel_frequencies(template), line.rest_frequency)
    for v0, v1 in line.tp_blank_velocity:
        combined[:, :, (velocity >= min(v0, v1)) & (velocity <= max(v0, v1))] = 0.0

    images.new_like(template, out + '.tp', combined)
    images.set_beam(out + '.tp', tp_beam['major'], tp_beam['minor'], tp_beam['pa'])
    images.new_like(out + '.tp', out + '.tp_x_pb', combined * pb)
    feather(imagename=out + '.feather', highres=prefix + '.image', lowres=out + '.tp_x_pb', sdfactor=1.0)
    impbcor(imagename=out + '.feather', pbimage=template, outfile=out + '.feather.pbcor',
            cutoff=cfg.project['pb_limit'], overwrite=True)
    images.remove(*glob.glob(out + '.tmp_*'))


def export_field(cfg, line, prefix: str, tp_prefix, out: str):
    """FITS at native resolution and at the common beam, plus the line-free noise at the common beam."""
    native = [(prefix + '.image.pbcor', '7m.pbcor'), (prefix + '.pb', '7m.pb'), (prefix + '.residual', '7m.residual')]
    if tp_prefix:
        native.append((tp_prefix + '.feather.pbcor', '7m+TP.feather.pbcor'))
    for source, tag in native:
        exportfits(imagename=source, fitsimage=f'{out}_{tag}.fits', velocity=False, dropdeg=True, dropstokes=True,
                   overwrite=True)
    beam = common_beam(cfg, line)
    smoothed = [(prefix + '.image', '7m')] + ([(tp_prefix + '.feather', '7mTP')] if tp_prefix else [])
    for source, tag in smoothed:
        target = f'{prefix}.{tag}.common'
        imsmooth(imagename=source, kernel='gaussian', major=beam[0], minor=beam[1], pa=beam[2], targetres=True,
                 outfile=target, overwrite=True)
        exportfits(imagename=target, fitsimage=f'{out}_{tag}_flat_common.fits', velocity=False, dropdeg=True,
                   dropstokes=True, overwrite=True)
    data, _ = images.read(f'{prefix}.7m.common')
    pb, _ = images.read(prefix + '.pb')
    velocity = velocity_kms(images.channel_frequencies(prefix + '.image'), line.rest_frequency)
    free = np.abs(velocity) > cfg.project['line_free_velocity']
    sigma = images.robust_sigma(data[:, :, free][pb[:, :, free] >= NOISE_PB])
    with open(out + '_noise.json', 'w') as handle:
        json.dump(dict(sigma_jybeam=sigma, n_line_free=int(free.sum()), common_beam=beam), handle)
    print(f'  noise at common beam {sigma:.4f} Jy/beam ({int(free.sum())} line-free channels)', flush=True)


def _tp_cubes(cfg, line):
    pattern = line.tp_cubes or (cfg.project.get('tp_cubes') if line.tp_spw is not None else None)
    if not pattern:
        return []
    return sorted(glob.glob(pattern.format(tp_spw=line.tp_spw)))
