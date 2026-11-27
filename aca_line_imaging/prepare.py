"""Between the stages, per field and line: join the stage-1 batches, audit them and build the signal mask."""
import json
import os

import numpy as np

from . import audit, images, signal_mask
from .planning import batch_label, channel_batches, ensure_dir, field_dir, finish_parameters, job_name, stage1_dir

CUBE_EXTENSIONS = ('image', 'image.pbcor', 'residual', 'model', 'pb', 'mask')


def stage1_prefix(cfg, line, field) -> str:
    return os.path.join(field_dir(cfg, line, field), f'{line.name}_{field.name}.stage1')


def audit_path(cfg, line, field) -> str:
    return os.path.join(field_dir(cfg, line, field), 'audit_stage1.json')


def signal_mask_path(cfg, line, field) -> str:
    return os.path.join(field_dir(cfg, line, field), 'signal_mask.npz')


def batches(cfg, line):
    return channel_batches(line.nchan, cfg.project['batch_channels'])


def run(cfg, line, field) -> str:
    """Join, audit and mask one field of one line; skipped once the signal mask exists."""
    outdir = ensure_dir(field_dir(cfg, line, field))
    if os.path.exists(signal_mask_path(cfg, line, field)):
        return 'skipped'
    missing = [job_name(line, field, b) for b in batches(cfg, line)
               if not os.path.exists(os.path.join(stage1_dir(cfg, line, field, b), 'DONE'))]
    if missing:
        raise RuntimeError(f'stage 1 not finished for {line.name} {field.name}: {missing}')
    os.chdir(outdir)
    prefix = stage1_prefix(cfg, line, field)
    concatenate_batches(cfg, line, field, [stage1_dir(cfg, line, field, b) for b in batches(cfg, line)], prefix)

    finish = finish_parameters(cfg, line)
    report = audit.audit(prefix, line.rest_frequency, cfg.project['line_free_velocity'], cfg.project['pb_clean'],
                         threshold_sigma=finish['threshold_sigma'])
    with open(audit_path(cfg, line, field), 'w') as handle:
        json.dump(report, handle)
    print(f'audit: sigma {report["meta"]["sigma"]:.4f} Jy/beam, threshold {report["meta"]["threshold"]:.4f}, '
          f'{report["meta"]["counts"]}', flush=True)

    result = signal_mask.build(prefix, line.rest_frequency, cfg.project['line_free_velocity'], cfg.project['pb_clean'],
                               finish['mask_nsigma'], finish['mask_smooth_factor'], finish['mask_neighbour'])
    np.savez_compressed(signal_mask_path(cfg, line, field), **result)
    print(f'signal mask: {int(result["stage1"].sum())} -> {int(result["mask"].sum())} pixels', flush=True)
    return 'done'


def concatenate_batches(cfg, line, field, batch_dirs, prefix: str):
    """Join batch products into full cubes at `prefix`, checking that the batches tile the line's grid."""
    expected = [batch_label(b) for b in batches(cfg, line)]
    names = [os.path.basename(d) for d in batch_dirs]
    if names != expected:
        raise RuntimeError(f'batches {names} do not tile the channel grid {expected}')
    for ext in CUBE_EXTENSIONS:
        inputs = [os.path.join(d, f'{line.name}_{field.name}_{os.path.basename(d)}.{ext}') for d in batch_dirs]
        images.concatenate(inputs, f'{prefix}.{ext}')
