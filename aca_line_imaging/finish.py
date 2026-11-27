"""Stage 2: finishing pass on one batch.

Starts from the stage-1 products, replaces the clean mask with the field's fixed signal mask and
cleans on with a conservative major-cycle cadence to the threshold.  After every chunk each plane is
measured and classified (stoprule.plane_status); planes that are converged, stalled or blank are
frozen by zeroing their mask.  If any plane's residual peak rebounds above `rebound_factor` times its
best so far, the chunk is undone from a checkpoint and that plane is frozen as 'unstable'.  The final
residual is recomputed from the final model and the batch is marked DONE (every plane converged or
blank) or REVIEW (anything else; the assembly step then applies the acceptance rule).
"""
import json
import os
import shutil
import time

import numpy as np
from casatasks import tclean

from . import images
from .planning import Batch, ensure_dir, finish_dir, finish_parameters, job_name, stage1_dir, tclean_parameters
from .prepare import audit_path, signal_mask_path
from .stoprule import batch_done, plane_status, rebounding_planes

AUTOMASK_KEYS = ('sidelobethreshold', 'noisethreshold', 'lownoisethreshold', 'minbeamfrac', 'negativethreshold',
                 'growiterations', 'dogrowprune', 'minpercentchange', 'fastnoise', 'pbmask')
COPIED = ('.model', '.residual', '.mask', '.psf', '.pb', '.sumwt', '.weight')
CHECKPOINTED = ('.model', '.residual', '.mask')


def threshold_jy(cfg, line, field) -> float:
    with open(audit_path(cfg, line, field)) as handle:
        return float(json.load(handle)['meta']['threshold'])


def run(cfg, line, field, batch: Batch, parallel: bool = False) -> str:
    """Finish one batch; returns 'done', 'review' or 'skipped'."""
    workdir = ensure_dir(finish_dir(cfg, line, field, batch))
    if any(os.path.exists(os.path.join(workdir, tag)) for tag in ('DONE', 'REVIEW')):
        return 'skipped'
    os.chdir(workdir)
    name = job_name(line, field, batch)
    settings = finish_parameters(cfg, line)
    threshold = threshold_jy(cfg, line, field)
    params = tclean_parameters(cfg, line, field, batch)
    for key in AUTOMASK_KEYS:
        params.pop(key, None)
    params.update(imagename=name, savemodel='none', parallel=parallel, fullsummary=False, usemask='user', mask='',
                  threshold=f'{threshold}Jy', nsigma=0.0, cyclefactor=settings['cyclefactor'],
                  minpsffraction=settings['minpsffraction'], maxpsffraction=settings['maxpsffraction'])
    nchan = params['nchan']

    source = stage1_dir(cfg, line, field, batch)
    for ext in COPIED:
        images.remove(name + ext)
        if os.path.isdir(os.path.join(source, name + ext)):
            shutil.copytree(os.path.join(source, name + ext), name + ext)
    support = np.load(signal_mask_path(cfg, line, field))['mask'][:, :, batch.first:batch.last + 1].astype(bool)
    _, mask_shape = images.read(name + '.mask')
    images.write(name + '.mask', support, mask_shape)
    pb, _ = images.read(name + '.pb')
    good = pb[:, :, nchan // 2] >= cfg.project['pb_clean']
    # Fresh residual of the stage-1 model inside the new mask, without cleaning.
    tclean(**dict(params, niter=0, restart=True, calcres=True, calcpsf=False, restoration=False, pbcor=False))

    histories = [[] for _ in range(nchan)]
    state = dict(threshold=threshold, events=[], history={})
    statuses = ['active'] * nchan
    previous_model = None
    for chunk in range(settings['max_chunks'] + 1):
        residual, _ = images.read(name + '.residual')
        model, _ = images.read(name + '.model')
        statuses_before = list(statuses)
        for c in range(nchan):
            histories[c].append(_measure(residual[:, :, c], model[:, :, c],
                                         None if previous_model is None else previous_model[:, :, c],
                                         support[:, :, c] & good, good))
            if statuses[c] == 'active':
                live = [m for m in histories[c] if not m.get('rolled_back')]
                statuses[c] = plane_status(live, threshold, chunk, settings['max_chunks'] + 1)
        rebounds = rebounding_planes(histories, threshold, settings['rebound_factor'])
        if rebounds and previous_model is not None:
            _restore_checkpoint(name)
            model, _ = images.read(name + '.model')
            for c in range(nchan):
                histories[c][-1]['rolled_back'] = True
                statuses[c] = 'unstable' if c in rebounds else statuses_before[c]
            state['events'].append(dict(chunk=chunk, rollback_planes=rebounds))
            print(f'chunk {chunk}: undone, planes {rebounds} frozen as unstable', flush=True)
        elif previous_model is not None and all(histories[c][-1]['iters'] == 0
                                                for c in range(nchan) if statuses[c] == 'active'):
            for c in range(nchan):
                if statuses[c] == 'active':
                    statuses[c] = 'stalled'
            state['events'].append(dict(chunk=chunk, zero_change_stop=True))
        counts = _counts(statuses)
        state['events'].append(dict(chunk=chunk, time=time.time(), counts=counts))
        state.update(status=statuses, history={str(c): histories[c] for c in range(nchan)})
        _save(state)
        print(f'chunk {chunk}: {counts}', flush=True)
        if batch_done(statuses) or chunk == settings['max_chunks']:
            break
        active_mask = support.copy()
        for c, status in enumerate(statuses):
            if status != 'active':
                active_mask[:, :, c] = False
        images.write(name + '.mask', active_mask, mask_shape)
        _checkpoint(name)
        previous_model = model
        result = tclean(**dict(params, niter=settings['chunk_per_channel'] * statuses.count('active'), restart=True,
                               calcres=False, calcpsf=False, restoration=False, pbcor=False))
        stopcode = result.get('stopcode') if isinstance(result, dict) else None
        state['events'][-1]['stopcode'] = stopcode
        if not isinstance(result, dict) or stopcode in (5, 6):
            _restore_checkpoint(name)
            state['diverged'] = dict(chunk=chunk, stopcode=stopcode)
            print(f'chunk {chunk}: tclean diverged (stopcode {stopcode}), undone', flush=True)
            break

    images.write(name + '.mask', support, mask_shape)
    tclean(**dict(params, niter=0, restart=True, calcres=True, calcpsf=False, restoration=True, pbcor=True))
    residual, _ = images.read(name + '.residual')
    final_peaks = []
    for c in range(nchan):
        in_mask = support[:, :, c] & good
        final_peaks.append(float(np.nanmax(np.abs(residual[:, :, c][in_mask]))) if in_mask.any() else None)
        if statuses[c] == 'converged' and not (final_peaks[c] is not None and final_peaks[c] <= threshold):
            statuses[c] = 'above-target-final'
    state.update(final_inmask_absmax=final_peaks, status_final=statuses, final_counts=_counts(statuses))
    _save(state)
    accepted = not state.get('diverged') and all(s in ('converged', 'blank') for s in statuses)
    tag = 'DONE' if accepted else 'REVIEW'
    with open(tag, 'w') as handle:
        json.dump(dict(counts=state['final_counts'], diverged=state.get('diverged')), handle)
    print(f'{tag}: {state["final_counts"]}', flush=True)
    return tag.lower()


def _measure(residual, model, previous_model, in_mask, good) -> dict:
    """One plane's measurements for stoprule.plane_status."""
    outside = good & ~in_mask
    changed = None if previous_model is None else float(np.nansum(np.abs(model - previous_model)))
    return dict(
        inmask_absmax=float(np.nanmax(np.abs(residual[in_mask]))) if in_mask.any() else None,
        out_mad=images.robust_sigma(residual[outside]) if outside.any() else 0.0,
        coh_pos_out=0, coh_neg_out=0,       # the signal mask is fixed, so nothing can reopen a plane
        masksum=int(in_mask.sum()), mask_changed=False,
        sum_abs_dmodel=changed, sum_abs_model=float(np.nansum(np.abs(model))),
        iters=0 if changed is None else int(changed > 0),
        finite=bool(np.isfinite(residual[good]).all() and np.nanmax(np.abs(residual[good])) > 0))


def _checkpoint(name: str):
    images.remove('checkpoint')
    os.makedirs('checkpoint')
    for ext in CHECKPOINTED:
        shutil.copytree(name + ext, os.path.join('checkpoint', name + ext))


def _restore_checkpoint(name: str):
    for ext in CHECKPOINTED:
        images.remove(name + ext)
        shutil.copytree(os.path.join('checkpoint', name + ext), name + ext)


def _counts(statuses):
    return {s: statuses.count(s) for s in sorted(set(statuses))}


def _save(state: dict):
    with open('state.json.tmp', 'w') as handle:
        json.dump(state, handle)
    os.replace('state.json.tmp', 'state.json')
