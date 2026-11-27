"""Stage 1: robust multiscale clean of one channel batch, in chunks, stopping on flux convergence.

Each chunk is a tclean call with niter proportional to the number of channels that are still
changing.  After every chunk the model flux of every channel is compared with the previous chunk;
a channel that has been quiet for `quiet_chunks` successive chunks is converged.  The batch stops
when every channel is converged, when tclean reaches the threshold, or at `max_chunks`.  A
divergence reported by tclean marks the batch FAILED.  The loop is resumable: an interrupted
batch continues from its last recorded chunk.
"""
import json
import os
import time

import numpy as np
from casatasks import tclean

from . import images
from .planning import Batch, ensure_dir, job_name, stage1_dir, stage1_parameters, tclean_parameters
from .stoprule import update_quiet_counts

THRESHOLD_REACHED = {2, 7, 8, 9}     # tclean stop codes: threshold, zero mask, n-sigma
DIVERGED = {5, 6}


def run(cfg, line, field, batch: Batch, parallel: bool = False) -> str:
    """Clean one batch; returns 'done', 'failed' or 'skipped'."""
    workdir = ensure_dir(stage1_dir(cfg, line, field, batch))
    if os.path.exists(os.path.join(workdir, 'DONE')):
        return 'skipped'
    os.chdir(workdir)
    name = job_name(line, field, batch)
    params = tclean_parameters(cfg, line, field, batch)
    params.update(imagename=name, savemodel='none', parallel=parallel, fullsummary=False)
    loop = stage1_parameters(cfg, line, field, batch)
    nchan = params['nchan']

    state = _resume_state(name)
    history = state['history']
    quiet = np.array(state['quiet']) if state.get('quiet') is not None else None
    previous = np.array(history[-1]['chan_flux']) if history else None
    started = time.time() - (history[-1]['elapsed_s'] if history else 0.0)
    reason = 'max_chunks'
    for chunk in range(len(history), loop['max_chunks']):
        active = int((quiet < loop['quiet_chunks']).sum()) if quiet is not None else nchan
        call = dict(params, niter=max(500, loop['chunk_per_channel'] * max(active, 1)),
                    restoration=False, pbcor=False)
        if chunk > 0:
            call.update(restart=True, calcres=False, calcpsf=False)
        result = tclean(**call)
        if not isinstance(result, dict) or 'iterdone' not in result:
            return _fail(f'tclean returned {result!r} in chunk {chunk}')
        flux = _channel_flux(name)
        if quiet is None:
            quiet = np.zeros(len(flux), int)
        if previous is not None:
            quiet = update_quiet_counts(previous, flux, quiet, loop['flux_tolerance'], loop['flux_tolerance_jy'])
        previous = flux
        stopcode = result.get('stopcode')
        history.append(dict(chunk=chunk, model_flux=float(flux.sum()), chan_flux=flux.tolist(), n_active=active,
                            stopcode=stopcode, stop=result.get('stopDescription'), iterdone=result.get('iterdone'),
                            nmajor=result.get('nmajordone'), elapsed_s=time.time() - started))
        state.update(history=history, quiet=quiet.tolist())
        _save(state)
        print(f'chunk {chunk}: flux {flux.sum():.1f} Jy, active {active}, converged '
              f'{int((quiet >= loop["quiet_chunks"]).sum())}/{len(flux)}, stopcode {stopcode}', flush=True)
        if stopcode in DIVERGED:
            return _fail(f'divergence (stopcode {stopcode}) in chunk {chunk}')
        if stopcode in THRESHOLD_REACHED:
            reason = f'stopcode-{stopcode}'
            break
        if (quiet >= loop['quiet_chunks']).all():
            reason = 'flux-converged'
            break

    tclean(**dict(params, niter=0, restart=True, calcres=False, calcpsf=False, restoration=True, pbcor=True))
    products = ('.image', '.image.pbcor', '.residual', '.model', '.pb', '.psf', '.mask')
    valid = all(os.path.isdir(name + ext) for ext in products)
    state.update(reason=reason, runtime_s=time.time() - started, valid=valid)
    _save(state)
    if not valid:
        return _fail(f'missing products after {reason}')
    with open('DONE', 'w') as handle:
        handle.write(reason + '\n')
    return 'done'


def _resume_state(name: str) -> dict:
    """Continue an interrupted loop if its record and products are intact, otherwise start afresh."""
    if os.path.exists('FAILED'):
        os.remove('FAILED')
    if os.path.exists('loop.json'):
        with open('loop.json') as handle:
            state = json.load(handle)
        if state.get('history') and os.path.isdir(name + '.model') and os.path.isdir(name + '.residual'):
            return state
    images.remove(*[p for p in os.listdir('.') if p.startswith(name + '.')])
    return {'name': name, 'history': [], 'quiet': None}


def _channel_flux(name: str):
    model, _ = images.read(name + '.model')
    return np.nansum(model, axis=(0, 1))


def _save(state: dict):
    with open('loop.json.tmp', 'w') as handle:
        json.dump(state, handle, indent=1)
    os.replace('loop.json.tmp', 'loop.json')


def _fail(message: str) -> str:
    with open('FAILED', 'w') as handle:
        handle.write(message + '\n')
    print('FAILED:', message, flush=True)
    return 'failed'
