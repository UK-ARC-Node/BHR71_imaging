"""Per-channel stopping rules.  Pure Python so that they can be replayed in tests.

Stage 1 stops a channel on flux convergence: its model flux has changed by
less than a tolerance for a number of successive chunks.

The finishing pass measures every plane after each chunk and classifies it.
A plane's measurement dictionary holds:

  inmask_absmax   peak |residual| inside the clean mask (None if the mask is empty)
  out_mad         robust noise (1.4826 MAD) of the residual outside the mask
  coh_pos_out     velocity-coherent positive apertures outside the mask
  coh_neg_out     velocity-coherent negative apertures outside the mask
  sum_abs_dmodel  sum |model_now - model_previous| in Jy (None on the first chunk)
  sum_abs_model   sum |model_now| in Jy
  masksum         clean-mask pixels
  mask_changed    the mask differs from the previous chunk
  iters           whether any cleaning happened in this plane during the chunk
  finite          the plane holds finite, non-zero data
"""
from typing import List, Sequence

import numpy as np

STALL_CHUNKS = 3        # worked chunks, on unchanged support, needed to declare a stall
STALL_RANGE = 0.05      # relative spread of peak and noise over those chunks
STALL_MODEL_CHANGE = 0.01   # sum|dM| / sum|M| over those chunks

FINAL_OK = {'converged', 'blank', 'no-data'}
FINAL_REVIEW = {'stalled', 'incomplete', 'unstable'}


def update_quiet_counts(previous_flux, flux, quiet, fraction: float, absolute_jy: float):
    """Stage 1: count successive chunks in which each channel's model flux barely changed.

    A channel is quiet in a chunk when |flux - previous| < max(fraction * |previous|, absolute_jy).
    Its count grows while it stays quiet and resets to zero as soon as it moves again.
    """
    previous_flux, flux = np.asarray(previous_flux, float), np.asarray(flux, float)
    is_quiet = np.abs(flux - previous_flux) < np.maximum(fraction * np.abs(previous_flux), absolute_jy)
    return np.where(is_quiet, np.asarray(quiet) + 1, 0)


def plane_status(history: Sequence[dict], threshold: float, chunk: int, max_chunks: int) -> str:
    """Classify one plane from its measurement history (oldest first, last = just measured).

    Returns one of: no-data, blank, reopen, converged, stalled, incomplete, active.
    """
    latest = history[-1]
    if not latest.get('finite', True):
        return 'no-data'
    if latest['masksum'] == 0:
        return 'reopen' if latest['coh_pos_out'] > 0 else 'blank'
    if latest['coh_pos_out'] > 0:
        return 'reopen'
    if latest['inmask_absmax'] is not None and latest['inmask_absmax'] <= threshold:
        return 'converged'
    if _stalled(history[-STALL_CHUNKS:]):
        return 'stalled'
    if chunk + 1 >= max_chunks:
        return 'incomplete'
    return 'active'


def _stalled(tail: Sequence[dict]) -> bool:
    """Above threshold, but nothing has moved for STALL_CHUNKS worked chunks on an unchanged mask."""
    if len(tail) < STALL_CHUNKS or not all(m.get('iters', 0) > 0 for m in tail):
        return False
    if any(m.get('mask_changed') for m in tail[1:]):
        return False
    peaks = [m['inmask_absmax'] for m in tail]
    noise = [m['out_mad'] for m in tail]
    flat = (_spread(peaks) <= STALL_RANGE * _median(peaks)) and (_spread(noise) <= STALL_RANGE * _median(noise))
    model_static = all(m['sum_abs_dmodel'] is not None
                       and m['sum_abs_dmodel'] <= STALL_MODEL_CHANGE * max(m['sum_abs_model'], 1e-9) for m in tail)
    return flat and model_static


def rebounding_planes(histories: List[List[dict]], threshold: float, factor: float) -> List[int]:
    """Planes whose residual peak is above threshold and more than factor times their best so far."""
    rebounds = []
    for plane, history in enumerate(histories):
        peaks = [m['inmask_absmax'] for m in history if m['inmask_absmax'] is not None and not m.get('rolled_back')]
        if len(peaks) >= 2 and peaks[-1] > threshold and peaks[-1] > factor * min(peaks[:-1]):
            rebounds.append(plane)
    return rebounds


def batch_done(statuses: Sequence[str]) -> bool:
    """True when no plane needs more cleaning (every plane is in a final state)."""
    return all(s in FINAL_OK | FINAL_REVIEW for s in statuses)


def _median(values):
    return sorted(values)[len(values) // 2]


def _spread(values):
    return max(values) - min(values)
