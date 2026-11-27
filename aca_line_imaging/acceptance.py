"""Which batches need the finishing pass, and whether a finished batch replaces its stage-1 version."""
from typing import Sequence, Tuple

NEEDS_FINISHING = {'residual-limited', 'missed', 'above-threshold'}


def finish_action(statuses: Sequence[str]) -> str:
    """Decide from the stage-1 audit of a batch's planes whether to finish it.

    'skip-blank'      every plane is blank or has no data
    'keep-converged'  every plane is already converged (or blank)
    'finish'          at least one plane is limited by residual emission, missed by the mask or above threshold
    """
    counts = set(statuses)
    if counts <= {'blank', 'no-data'}:
        return 'skip-blank'
    if not counts & NEEDS_FINISHING:
        return 'keep-converged'
    return 'finish'


def accept_finish(state: dict, tolerance: float) -> Tuple[bool, str]:
    """Accept a finished batch when every plane reached the threshold, or stopped acceptably close to it.

    A batch marked DONE is accepted outright.  Otherwise it is accepted when nothing diverged and every
    plane that did not converge is either within `tolerance` of the threshold, or no worse than the
    stage-1 model measured on the same (signal) mask.  The stage-1 measurement is the first entry in
    each plane's history, taken before any finishing cleaning.
    """
    if state.get('diverged'):
        return False, 'diverged'
    threshold = state['threshold']
    statuses = state['status_final']
    final_peaks = state['final_inmask_absmax']
    open_planes = [c for c, status in enumerate(statuses) if status not in ('converged', 'blank', 'no-data')]
    if not open_planes:
        return True, 'all planes converged'
    for c in open_planes:
        peak = final_peaks[c]
        stage1_peak = state['history'][str(c)][0]['inmask_absmax']
        no_worse = stage1_peak is not None and peak is not None and peak <= stage1_peak
        within_tolerance = peak is not None and peak <= (1.0 + tolerance) * threshold
        if statuses[c] in ('stalled', 'above-target-final'):
            if not (within_tolerance or no_worse):
                return False, f'plane {c} {statuses[c]} at {peak} (threshold {threshold}, stage 1 {stage1_peak})'
        elif statuses[c] == 'unstable':
            if not no_worse:
                return False, f'plane {c} unstable at {peak} (stage 1 {stage1_peak})'
        else:
            return False, f'plane {c} {statuses[c]}: still improving when the chunk cap was reached'
    return True, f'{len(open_planes)} open planes within tolerance or no worse than stage 1'
