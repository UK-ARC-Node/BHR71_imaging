"""Replay tests for the per-plane stopping rule: the failure modes met during development."""
import unittest

import numpy as np

from aca_line_imaging.stoprule import batch_done, plane_status, rebounding_planes, update_quiet_counts

T = 0.2


def measurement(**overrides):
    base = dict(inmask_absmax=1.0, out_mad=0.3, coh_pos_out=0, coh_neg_out=0, sum_abs_dmodel=10.0,
                sum_abs_model=1000.0, masksum=5000, mask_changed=False, iters=500, finite=True)
    base.update(overrides)
    return base


class PlaneStatusTest(unittest.TestCase):
    def test_slowly_decreasing_flux_with_large_residual_stays_active(self):
        history = [measurement(inmask_absmax=4.8, sum_abs_dmodel=40.0, sum_abs_model=1330.0)] * 4
        self.assertEqual(plane_status(history, T, 5, 24), 'active')

    def test_moving_components_with_constant_net_flux_stay_active(self):
        history = [measurement(inmask_absmax=0.9, sum_abs_dmodel=80.0)] * 3
        self.assertEqual(plane_status(history, T, 5, 24), 'active')

    def test_genuine_stall_above_threshold(self):
        history = [measurement(inmask_absmax=0.45, out_mad=0.31, sum_abs_dmodel=2.0)] * 3
        self.assertEqual(plane_status(history, T, 9, 24), 'stalled')

    def test_stall_blocked_by_mask_change(self):
        history = [measurement(inmask_absmax=0.45, sum_abs_dmodel=2.0),
                   measurement(inmask_absmax=0.45, sum_abs_dmodel=2.0, mask_changed=True),
                   measurement(inmask_absmax=0.45, sum_abs_dmodel=2.0)]
        self.assertEqual(plane_status(history, T, 9, 24), 'active')

    def test_zero_work_chunks_are_not_a_stall(self):
        history = [measurement(inmask_absmax=0.45, sum_abs_dmodel=0.0, iters=0)] * 3
        self.assertEqual(plane_status(history, T, 9, 24), 'active')

    def test_converged(self):
        self.assertEqual(plane_status([measurement(inmask_absmax=0.19)], T, 3, 24), 'converged')

    def test_coherent_emission_outside_mask_reopens(self):
        self.assertEqual(plane_status([measurement(inmask_absmax=0.19, coh_pos_out=6)], T, 3, 24), 'reopen')

    def test_negative_bowls_do_not_block_convergence(self):
        self.assertEqual(plane_status([measurement(inmask_absmax=0.19, coh_neg_out=12)], T, 3, 24), 'converged')

    def test_empty_mask_with_missed_emission_reopens(self):
        history = [measurement(masksum=0, inmask_absmax=None, coh_pos_out=9)]
        self.assertEqual(plane_status(history, T, 3, 24), 'reopen')

    def test_empty_mask_and_nothing_there_is_blank(self):
        self.assertEqual(plane_status([measurement(masksum=0, inmask_absmax=None)], T, 3, 24), 'blank')

    def test_cap_reached_while_still_improving_is_incomplete(self):
        self.assertEqual(plane_status([measurement(inmask_absmax=0.4)], T, 23, 24), 'incomplete')

    def test_no_data(self):
        self.assertEqual(plane_status([measurement(finite=False)], T, 0, 24), 'no-data')


class BatchTest(unittest.TestCase):
    def test_batch_not_done_while_planes_are_open(self):
        self.assertFalse(batch_done(['converged', 'reopen', 'blank']))
        self.assertFalse(batch_done(['converged', 'active']))

    def test_batch_done_with_review_states(self):
        self.assertTrue(batch_done(['converged', 'stalled', 'blank', 'incomplete']))

    def test_rebound_detected_only_above_threshold_and_factor(self):
        steady = [measurement(inmask_absmax=p) for p in (1.0, 0.5, 0.4)]
        rebound = [measurement(inmask_absmax=p) for p in (1.0, 0.3, 1.0)]
        tiny = [measurement(inmask_absmax=p) for p in (0.1, 0.05, 0.19)]     # rebounds but stays below T
        self.assertEqual(rebounding_planes([steady, rebound, tiny], T, 3.0), [1])

    def test_rolled_back_chunks_are_ignored(self):
        history = [measurement(inmask_absmax=1.0), measurement(inmask_absmax=0.3),
                   measurement(inmask_absmax=1.0, rolled_back=True)]
        self.assertEqual(rebounding_planes([history], T, 3.0), [])


class FluxConvergenceTest(unittest.TestCase):
    def test_quiet_counts_grow_and_reset(self):
        quiet = np.zeros(3, int)
        quiet = update_quiet_counts([100.0, 100.0, 0.5], [101.0, 110.0, 1.2], quiet, 0.02, 1.0)
        self.assertEqual(quiet.tolist(), [1, 0, 1])      # 1%: quiet; 10%: not; 0.7 Jy < 1 Jy: quiet
        quiet = update_quiet_counts([101.0, 110.0, 1.2], [101.5, 110.5, 5.0], quiet, 0.02, 1.0)
        self.assertEqual(quiet.tolist(), [2, 1, 0])


if __name__ == '__main__':
    unittest.main()
