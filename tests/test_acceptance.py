"""Finishing decisions and the acceptance rule for finished batches."""
import unittest

from aca_line_imaging.acceptance import accept_finish, finish_action


def state(statuses, final_peaks, stage1_peaks, threshold=0.2, diverged=None):
    history = {str(c): [dict(inmask_absmax=p)] for c, p in enumerate(stage1_peaks)}
    return dict(threshold=threshold, status_final=statuses, final_inmask_absmax=final_peaks, history=history,
                diverged=diverged)


class FinishActionTest(unittest.TestCase):
    def test_blank_batch_is_skipped(self):
        self.assertEqual(finish_action(['blank', 'no-data', 'blank']), 'skip-blank')

    def test_converged_batch_is_kept(self):
        self.assertEqual(finish_action(['converged', 'blank']), 'keep-converged')

    def test_anything_unfinished_is_finished(self):
        for status in ('residual-limited', 'missed', 'above-threshold'):
            self.assertEqual(finish_action(['converged', status]), 'finish')


class AcceptFinishTest(unittest.TestCase):
    def test_all_converged(self):
        ok, _ = accept_finish(state(['converged', 'blank'], [0.19, None], [1.0, None]), 0.02)
        self.assertTrue(ok)

    def test_stalled_within_tolerance(self):
        ok, _ = accept_finish(state(['converged', 'stalled'], [0.19, 0.203], [1.0, 1.0]), 0.02)
        self.assertTrue(ok)

    def test_stalled_no_worse_than_stage1(self):
        ok, _ = accept_finish(state(['stalled'], [0.5], [0.6]), 0.02)
        self.assertTrue(ok)

    def test_stalled_worse_than_stage1_and_above_tolerance_is_rejected(self):
        ok, reason = accept_finish(state(['stalled'], [0.5], [0.4]), 0.02)
        self.assertFalse(ok)
        self.assertIn('plane 0', reason)

    def test_unstable_accepted_only_when_no_worse(self):
        self.assertTrue(accept_finish(state(['unstable'], [0.3], [0.3]), 0.02)[0])
        self.assertFalse(accept_finish(state(['unstable'], [0.31], [0.3]), 0.02)[0])
        self.assertFalse(accept_finish(state(['unstable'], [0.203], [0.1]), 0.02)[0])   # tolerance does not apply

    def test_incomplete_and_diverged_are_rejected(self):
        self.assertFalse(accept_finish(state(['incomplete'], [0.203], [1.0]), 0.02)[0])
        self.assertFalse(accept_finish(state(['converged'], [0.1], [1.0], diverged={'chunk': 3}), 0.02)[0])


if __name__ == '__main__':
    unittest.main()
