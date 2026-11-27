"""Configuration parsing: defaults, validation and the shipped BHR71 example."""
import os
import unittest

from aca_line_imaging import config
from aca_line_imaging.planning import channel_batches, tclean_parameters

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'bhr71.yaml')


class ConfigTest(unittest.TestCase):
    def test_bhr71_example_loads_with_defaults(self):
        cfg = config.load(EXAMPLE)
        self.assertEqual(sorted(cfg.fields), ['A', 'B', 'C', 'D', 'E'])
        self.assertEqual(len(cfg.lines), 12)
        self.assertEqual(cfg.imaging['scales'], [0, 6, 18])
        self.assertEqual(cfg.imaging['threshold'], '0.2Jy')
        self.assertEqual(cfg.stage1['chunk_per_channel'], 167)
        self.assertEqual(cfg.finish['rebound_factor'], 3.0)
        self.assertEqual(cfg.project['pb_clean'], 0.4)

    def test_bhr71_override_reaches_the_right_batch(self):
        cfg = config.load(EXAMPLE)
        co, d = cfg.lines['12CO'], cfg.fields['D']
        batches = channel_batches(co.nchan, cfg.project['batch_channels'])
        core = [b for b in batches if b.first == 432][0]
        self.assertEqual(tclean_parameters(cfg, co, d, core)['scales'], [0, 6])
        self.assertEqual(tclean_parameters(cfg, co, d, batches[0])['scales'], [0, 6, 18])

    def test_missing_section_is_reported(self):
        with self.assertRaises(config.ConfigError):
            config.Config({'project': {}, 'fields': {}, 'lines': {}})

    def test_unknown_field_in_line_is_reported(self):
        raw = {'project': dict(name='x', work_dir='w', products_dir='p', measurement_sets='m', source_field='s',
                               beam_frequency=1.0, common_beam=['1arcsec', '1arcsec', '0deg'], mosaic={}),
               'fields': {'A': dict(phasecentre='c', ebs=['e'], beam=['1arcsec', '1arcsec', '0deg'])},
               'lines': {'L': dict(rest_frequency=1.0, spw=0, start='1Hz', width='1Hz', nchan=1, fields=['Z'])}}
        with self.assertRaises(config.ConfigError):
            config.Config(raw)

    def test_velocity(self):
        self.assertAlmostEqual(config.velocity_kms(230.538e9, 230.538e9), 0.0)
        self.assertAlmostEqual(config.velocity_kms(230.538e9 * (1 - 10.0 / config.SPEED_OF_LIGHT_KMS), 230.538e9), 10.0)


if __name__ == '__main__':
    unittest.main()
