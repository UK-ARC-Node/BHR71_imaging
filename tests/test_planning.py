"""Batches, names, beams and tclean parameters, built from a small in-memory configuration."""
import os
import unittest

from aca_line_imaging.config import Config
from aca_line_imaging.planning import (Batch, batch_label, batch_overrides, channel_batches, common_beam,
                                       emission_first, job_name, scaled_beam, stage1_parameters, tclean_parameters)

RAW = {
    'project': {
        'name': 'TEST', 'work_dir': '/tmp/work', 'products_dir': '/tmp/products',
        'measurement_sets': '/tmp/raw/{eb}.ms', 'source_field': 'SRC',
        'beam_frequency': 220.0e9, 'common_beam': ['7.0arcsec', '6.0arcsec', '50deg'],
        'mosaic': {'centre': 'ICRS 12h00m00s -65d00m00s', 'size': [100, 200]},
        'batch_channels': 10,
    },
    'imaging': {'imsize': [64, 64]},
    'fields': {
        'A': {'phasecentre': 'ICRS 12:00:00 -65:00:00', 'ebs': ['eb1', 'eb2'], 'beam': ['6.6arcsec', '6.0arcsec', '40deg']},
        'B': {'phasecentre': 'ICRS 12:00:10 -65:00:00', 'ebs': ['eb3'], 'beam': ['6.6arcsec', '6.0arcsec', '40deg']},
    },
    'lines': {
        'CO': {'rest_frequency': 230.0e9, 'spw': 42, 'start': '229.9GHz', 'width': '0.25MHz', 'nchan': 25,
               'overrides': [{'field': 'B', 'first_channels': [10],
                              'tclean': {'cyclefactor': 3.0, 'scales': [0, 6]}, 'stage1': {'max_chunks': 5}}]},
        'SiO': {'rest_frequency': 110.0e9, 'spw': 24, 'start': '109.9GHz', 'width': '250kHz', 'nchan': 5,
                'fields': ['B'], 'beams': {'B': ['12arcsec', '11arcsec', '40deg']}},
    },
}


class PlanningTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(RAW)
        self.co, self.sio = self.cfg.lines['CO'], self.cfg.lines['SiO']
        self.a, self.b = self.cfg.fields['A'], self.cfg.fields['B']

    def test_batches_tile_the_cube(self):
        batches = channel_batches(25, 10)
        self.assertEqual(batches, [Batch(0, 9), Batch(10, 19), Batch(20, 24)])
        self.assertEqual(batch_label(batches[2]), 'ch0020-0024')
        self.assertEqual(channel_batches(0, 10), [])

    def test_emission_first_ordering(self):
        ordered = emission_first(channel_batches(25, 10), 12.5)
        self.assertEqual(ordered[0], Batch(10, 19))

    def test_job_name(self):
        self.assertEqual(job_name(self.co, self.a, Batch(0, 9)), 'CO_A_ch0000-0009')

    def test_beam_scaling(self):
        self.assertEqual(scaled_beam(['6.6arcsec', '6.0arcsec', '40deg'], 220.0e9, 110.0e9),
                         ['13.200arcsec', '12.000arcsec', '40deg'])
        self.assertEqual(common_beam(self.cfg, self.co)[0], '6.696arcsec')

    def test_tclean_parameters(self):
        params = tclean_parameters(self.cfg, self.co, self.a, Batch(10, 19))
        self.assertEqual(params['start'], '229902500000.000000Hz')
        self.assertEqual(params['width'], '250000.000000Hz')
        self.assertEqual(params['nchan'], 10)
        self.assertEqual(params['vis'], ['/tmp/work/split/CO/eb1_CO.ms', '/tmp/work/split/CO/eb2_CO.ms'])
        self.assertEqual(params['restoringbeam'], ['6.313arcsec', '5.739arcsec', '40deg'])
        self.assertEqual(params['cyclefactor'], 2.0)
        self.assertEqual(params['scales'], [0, 6, 18])
        self.assertEqual(params['deconvolver'], 'multiscale')

    def test_overrides_apply_to_the_named_batch_only(self):
        self.assertEqual(batch_overrides(self.co, self.b, Batch(10, 19), 'tclean'), {'cyclefactor': 3.0, 'scales': [0, 6]})
        self.assertEqual(batch_overrides(self.co, self.b, Batch(0, 9), 'tclean'), {})
        self.assertEqual(batch_overrides(self.co, self.a, Batch(10, 19), 'tclean'), {})
        self.assertEqual(stage1_parameters(self.cfg, self.co, self.b, Batch(10, 19))['max_chunks'], 5)
        self.assertEqual(stage1_parameters(self.cfg, self.co, self.b, Batch(0, 9))['max_chunks'], 24)

    def test_per_line_field_subset_and_beam_override(self):
        self.assertEqual([f.name for f in self.cfg.line_fields(self.sio)], ['B'])
        self.assertEqual([f.name for f in self.cfg.line_fields(self.co)], ['A', 'B'])
        params = tclean_parameters(self.cfg, self.sio, self.b, Batch(0, 4))
        self.assertEqual(params['restoringbeam'], ['12arcsec', '11arcsec', '40deg'])

    def test_work_paths(self):
        self.assertEqual(self.cfg.work('stage1', 'CO'), os.path.join('/tmp/work', 'stage1', 'CO'))


if __name__ == '__main__':
    unittest.main()
