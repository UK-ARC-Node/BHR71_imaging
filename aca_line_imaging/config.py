"""Configuration file: one project section plus a table of spectral lines.

The file is YAML (or JSON, which YAML includes).  Everything that is specific
to a project or a line lives here; the code holds only the imaging recipe
defaults, which any section of the file may override.
"""
import copy
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

SPEED_OF_LIGHT_KMS = 299792.458

DEFAULTS = {
    'project': {
        'datacolumn': 'data',
        'batch_channels': 48,
        'pb_limit': 0.2,            # image out to this primary-beam level
        'pb_clean': 0.4,            # clean (and measure residuals) only inside this level
        'mosaic_pb_min': 0.2,       # fields contribute to the mosaic above this level
        'line_free_velocity': 100.0,  # |v| (km/s) beyond which channels are taken as line-free
        'tp_weight_suffix': '.sd.weight.fits',
        'tp_cube_suffix': '.sd.fits',
    },
    # Stage-1 tclean recipe: robust multiscale clean with automasking.
    'imaging': {
        'specmode': 'cube', 'outframe': 'LSRK', 'stokes': 'I', 'gridder': 'mosaic', 'mosweight': True,
        'usepointing': False, 'perchanweightdensity': True, 'cell': '1.0arcsec',
        'weighting': 'briggs', 'robust': 0.5, 'interactive': False,
        'usemask': 'auto-multithresh', 'sidelobethreshold': 1.25, 'noisethreshold': 5.0,
        'lownoisethreshold': 2.0, 'minbeamfrac': 0.1, 'negativethreshold': 0.0, 'growiterations': 75,
        'dogrowprune': True, 'minpercentchange': 1.0, 'fastnoise': False,
        'deconvolver': 'multiscale', 'scales': [0, 6, 18], 'smallscalebias': 0.9,
        'cyclefactor': 2.0, 'minpsffraction': 0.3, 'maxpsffraction': 0.8,
        'threshold': '0.2Jy', 'nsigma': 0.0,
    },
    'stage1': {
        'chunk_per_channel': 167,   # minor-cycle iterations per active channel per chunk
        'flux_tolerance': 0.02,     # a channel is quiet when its model flux changes by less than this fraction
        'flux_tolerance_jy': 1.0,   # ... or by less than this absolute amount
        'quiet_chunks': 2,          # successive quiet chunks needed to call a channel converged
        'max_chunks': 24,
    },
    'finish': {
        'cyclefactor': 3.0, 'minpsffraction': 0.5, 'maxpsffraction': 0.8,
        'chunk_per_channel': 300,
        'max_chunks': 20,
        'threshold_sigma': 2.0,     # finishing threshold in units of the field noise
        'accept_tolerance': 0.02,   # a stalled plane within this fraction of the threshold is accepted
        'rebound_factor': 3.0,      # undo a chunk when a plane's residual peak exceeds this times its best
        'mask_nsigma': 3.0,         # signal-mask detection level in the smoothed cube
        'mask_smooth_factor': 2.0,  # smooth to this multiple of the beam before detecting
        'mask_neighbour': 2,        # a detection must repeat this many channels away
    },
}


class ConfigError(ValueError):
    """A missing or inconsistent entry in the configuration file."""


@dataclass
class Field:
    """One 7m mosaic field: its pointing, execution blocks and restoring beam."""
    name: str
    phasecentre: str
    ebs: List[str]
    beam: List[str]                 # fixed restoring beam at project beam_frequency, e.g. ['6.3arcsec', '6.2arcsec', '61deg']
    imsize: Optional[List[int]] = None


@dataclass
class Line:
    """One spectral line: where it is in the data and how its cube is gridded."""
    name: str
    rest_frequency: float           # Hz
    spw: str                        # 7m spectral window(s) in the measurement sets
    start: str                      # tclean start/width/nchan of the output channel grid
    width: str
    nchan: int
    tp_spw: Optional[str] = None
    tp_cubes: Optional[str] = None  # glob overriding the project tp_cubes pattern
    tp_blank_velocity: List[List[float]] = field(default_factory=list)   # [v0, v1] km/s ranges set to zero in TP
    fields: Optional[List[str]] = None       # subset of project fields; default all
    beams: Dict[str, List[str]] = field(default_factory=dict)   # per-field restoring beam overrides
    common_beam: Optional[List[str]] = None
    tclean: dict = field(default_factory=dict)      # stage-1 tclean overrides for every batch of this line
    stage1: dict = field(default_factory=dict)
    finish: dict = field(default_factory=dict)
    overrides: List[dict] = field(default_factory=list)   # [{field, first_channels, tclean, stage1}]


class Config:
    """The parsed configuration file with defaults applied."""

    def __init__(self, raw: dict, path: str = ''):
        self.path = os.path.abspath(path) if path else ''
        self.project = _merged(DEFAULTS['project'], _require(raw, 'project'))
        self.imaging = _merged(DEFAULTS['imaging'], raw.get('imaging', {}))
        self.stage1 = _merged(DEFAULTS['stage1'], raw.get('stage1', {}))
        self.finish = _merged(DEFAULTS['finish'], raw.get('finish', {}))
        for key in ('name', 'work_dir', 'products_dir', 'measurement_sets', 'source_field',
                    'beam_frequency', 'common_beam', 'mosaic'):
            _require(self.project, key, 'project')
        self.fields = {name: Field(name=name, **spec) for name, spec in _require(raw, 'fields').items()}
        self.lines = {name: Line(name=name, **spec) for name, spec in _require(raw, 'lines').items()}
        for line in self.lines.values():
            for name in line.fields or []:
                if name not in self.fields:
                    raise ConfigError(f'line {line.name}: unknown field {name}')
            for rule in line.overrides:
                if rule.get('field') not in self.fields:
                    raise ConfigError(f'line {line.name}: override for unknown field {rule.get("field")}')

    def line_fields(self, line: Line) -> List[Field]:
        """The fields imaged for a line, in configuration order."""
        return [self.fields[n] for n in (line.fields or list(self.fields))]

    def work(self, *parts) -> str:
        return os.path.join(self.project['work_dir'], *parts)

    def products(self, *parts) -> str:
        return os.path.join(self.project['products_dir'], *parts)


def load(path: str) -> Config:
    """Read a YAML or JSON configuration file."""
    with open(path) as handle:
        text = handle.read()
    if path.endswith('.json'):
        raw = json.loads(text)
    else:
        import yaml
        raw = yaml.safe_load(text)
    return Config(raw, path)


def velocity_kms(frequency_hz, rest_frequency_hz):
    """Radio-convention velocity of a frequency relative to a rest frequency."""
    return SPEED_OF_LIGHT_KMS * (1.0 - frequency_hz / rest_frequency_hz)


def _merged(defaults: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(defaults)
    merged.update(overrides or {})
    return merged


def _require(mapping: dict, key: str, section: str = ''):
    if key not in mapping:
        where = f' in section {section}' if section else ''
        raise ConfigError(f'missing configuration entry {key!r}{where}')
    return mapping[key]
