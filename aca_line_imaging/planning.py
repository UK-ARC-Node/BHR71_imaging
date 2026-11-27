"""Channel batches, job names, work-directory layout and tclean parameters.

Everything here is pure Python: it decides *what* to run, never runs it.
"""
import glob
import os
from collections import namedtuple
from typing import List

from .config import Config, ConfigError, Field, Line

Batch = namedtuple('Batch', 'first last')      # inclusive channel range within the line's cube


def channel_batches(nchan: int, width: int) -> List[Batch]:
    """Split nchan channels into consecutive batches of at most width channels."""
    return [Batch(c, min(c + width, nchan) - 1) for c in range(0, nchan, width)]


def emission_first(batches: List[Batch], centre_channel: float) -> List[Batch]:
    """Order batches by distance from a channel so the hardest (line-core) ones start first."""
    return sorted(batches, key=lambda b: abs((b.first + b.last) / 2.0 - centre_channel))


def batch_label(batch: Batch) -> str:
    return f'ch{batch.first:04d}-{batch.last:04d}'


def job_name(line: Line, field: Field, batch: Batch) -> str:
    return f'{line.name}_{field.name}_{batch_label(batch)}'


def scaled_beam(beam: List[str], reference_frequency: float, frequency: float) -> List[str]:
    """Scale a fixed restoring beam from its reference frequency to another (same uv coverage)."""
    scale = reference_frequency / frequency

    def scaled(quantity):
        value, unit = _split_quantity(quantity)
        return f'{value * scale:.3f}{unit}'

    return [scaled(beam[0]), scaled(beam[1]), beam[2]]


def restoring_beam(cfg: Config, line: Line, field: Field) -> List[str]:
    if field.name in line.beams:
        return list(line.beams[field.name])
    return scaled_beam(field.beam, float(cfg.project['beam_frequency']), line.rest_frequency)


def common_beam(cfg: Config, line: Line) -> List[str]:
    """Common restoring beam for a line's mosaic, scaled from the project value unless overridden."""
    if line.common_beam:
        return list(line.common_beam)
    return scaled_beam(cfg.project['common_beam'], float(cfg.project['beam_frequency']), line.rest_frequency)


def batch_overrides(line: Line, field: Field, batch: Batch, section: str) -> dict:
    """Per-batch overrides of one section ('tclean' or 'stage1') for a line, field and batch."""
    merged = {}
    for rule in line.overrides:
        if rule.get('field') == field.name and batch.first in rule.get('first_channels', []):
            merged.update(rule.get(section, {}))
    return merged


def split_ms(cfg: Config, line: Line, eb: str) -> str:
    return cfg.work('split', line.name, f'{eb}_{line.name}.ms')


def input_ms(cfg: Config, eb: str) -> str:
    """The calibrated measurement set of one execution block, found from the project pattern."""
    matches = glob.glob(cfg.project['measurement_sets'].format(eb=eb))
    if len(matches) != 1:
        raise FileNotFoundError(f'expected one measurement set for {eb}, found {matches}')
    return matches[0]


def stage1_dir(cfg: Config, line: Line, field: Field, batch: Batch) -> str:
    return cfg.work('stage1', line.name, field.name, batch_label(batch))


def finish_dir(cfg: Config, line: Line, field: Field, batch: Batch) -> str:
    return cfg.work('finish', line.name, field.name, batch_label(batch))


def field_dir(cfg: Config, line: Line, field: Field) -> str:
    """Per-field, per-line products: stage-1 cube, audit, signal mask, final cube, feather."""
    return cfg.work('field', line.name, field.name)


def mosaic_dir(cfg: Config, line: Line) -> str:
    return cfg.work('mosaic', line.name)


def export_prefix(cfg: Config, line: Line, field: Field) -> str:
    """Prefix of the delivered per-field FITS files."""
    return cfg.products('fields', f'{cfg.project["name"]}_{field.name}_{line.name}')


def mosaic_prefix(cfg: Config, line: Line) -> str:
    """Prefix of the delivered mosaic FITS files."""
    return cfg.products('mosaic', f'{cfg.project["name"]}_mosaic_{line.name}')


def qa_prefix(cfg: Config, line: Line, field: Field = None) -> str:
    """Prefix of the QA report of one field, or of the line's mosaic."""
    name = f'{field.name}_{line.name}' if field else f'mosaic_{line.name}'
    return cfg.products('qa', f'{cfg.project["name"]}_{name}_qa')


def tclean_parameters(cfg: Config, line: Line, field: Field, batch: Batch) -> dict:
    """Stage-1 tclean call for one batch (without imagename, niter or restart settings)."""
    start_hz, width_hz = _frequency_grid(line)
    params = dict(cfg.imaging)
    params.update(line.tclean)
    params.update(batch_overrides(line, field, batch, 'tclean'))
    params.update(
        vis=[split_ms(cfg, line, eb) for eb in field.ebs],
        field=cfg.project['source_field'],
        spw='',
        datacolumn=cfg.project['datacolumn'],
        restfreq=f'{line.rest_frequency:.1f}Hz',
        phasecenter=field.phasecentre,
        imsize=_image_size(field, params),
        restoringbeam=restoring_beam(cfg, line, field),
        start=f'{start_hz + batch.first * width_hz:.6f}Hz',
        width=f'{width_hz:.6f}Hz',
        nchan=batch.last - batch.first + 1,
        pblimit=cfg.project['pb_limit'],
        pbmask=cfg.project['pb_clean'],
    )
    return params


def _image_size(field: Field, params: dict) -> list:
    size = field.imsize or params.get('imsize')
    if not size:
        raise ConfigError(f'no image size for field {field.name}: set imaging.imsize or the field\'s imsize')
    return list(size)


def stage1_parameters(cfg: Config, line: Line, field: Field, batch: Batch) -> dict:
    params = dict(cfg.stage1)
    params.update(line.stage1)
    params.update(batch_overrides(line, field, batch, 'stage1'))
    return params


def finish_parameters(cfg: Config, line: Line) -> dict:
    params = dict(cfg.finish)
    params.update(line.finish)
    return params


def channel_frequencies(line: Line):
    """Centre frequency (Hz) of every channel of a line's cube."""
    start_hz, width_hz = _frequency_grid(line)
    return [start_hz + c * width_hz for c in range(line.nchan)]


def _frequency_grid(line: Line):
    """The line's channel grid in Hz; start and width must be frequencies."""
    start, start_unit = _split_quantity(line.start)
    width, width_unit = _split_quantity(line.width)
    units = {'Hz': 1.0, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}
    if start_unit not in units or width_unit not in units:
        raise ValueError(f'line {line.name}: start and width must be frequencies, got {line.start}, {line.width}')
    return start * units[start_unit], width * units[width_unit]


def _split_quantity(text: str):
    """'6.25arcsec' -> (6.25, 'arcsec')."""
    text = str(text).strip()
    end = len(text)
    while end > 0 and (text[end - 1].isalpha() or text[end - 1] == '/'):
        end -= 1
    return float(text[:end]), text[end:]


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
