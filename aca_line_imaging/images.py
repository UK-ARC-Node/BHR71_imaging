"""Small helpers around CASA images.  Cubes are handled as (x, y, channel) arrays."""
import os
import shutil

import numpy as np
from casatools import image as image_tool

ARCSEC_PER_RADIAN = 206264.806


def read(path: str, masked: bool = False):
    """Pixel data of an image as a 3-d (x, y, channel) array, plus its full CASA shape.

    With `masked`, pixels the image's own pixel mask marks as invalid are returned as NaN.
    """
    ia = image_tool()
    ia.open(path)
    data = ia.getchunk(dropdeg=True)
    if masked:
        data = np.where(ia.getchunk(dropdeg=True, getmask=True), data, np.nan)
    shape = ia.shape()
    ia.close()
    if data.ndim == 2:
        data = data[:, :, None]
    return data, shape


def write(path: str, data, shape):
    """Overwrite the pixel data of an existing image."""
    ia = image_tool()
    ia.open(path)
    ia.putchunk(np.asarray(data).reshape(shape).astype('float32'))
    ia.close()


def new_like(template: str, path: str, data=None):
    """Copy an image (coordinates, beam) and optionally replace its pixel data."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    shutil.copytree(template, path)
    if data is not None:
        ia = image_tool()
        ia.open(path)
        shape = ia.shape()
        ia.close()
        write(path, data, shape)


def channel_frequencies(path: str):
    """Centre frequency (Hz) of every channel."""
    ia = image_tool()
    ia.open(path)
    cs = ia.coordsys()
    shape = ia.shape()
    ia.close()
    axis = cs.findaxisbyname('Frequency')
    pixel = [0.0] * len(shape)
    freqs = []
    for k in range(shape[axis]):
        pixel[axis] = k
        freqs.append(cs.toworld(pixel)['numeric'][axis])
    cs.done()
    return np.array(freqs)


def pixel_arcsec(path: str) -> float:
    ia = image_tool()
    ia.open(path)
    cs = ia.coordsys()
    ia.close()
    increment = abs(cs.increment(type='direction')['numeric'][0]) * ARCSEC_PER_RADIAN
    cs.done()
    return increment


def beam(path: str) -> dict:
    """Restoring beam as {'major', 'minor', 'pa'} in arcsec and degrees (first beam if per-channel)."""
    ia = image_tool()
    ia.open(path)
    record = ia.restoringbeam()
    ia.close()
    if 'major' not in record:
        record = record['beams']['*0']['*0']
    return {'major': _arcsec(record['major']), 'minor': _arcsec(record['minor']),
            'pa': record['positionangle']['value']}


def set_beam(path: str, major_arcsec: float, minor_arcsec: float, pa_deg: float, unit: str = 'Jy/beam'):
    ia = image_tool()
    ia.open(path)
    ia.setbrightnessunit(unit)
    ia.setrestoringbeam(major=f'{major_arcsec}arcsec', minor=f'{minor_arcsec}arcsec', pa=f'{pa_deg}deg')
    ia.close()


def beam_fwhm_pixels(path: str) -> float:
    """Geometric-mean beam FWHM in pixels."""
    b = beam(path)
    return np.sqrt(b['major'] * b['minor']) / pixel_arcsec(path)


def beam_area_pixels(path: str) -> float:
    b = beam(path)
    return np.pi * b['major'] * b['minor'] / (4.0 * np.log(2.0)) / pixel_arcsec(path) ** 2


def concatenate(inputs, output: str):
    """Join cubes along the spectral axis, in the order given."""
    if os.path.isdir(output):
        shutil.rmtree(output)
    if len(inputs) == 1:
        shutil.copytree(inputs[0], output)
        return
    ia = image_tool()
    ia.imageconcat(outfile=output, infiles=list(inputs), relax=True, reorder=False, overwrite=True).done()


def robust_sigma(values) -> float:
    """1.4826 times the median absolute deviation, ignoring NaN."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float('nan')
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def remove(*paths):
    for path in paths:
        if os.path.isdir(path):
            shutil.rmtree(path)


def _arcsec(quantity: dict) -> float:
    unit = quantity['unit']
    factor = {'arcsec': 1.0, 'arcmin': 60.0, 'deg': 3600.0, 'rad': ARCSEC_PER_RADIAN}[unit]
    return quantity['value'] * factor
