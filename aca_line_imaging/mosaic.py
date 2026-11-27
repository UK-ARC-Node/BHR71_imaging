"""Noise-weighted linear mosaic of the per-field cubes of one line.

Every field's common-beam cube and primary beam are regridded onto one mosaic grid and combined by
linear_mosaic.combine.  Written per line: the mosaic, the expected noise, the summed weight and the
number of contributing fields.
"""
import json
import os
import shutil

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from casatasks import exportfits, imregrid
from casatools import image as image_tool, quanta

from . import images
from .linear_mosaic import combine
from .assemble import feather_prefix, final_prefix
from .planning import ensure_dir, export_prefix, mosaic_dir, mosaic_prefix



def run(cfg, line) -> str:
    """Mosaic one line (7m, and 7m+TP where feathered); skipped once the 7m mosaic exists."""
    outdir = ensure_dir(mosaic_dir(cfg, line))
    product = mosaic_prefix(cfg, line)
    if os.path.exists(product + '_7m.pbcor.fits'):
        return 'skipped'
    ensure_dir(os.path.dirname(product))
    os.chdir(outdir)
    fields = cfg.line_fields(line)
    for field in fields:
        if not os.path.exists(export_prefix(cfg, line, field) + '_noise.json'):
            raise RuntimeError(f'field {field.name} of {line.name} is not assembled')
    template = os.path.join(outdir, 'template.im')
    make_template(f'{final_prefix(cfg, line, fields[0])}.7m.common', template,
                  cfg.project['mosaic']['centre'], cfg.project['mosaic']['size'])
    exportfits(imagename=template, fitsimage=template + '.fits', dropdeg=True, dropstokes=True, overwrite=True)
    header = fits.getheader(template + '.fits')
    beam = images.beam(f'{final_prefix(cfg, line, fields[0])}.7m.common')
    header.update(BMAJ=beam['major'] / 3600.0, BMIN=beam['minor'] / 3600.0, BPA=beam['pa'], BUNIT='Jy/beam')

    tags = ['7m'] + (['7mTP'] if os.path.isdir(f'{feather_prefix(cfg, line, fields[0])}.feather') else [])
    for tag in tags:
        cubes, pbs, sigmas = [], [], []
        for field in fields:
            source = f'{final_prefix(cfg, line, field)}.{tag}.common'
            cubes.append(_regrid(source, template, f'{line.name}_{field.name}_{tag}.rg'))
            pb = _regrid(final_prefix(cfg, line, field) + '.pb', template, f'{line.name}_{field.name}_pb.rg')
            pbs.append(pb[:, :, pb.shape[2] // 2])
            with open(export_prefix(cfg, line, field) + '_noise.json') as handle:
                sigmas.append(json.load(handle)['sigma_jybeam'])
        mosaic, noise, weight, nfields = combine(cubes, pbs, sigmas, cfg.project['mosaic_pb_min'])
        _write_fits(f'{product}_{tag}.pbcor.fits', mosaic, header)
        for kind, data in (('noise', noise), ('weight', weight), ('nfields', nfields.astype('int16'))):
            _write_fits(f'{product}_{tag}.{kind}.fits', data, _map_header(header, kind))
        print(f'  {tag}: {len(fields)} fields, noise {np.nanmin(noise):.4f}-{np.nanmax(noise):.4f} Jy/beam', flush=True)
    return 'done'


def make_template(source: str, output: str, centre: str, size):
    """An empty image with the source's cell and spectral axis, recentred and resized to the mosaic."""
    ia = image_tool()
    qa = quanta()
    ia.open(source)
    cs = ia.coordsys()
    shape = list(ia.shape())
    ia.close()
    ra, dec = centre.split()[-2:]       # e.g. 'ICRS 12h01m35.26s -65d08m56.6s', frame as in the field images
    direction = cs.findcoordinate('direction')['world']
    reference = cs.referencevalue(format='q')
    reference['quantity'][f'*{direction[0] + 1}'] = qa.quantity(ra)
    reference['quantity'][f'*{direction[1] + 1}'] = qa.quantity(dec)
    cs.setreferencevalue(value=reference)
    pixel = cs.referencepixel()['numeric']
    for axis, n in zip(direction, size):
        pixel[axis] = n // 2
        shape[axis] = n
    cs.setreferencepixel(value=pixel)
    if os.path.isdir(output):
        shutil.rmtree(output)
    ia.newimagefromshape(outfile=output, shape=shape, csys=cs.torecord())
    ia.close()
    cs.done()



def _regrid(source: str, template: str, output: str):
    imregrid(imagename=source, template=template, output=output, axes=[0, 1], overwrite=True)
    return images.read(output, masked=True)[0]


def _write_fits(path: str, data, header):
    """Write an (x, y[, channel]) array in FITS axis order."""
    fits.PrimaryHDU(np.asarray(data).T, header).writeto(path, overwrite=True)


MAP_LABELS = {
    'noise': ('Jy/beam', 'Expected noise per channel of the .pbcor mosaic: 1/sqrt(weight).'),
    'weight': ('beam2/Jy2', 'Sum over fields of pb^2/sigma^2 (sigma = field noise, Jy/beam).'),
    'nfields': ('', 'Number of fields contributing at each position.'),
}


def _map_header(header, kind: str):
    """A 2-D header for one of the mosaic's companion maps, with its unit and meaning."""
    plane = WCS(header).celestial.to_header()
    unit, description = MAP_LABELS[kind]
    plane['BUNIT'] = unit
    plane['BTYPE'] = kind
    plane['COMMENT'] = description
    return plane
