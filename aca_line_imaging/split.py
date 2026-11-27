"""Split one line's spectral window out of one calibrated measurement set."""
import os

from casatasks import split as casa_split

from .planning import ensure_dir, input_ms, split_ms


def run(cfg, line, eb: str) -> str:
    """Write the single-spw measurement set the imaging reads; skipped when it already exists."""
    output = split_ms(cfg, line, eb)
    if os.path.isdir(output):
        return 'skipped'
    ensure_dir(os.path.dirname(output))
    casa_split(vis=input_ms(cfg, eb), outputvis=output + '.partial', field=cfg.project['source_field'],
               spw=str(line.spw), datacolumn=cfg.project['datacolumn'], keepflags=True)
    os.rename(output + '.partial', output)
    return 'done'
