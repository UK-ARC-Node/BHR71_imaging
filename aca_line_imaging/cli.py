"""Command-line interface: one sub-command per step, each a list of idempotent jobs.

    plan      show every job and whether it is done
    split     split each line out of each measurement set
    clean     stage 1: robust clean of each channel batch
    prepare   per field and line: join the batches, audit them, build the signal mask
    finish    stage 2: finishing pass on the batches that need it
    assemble  per field and line: accepted batches -> cube -> feather -> FITS
    mosaic    per line: noise-weighted mosaic of the fields
    qa        per field: audit and figure; per line: mosaic figure

Every step takes the same execution options (--workers, --casa, --mpi, --list) and can be
restricted with --line, --field or --job.  Steps that need CASA import it only when a job runs.
"""
import argparse
import json
import os
import sys
from typing import List

from . import config as config_module
from .acceptance import finish_action
from .planning import (batch_label, channel_batches, emission_first, export_prefix, field_dir, finish_dir,
                       mosaic_dir, mosaic_prefix, qa_prefix, split_ms, stage1_dir)
from .runner import Job, command, execute

STEPS = ('split', 'clean', 'prepare', 'finish', 'assemble', 'mosaic', 'qa')


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(prog='aca_line_imaging', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='step', required=True)
    for step in ('plan',) + STEPS:
        sub = subparsers.add_parser(step)
        sub.add_argument('--config', required=True, help='project configuration file (YAML or JSON)')
        sub.add_argument('--line', action='append', help='restrict to this line (repeatable)')
        sub.add_argument('--field', action='append', help='restrict to this field (repeatable)')
        sub.add_argument('--job', help='run exactly this job id')
        sub.add_argument('--workers', type=int, default=1, help='local worker processes (default 1, in-process)')
        sub.add_argument('--casa', help='monolithic CASA executable to run each job under (default: this Python)')
        sub.add_argument('--mpi', type=int, default=0, help='run each job under mpicasa with this many ranks')
        sub.add_argument('--list', action='store_true', help='print the command for each pending job and exit')
        sub.add_argument('--parallel', action='store_true', help=argparse.SUPPRESS)   # set by --mpi launches
    args = parser.parse_args(argv)
    cfg = config_module.load(args.config)
    config_path = os.path.abspath(args.config)

    if args.step == 'plan':
        for step in STEPS:
            for job in _jobs(cfg, step, args):
                print(f'{"done   " if job.done else "pending"}  {step:8s} {job.id}')
        return 0
    jobs = _jobs(cfg, args.step, args)
    if args.job:
        jobs = [job for job in jobs if job.id == args.job]
        if not jobs:
            parser.error(f'no {args.step} job {args.job!r}')
    if args.list:
        for job in jobs:
            if not job.done:
                print(' '.join(command(job, config_path, args.casa, args.mpi)))
        return 0
    execute(jobs, config_path, args.workers, args.casa, args.mpi)
    return 0


def _jobs(cfg, step: str, args) -> List[Job]:
    """Build the job list of one step, honouring --line and --field."""
    lines = [cfg.lines[n] for n in (args.line or cfg.lines)]
    parallel = bool(args.parallel)
    jobs = []
    for line in lines:
        fields = [f for f in cfg.line_fields(line) if not args.field or f.name in args.field]
        batches = emission_first(channel_batches(line.nchan, cfg.project['batch_channels']), line.nchan / 2.0)
        if step == 'split':
            for eb in sorted({eb for f in fields for eb in f.ebs}):
                ms = split_ms(cfg, line, eb)
                jobs.append(Job(step, f'{line.name}:{eb}', os.path.isdir(ms), _lazy('split', cfg, line, eb),
                                os.path.dirname(ms)))
        elif step == 'clean':
            for field in fields:
                for batch in batches:
                    workdir = stage1_dir(cfg, line, field, batch)
                    jobs.append(Job(step, f'{line.name}:{field.name}:{batch_label(batch)}', _marked(workdir, 'DONE'),
                                    _lazy('stage1', cfg, line, field, batch, parallel), workdir))
        elif step == 'prepare':
            for field in fields:
                workdir = field_dir(cfg, line, field)
                jobs.append(Job(step, f'{line.name}:{field.name}', os.path.exists(os.path.join(workdir, 'signal_mask.npz')),
                                _lazy('prepare', cfg, line, field), workdir))
        elif step == 'finish':
            for field in fields:
                for batch in batches:
                    if _needs_finishing(cfg, line, field, batch):
                        workdir = finish_dir(cfg, line, field, batch)
                        done = _marked(workdir, 'DONE') or _marked(workdir, 'REVIEW')
                        jobs.append(Job(step, f'{line.name}:{field.name}:{batch_label(batch)}', done,
                                        _lazy('finish', cfg, line, field, batch, parallel), workdir))
        elif step == 'assemble':
            for field in fields:
                done = os.path.exists(export_prefix(cfg, line, field) + '_noise.json')
                jobs.append(Job(step, f'{line.name}:{field.name}', done, _lazy('assemble', cfg, line, field),
                                field_dir(cfg, line, field)))
        elif step == 'mosaic':
            done = os.path.exists(mosaic_prefix(cfg, line) + '_7m.pbcor.fits')
            jobs.append(Job(step, line.name, done, _lazy('mosaic', cfg, line), mosaic_dir(cfg, line)))
        elif step == 'qa':
            for field in fields:
                done = os.path.exists(qa_prefix(cfg, line, field) + '.json')
                jobs.append(Job(step, f'{line.name}:{field.name}', done, _lazy('qa.field_report', cfg, line, field),
                                field_dir(cfg, line, field)))
            v0, v1 = cfg.project['mosaic'].get('moment_velocity', [-10.0, 10.0])
            jobs.append(Job(step, line.name, os.path.exists(qa_prefix(cfg, line) + '.png'),
                            _lazy('qa.mosaic_report', cfg, line, v0, v1), mosaic_dir(cfg, line)))
    return jobs


def _needs_finishing(cfg, line, field, batch) -> bool:
    """A batch needs the finishing pass unless its stage-1 audit says every plane is blank or converged."""
    audit_file = os.path.join(field_dir(cfg, line, field), 'audit_stage1.json')
    if not os.path.exists(audit_file):
        return False
    with open(audit_file) as handle:
        planes = json.load(handle)['planes']
    statuses = [p['status'] for p in planes[batch.first:batch.last + 1]]
    return finish_action(statuses) == 'finish'


def _marked(workdir: str, marker: str) -> bool:
    return os.path.exists(os.path.join(workdir, marker))


def _lazy(target: str, *args):
    """A callable that imports the (CASA-dependent) step module only when the job actually runs."""
    module_name, _, function_name = target.partition('.')

    def run():
        import importlib
        module = importlib.import_module(f'.{module_name}', __package__)
        return getattr(module, function_name or 'run')(*args)

    return run


if __name__ == '__main__':
    sys.exit(main())
