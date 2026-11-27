"""Thin execution layer: run a list of jobs in this process, in local worker processes, or print the
commands so that another machine or a batch scheduler can run them.

A job is one unit of work (for example one line, field and channel batch).  Every job skips itself
when its work is already done, so a job list can be re-run safely.
"""
import os
import subprocess
import sys
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional

Job = namedtuple('Job', 'step id done run workdir')     # run: a zero-argument callable

MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '__main__.py')


def launcher(casa: Optional[str] = None, mpi: int = 0, logfile: str = 'casa.log') -> List[str]:
    """Command prefix that starts this package: modular Python, monolithic CASA, or mpicasa."""
    if not casa:
        return [sys.executable, MAIN]
    command = [casa, '--nogui', '--nologger', '--logfile', logfile, '-c', MAIN]
    if mpi:
        command = [os.path.join(os.path.dirname(casa), 'mpicasa'), '-n', str(mpi)] + command
    return command


def command(job: Job, config_path: str, casa: Optional[str] = None, mpi: int = 0) -> List[str]:
    """The command line that runs one job on its own."""
    parts = launcher(casa, mpi, os.path.join(job.workdir, 'casa.log'))
    parts += [job.step, '--config', config_path, '--job', job.id]
    if mpi:
        parts.append('--parallel')
    return parts


def execute(jobs: List[Job], config_path: str, workers: int = 1, casa: Optional[str] = None, mpi: int = 0,
            report: Callable[[str], None] = print):
    """Run the pending jobs; in this process when there is one worker and no launcher, else as subprocesses."""
    pending = [job for job in jobs if not job.done]
    if not pending:
        report('nothing to do')
        return
    if workers == 1 and not casa:
        for job in pending:
            report(f'{job.step} {job.id}: {job.run()}')
        return

    def run_one(job: Job) -> str:
        os.makedirs(job.workdir, exist_ok=True)
        with open(os.path.join(job.workdir, f'{job.step}.log'), 'a') as log:
            code = subprocess.call(command(job, config_path, casa, mpi), stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL)
        return f'{job.step} {job.id}: exit {code}'

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(run_one, pending):
            report(line)
