"""Entry point for `python -m aca_line_imaging` and for `casa -c aca_line_imaging/__main__.py ...`."""
import os
import sys

if __package__ in (None, ''):
    # Started as a plain script (for example by `casa -c`): make the package importable.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aca_line_imaging.cli import main  # noqa: E402


def _arguments():
    """Arguments after this script's path, however the interpreter was launched."""
    for index, argument in enumerate(sys.argv):
        if os.path.basename(argument) == '__main__.py':
            return sys.argv[index + 1:]
    return sys.argv[1:]


if __name__ == '__main__':
    sys.exit(main(_arguments()))
