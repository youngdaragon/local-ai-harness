"""Repository paths shared by the CLI and its workers."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def module_command(module, *args):
    # Load our package even when the child runs in an isolated working directory.
    return [
        sys.executable, "-P", "-B", "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)",
        str(ROOT), module, *args,
    ]
