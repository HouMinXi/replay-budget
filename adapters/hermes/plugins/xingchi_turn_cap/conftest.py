"""Make sibling test fixtures importable regardless of the caller's PYTHONPATH.

The update harness runs pytest in a sanitised environment, so imports such as
`import yaml_fixture` fail unless this directory is on sys.path. pytest loads
this file before collecting the tests.
"""
import pathlib
import sys

_DIR = str(pathlib.Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
