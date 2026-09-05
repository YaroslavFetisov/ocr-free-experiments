"""
The one place the test suite learns where the project root is.

pytest imports this before collecting anything, so every test can say
`from src.X import Y` regardless of the directory it was launched from. It
replaces the per-file bootstrap blocks that each test used to carry, several of
which also added the *parent* of this directory -- which made `experiments.src.*`
resolve as a second, separate copy of every module.

One root, one spelling. See tests/test_import_contract.py for the rule itself.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
