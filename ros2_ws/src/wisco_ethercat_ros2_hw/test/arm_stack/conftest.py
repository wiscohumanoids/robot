"""Puts the package root on sys.path so the tests import arm_stack from the source tree."""
import os
import sys
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# The Isaac Lab PACE backend is disabled (arm_stack/pace/backend.py), so its test module skips itself at import;
# never import it during collection.
collect_ignore = ['test_isaac_backend.py']


@pytest.hookimpl(hookwrapper=True)
def pytest_pycollect_makemodule(module_path, parent):
    """Keep a module-level skip to its own module.

    In the ROS container, launch_testing's pytest plugin imports every test module from this hook to look for
    launch tests and catches only Exception, so a module-level skip (pytest's Skipped is a BaseException) escapes
    it and skips the whole directory: test_arm_stack then runs 0 tests and ctest fails it. Collect such a module
    the normal way instead, where its skip covers only itself.
    """
    outcome = yield
    excinfo = outcome.excinfo
    if excinfo is not None and isinstance(excinfo[1], pytest.skip.Exception):
        warnings.warn('%s skips itself at import (%s); collected on its own so the directory still runs'
                      % (module_path.name, excinfo[1]), pytest.PytestCollectionWarning, stacklevel=1)
        outcome.force_result(pytest.Module.from_parent(parent, path=module_path))
