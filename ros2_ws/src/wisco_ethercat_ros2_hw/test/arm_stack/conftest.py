"""Puts the package root on sys.path so the tests import arm_stack from the source tree."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# The Isaac Lab PACE backend is disabled (arm_stack/pace/backend.py), so its test module skips itself at import.
# Never import it during collection: in the ROS container, launch_testing's pytest plugin imports every module to
# look for launch tests, and the module-level skip escapes that hook and skips the whole directory (0 tests ran).
collect_ignore = ['test_isaac_backend.py']
