"""The arm as wisco_ethercat_ros2_hw describes it: joint config, URDF, Pinocchio model.

arm_stack is imported from wherever it lives (installed share/ or the source
tree), the same way `scripts/arm` finds it. Nothing here is copied from it.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np


def _add_arm_stack_path():
    try:
        import arm_stack  # noqa: F401
        return
    except ImportError:
        pass
    candidates = []
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(get_package_share_directory('wisco_ethercat_ros2_hw'))
    except Exception:  # noqa: BLE001 (not sourced / not installed)
        pass
    here = os.path.dirname(os.path.realpath(__file__))
    candidates.append(os.path.join(here, '..', '..', 'wisco_ethercat_ros2_hw'))   # source tree
    for c in candidates:
        if os.path.isdir(os.path.join(c, 'arm_stack')):
            sys.path.insert(0, os.path.abspath(c))
            return
    raise ImportError('arm_stack not found: source the workspace (install/setup.bash) '
                      'or keep wisco_mujoco next to wisco_ethercat_ros2_hw')


_add_arm_stack_path()

from arm_stack.config import CalibrationStore, load_arm  # noqa: E402
from arm_stack.model.robot import ArmModel  # noqa: E402


@dataclass
class Arm:
    config: object            # arm_stack.config.ArmConfig
    model: object             # arm_stack.model.robot.ArmModel (IK runs on this)
    calibration: Optional[str]

    @property
    def names(self):
        return self.config.names

    @property
    def urdf(self) -> str:
        return self.config.urdf

    @property
    def home(self) -> np.ndarray:
        h = self.config.home
        return np.zeros(self.config.n) if h is None else h


def load(arm: str = 'arm01', calibrated: bool = True, calib_root: Optional[str] = None) -> Arm:
    """calibrated: build the IK model from the latest calibration (kinematic fit,
    soft limits) when one exists, as `arm` does; otherwise the nominal URDF."""
    config = load_arm(arm)
    if calibrated:
        store = CalibrationStore(config, calib_root)
        path = store.latest_path()
        if path:
            cal = store.latest()
            if cal.get('coordinate_frame', 'urdf') == 'urdf':
                from arm_stack.cli import build_model
                return Arm(config, build_model(config, cal), path)
    return Arm(config, ArmModel(config.urdf, config.names, home=config.home), None)
