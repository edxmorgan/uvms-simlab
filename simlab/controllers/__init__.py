from simlab.controllers.base import ControllerTemplate
from simlab.controllers.cmd_replay import CmdReplayController
from simlab.controllers.invDyn import LowLevelInvDynController
from simlab.controllers.pid import LowLevelPidController
from simlab.controllers.sliding_mode import SlidingModeController

from simlab.controllers.oges_common import NAMOR_IMPORT_ERROR

DEFAULT_CONTROLLER_CLASSES = [
    LowLevelPidController,
    LowLevelInvDynController,
    SlidingModeController,
    CmdReplayController,
]

if NAMOR_IMPORT_ERROR is None:
    from simlab.controllers.oges_combined import (
        OgesCombinedController, OgesCombinedMeanController,
        OgesCombinedIpoptController, OgesCombinedMeanIpoptController,
        OgesCombinedAwareController, OgesCombinedAwareIpoptController)
    DEFAULT_CONTROLLER_CLASSES.extend([OgesCombinedController, OgesCombinedMeanController])
    DEFAULT_CONTROLLER_CLASSES.extend([OgesCombinedIpoptController, OgesCombinedMeanIpoptController])
    DEFAULT_CONTROLLER_CLASSES.extend([OgesCombinedAwareController, OgesCombinedAwareIpoptController])
__all__ = [
    "CmdReplayController",
    "ControllerTemplate",
    "DEFAULT_CONTROLLER_CLASSES",
    "LowLevelInvDynController",
    "LowLevelPidController",
    "SlidingModeController",
]

if NAMOR_IMPORT_ERROR is None:
    __all__.extend(["OgesCombinedController", "OgesCombinedMeanController"])
    __all__.extend(["OgesCombinedIpoptController", "OgesCombinedMeanIpoptController"])
    __all__.extend(["OgesCombinedAwareController", "OgesCombinedAwareIpoptController"])
