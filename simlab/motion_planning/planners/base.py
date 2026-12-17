from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from simlab.motion_planning.result import MotionPlanResult

if TYPE_CHECKING:
    from rclpy.node import Node


class PlannerTemplate(ABC):
    registry_name: str = ""
    visible: bool = True
    supports_whole_body: bool = False

    def __init__(self, node: 'Node'):
        self.node = node

    @abstractmethod
    def plan_vehicle(
        self,
        *,
        start_xyz,
        start_quat_wxyz,
        goal_xyz,
        goal_quat_wxyz,
        time_limit: float,
        robot_collision_radius: float,
        dynamic_obstacle_prediction_speed: float = 0.0,
        termination_requested=None,
    ) -> MotionPlanResult:
        """Return a typed motion-planning result."""


    def plan_whole_body(self, request, *, termination_requested=None) -> MotionPlanResult:
        """Plan from a WholeBodyPlanningRequest; adapters must declare support.

        Successful adapters return a timed whole-body result with a continuous
        evaluator description and validation diagnostics for the captured model,
        limits and scene. The caller owns final admission and execution.
        """
        return MotionPlanResult(
            is_success=False,
            message=f"{self.registry_name or type(self).__name__} does not support whole-body planning")
