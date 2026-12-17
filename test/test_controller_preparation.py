"""Prepare expensive controllers before the executor; switch ready instances only."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simlab.robot import Robot, ControllerSpec, ControlMode
from simlab.reference_runtime import ExecutionClock


def test_expensive_preparation_is_not_repeated_during_active_switch(monkeypatch):
    elapsed = [0.]
    created = []

    class Controller:
        registry_name = 'PID'

        def __init__(self, *args):
            elapsed[0] += 2.  # Compilation exceeds the unchanged freshness limit.
            created.append(self)
            self.reset_controller_state = Mock()

        def vehicle_controller(self, *args):
            pass

        def arm_controller(self, *args):
            pass

    class Combined(Controller):
        registry_name = 'OursQPOASES'

    monkeypatch.setattr('simlab.robot.DEFAULT_CONTROLLER_CLASSES', [Controller, Combined])
    monkeypatch.setattr('simlab.robot.time.perf_counter', lambda: elapsed[0])
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.n_joint, robot.prefix = 4, 'robot_1_'
    controllers = robot.prepare_controllers()
    assert len(created) == 2 and elapsed[0] == 4.
    robot._controllers = {c.registry_name: ControllerSpec(c.registry_name,
        c.vehicle_controller, c.arm_controller) for c in controllers}
    robot.controller_name = 'PID'
    robot.vehicle_controller_fn = controllers[0].vehicle_controller
    robot.arm_controller_fn = controllers[0].arm_controller
    robot.control_mode = ControlMode.PLANNER
    robot.reset_vehicle_command_yaw_memory = Mock()
    robot._record_controller_context = Mock()
    robot.set_control_mode = Mock()
    robot.stop_execution = Mock()
    robot.execution_clock = ExecutionClock(monotonic_now=lambda: elapsed[0])
    robot._control_tick = elapsed[0]
    tick = Mock()
    monkeypatch.setattr(Robot, '_control_loop_impl', tick)
    plan, reference = object(), object()
    robot.planner, robot.pose_command = plan, reference
    for name in ('OursQPOASES', 'PID', 'OursQPOASES'):
        elapsed[0] += 1./150.
        assert robot.set_controller(name)
        robot.control_loop_callback()
        assert robot.controller_instance(name) is robot.active_controller_instance()
    assert len(created) == 2
    assert tick.call_count == 3
    robot.stop_execution.assert_not_called()
    assert robot.planner is plan and robot.pose_command is reference
    messages = [call.args[0] for call in robot.node.get_logger().info.call_args_list]
    assert any('PID -> OursQPOASES' in message for message in messages)
    assert any('previous=PID; activation=' in message for message in messages)


@pytest.mark.parametrize('required', [False, True])
def test_preparation_failure_is_reported_before_selection(monkeypatch, required):
    name = 'PID' if required else 'Broken'
    constructor = Mock(registry_name=name, side_effect=RuntimeError('invalid model'))
    monkeypatch.setattr('simlab.robot.DEFAULT_CONTROLLER_CLASSES', [constructor])
    robot = SimpleNamespace(node=Mock(), n_joint=4, prefix='robot_1_')
    if required:
        with pytest.raises(RuntimeError, match='invalid model'):
            Robot.prepare_controllers(robot)
    else:
        assert Robot.prepare_controllers(robot) == []
        robot.node.get_logger().error.assert_called_once_with('Controller Broken unavailable: invalid model')
