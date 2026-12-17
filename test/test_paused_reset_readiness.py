"""A seeded, paused simulator need not fabricate an EKF posterior to release.

Native reset keeps estimator_valid=0 until the first completed write/read. The
release barrier must permit that write, then await both estimator-step epochs
before the command gate opens.
"""
import time
from types import SimpleNamespace
from unittest.mock import Mock
from control_msgs.msg import DynamicJointState, InterfaceValue
from simlab.execution_gate import ExecutionGate
from simlab.robot import Robot, ControlMode


def state(vehicle_step, arm_step, stamp=2):
    message=DynamicJointState()
    message.header.stamp.sec=stamp
    message.joint_names=['robot_1_IOs','robot_1__arm_IOs']
    message.interface_values=[InterfaceValue(
        interface_names=['sim_generation','estimator_step','estimator_valid'],
        values=[3.,float(step),float(step>0)]) for step in (vehicle_step,arm_step)]
    return message


def test_paused_reset_invalid_posterior_does_not_deadlock_release():
    node=Mock();node.get_clock.return_value.now.return_value.nanoseconds=1_000_000_000
    robot=SimpleNamespace(node=node,prefix='robot_1_',simulated_components=('vehicle','manipulator'),
        floating_base_IOs='robot_1_IOs',arm_IOs='robot_1__arm_IOs',sim_reset_hold=False,
        control_mode=ControlMode.PLANNER,navigation_feedback={},
        _last_state_received=time.monotonic(),_state_feedback_pending=None,
        _state_epochs={'vehicle':(3.,0.),'manipulator':(3.,0.)},
        _simulation_pause_pending=False,_release_transaction=None,
        get_state=lambda:{'status':'active'},update_state=Mock())
    gate=ExecutionGate.__new__(ExecutionGate)
    gate.robot=robot;gate.simulated_components=frozenset(robot.simulated_components)
    gate.startup_paused=True;gate.releasing=False;gate.authorized=False
    gate.active_components=set();gate.controllers_ready=True;gate.checked_at=time.monotonic()
    robot.execution_gate=gate
    robot.release_simulation=lambda **kwargs:Robot.release_simulation(robot,**kwargs)
    robot.release_sim_component_clients={'vehicle':Mock(),'manipulator':Mock()}
    robot._call_uvms_service=lambda **kwargs:kwargs['on_success']()
    assert gate.authorize()
    assert gate.releasing and not gate.allows_output()
    assert robot._state_feedback_pending is not None
    # Fresh wall stamps alone are insufficient; physics and both estimators
    # still report their reset epoch. No false posterior is required or set.
    Robot.listener_callback(robot,state(0,0))
    assert gate.releasing and not gate.allows_output()
    Robot.listener_callback(robot,state(1,0))
    assert gate.releasing and not gate.allows_output()
    Robot.listener_callback(robot,state(1,1))
    assert not gate.releasing and gate.allows_output()
    assert robot._state_feedback_pending is None


def test_physical_reset_clock_releases_vehicle_before_arm():
    node=Mock();node.get_clock.return_value.now.return_value.nanoseconds=1_000_000_000
    robot=SimpleNamespace(node=node,prefix='robot_1_',simulated_components=('vehicle','manipulator'),
        _release_transaction=None,_simulation_pause_pending=False,_state_feedback_pending=None,
        _replay_paused_origin={'origin_s':0.},_state_epochs={'vehicle':(3.,0.),'manipulator':(3.,0.)},
        release_sim_component_clients={'vehicle':Mock(),'manipulator':Mock()},_call_uvms_service=Mock())
    assert Robot.release_simulation(robot)
    first=robot._call_uvms_service.call_args.kwargs
    assert first['service_name'].endswith('release_sim_vehicle')
    first['on_success']()
    second=robot._call_uvms_service.call_args.kwargs
    assert second['service_name'].endswith('release_sim_manipulator')
