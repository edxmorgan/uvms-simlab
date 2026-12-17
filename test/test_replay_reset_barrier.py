"""A simulated replay's recording admission must not advance its starting state."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from ros2_control_blue_reach_5.srv import ResetSimUvms
from simlab.robot import Robot,ControlMode


def robot(simulated=('vehicle','manipulator'),prefix='robot_1_'):
    gate=SimpleNamespace(stop=Mock(),paused_components=set(),release=Mock())
    return SimpleNamespace(prefix=prefix,simulated_components=simulated,execution_gate=gate,
        control_mode=ControlMode.REPLAY,sim_reset_hold=False,_reset_local_command_state=Mock(),
        node=Mock(),release_simulation=Mock())


def test_auto_start_profiles_still_pause_and_hold_during_recording_admission():
    r=robot();request=ResetSimUvms.Request(reset_vehicle=True,reset_manipulator=True,
        hold_commands=False,pause_dynamics=False,use_vehicle_state=True)
    request.vehicle_pose=[1.,2.,3.,0.,0.,.3]
    assert Robot.prepare_replay_reset_request(r,request)
    assert request.pause_dynamics and request.hold_commands
    assert list(request.vehicle_pose)==[1.,2.,3.,0.,0.,.3]


@pytest.mark.parametrize('simulated,prefix',[((),'robot_1_'),(('manipulator',),'robot_1_'),
                                            (('vehicle','manipulator'),'real_robot_1_')])
def test_hardware_and_mixed_reset_requests_retain_their_semantics(simulated,prefix):
    r=robot(simulated,prefix);request=ResetSimUvms.Request(reset_vehicle=True,reset_manipulator=True)
    assert not Robot.prepare_replay_reset_request(r,request)
    assert not request.pause_dynamics and not request.hold_commands


def test_reset_feedback_arms_gate_but_does_not_release_physics():
    r=robot();request=ResetSimUvms.Request(reset_vehicle=True,reset_manipulator=True)
    Robot.prepare_replay_reset_request(r,request)
    callbacks={};r._call_reset_state_service=lambda **kw:callbacks.update(kw)
    ready=Mock();failed=Mock()
    Robot.reset_simulation_with_state(r,request,ready,failed)
    assert r.sim_reset_hold
    r.execution_gate.stop.assert_not_called();ready.assert_not_called()
    callbacks['on_success']()  # Service acknowledgement still requires fresh feedback.
    ready.assert_not_called()
    r._state_feedback_pending['success']()  # Same completion invoked by the feedback barrier.
    ready.assert_called_once();failed.assert_not_called()
    assert not r.sim_reset_hold
    assert r.execution_gate.paused_components=={'vehicle','manipulator'}
    r.execution_gate.stop.assert_called_once();r.release_simulation.assert_not_called()
