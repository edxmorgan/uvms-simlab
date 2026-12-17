import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from simlab.controller_configuration import controller_configuration
from simlab.controllers.pid import LowLevelPidController


class TestPid(LowLevelPidController):
    __test__ = False
    configuration_fields = ('kp', 'ki', 'kd', 'arm_kp', 'arm_ki', 'arm_kd')


def make_robot(prefix='robot_real_'):
    pid = TestPid.__new__(TestPid)
    pid.arm_dof = 4
    for field in ('kp', 'ki', 'kd'):
        setattr(pid, field, np.ones(6))
        setattr(pid, 'arm_'+field, np.ones(5))
    pid.vehicle_pid_i_buffer = np.ones(6)
    pid.arm_pid_i_buffer = np.ones(5)
    robot = SimpleNamespace(prefix=prefix, status='active', sim_reset_hold=False,
        execution_gate=SimpleNamespace(authorized=False, releasing=False),
        controller_instance=lambda name: pid if name == 'PID' else None,
        list_controllers=lambda: ['PID'], _controller_is_replay=lambda c: False, _record_controller_context=Mock())
    return robot, pid


def configure(robot, gains=None, operation='set_gains'):
    return json.loads(controller_configuration(robot, SimpleNamespace(controller_name='PID',
        operation=operation, gains_json=json.dumps(gains), model_profile='unused')))


def test_hardware_accepts_pid_and_resets_only_changed_ki_without_starting_motion():
    robot, pid = make_robot()
    result = configure(robot, {'arm_kp': [2, 3, 4, 5, 6], 'arm_ki': [0]*5})
    assert result['parameters']['arm_kp'] == [2, 3, 4, 5, 6]
    assert result['tuning']['can_apply']
    assert not robot.execution_gate.authorized
    np.testing.assert_array_equal(pid.kp, np.ones(6))
    assert not pid.arm_pid_i_buffer.any()
    assert pid.vehicle_pid_i_buffer.all()
    robot._record_controller_context.assert_called_once()



def test_live_gain_update_changes_next_exported_pid_output():
    from test_arm_pid_windup import controller
    pid = controller()
    pid.configuration_fields = ('arm_kp', 'arm_ki', 'arm_kd')
    pid.tuning_fields = {k:v for k,v in pid.tuning_fields.items() if k.startswith('arm_')}
    pid.arm_ki[:] = 0
    robot, _ = make_robot()
    robot.controller_instance = lambda name: pid if name == 'PID' else None
    robot.execution_gate.authorized = True
    robot.arm_controller_fn = pid.arm_controller
    q = np.array([2.834, .629, .416, .211, .0004])
    target = q.copy(); target[0] += .02
    def output():
        return pid.arm_controller(q, np.zeros(5), target, np.zeros(5), np.zeros(5), .005)
    before = output()
    gains = pid.arm_kp.copy(); gains[0] *= 2
    result = configure(robot, {'arm_kp': gains.tolist()})
    after = output()
    assert result['tuning']['controllers']['arm'] == 'PID'
    assert robot.execution_gate.authorized
    assert after[0] != before[0]
    np.testing.assert_allclose(after[1:], before[1:])
