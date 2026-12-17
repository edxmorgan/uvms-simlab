"""Exercise the exported controller, including saturation and reversal."""
from pathlib import Path
import casadi as ca
import numpy as np
from simlab.controllers.pid import LowLevelPidController
from simlab.controller_profiles import select_controller_defaults


def controller():
    pid = object.__new__(LowLevelPidController)
    pid.arm_dof = 4
    p, _ = select_controller_defaults('robot_real_')
    root = Path(__file__).resolve().parents[1]/'resource/model_functions/arm/arm_pid.casadi'
    pid.arm_pid_controller = ca.Function.load(str(root))
    pid.arm_model_params = p.sim_p
    pid.arm_kp = np.array([4., 4., 2., 2., 1000.])
    pid.arm_ki = np.array([1., 1., .5, .25, 0.])
    pid.arm_kd = np.zeros(5)
    pid.arm_u_min = np.array(list(p.u_min)+list(p.grasper_u_min))
    pid.arm_u_max = np.array(list(p.u_max)+list(p.grasper_u_max))
    pid.arm_pid_i_buffer = np.zeros(5)
    return pid


def test_saturated_arm_reverses_without_integral_windup():
    pid = controller()
    q = np.array([2.834, .629, .416, .211, .0004])
    offset = np.array([2., 2., 2., 2., 0.])
    for _ in range(2000):
        u = pid.arm_controller(q, np.zeros(5), q+offset, np.zeros(5), np.zeros(5), .005)
    np.testing.assert_allclose(pid.arm_pid_i_buffer, 0.)
    assert np.all(u[:4] == pid.arm_u_max[:4])
    u = pid.arm_controller(q, np.zeros(5), q-offset, np.zeros(5), np.zeros(5), .005)
    assert np.all(u[:4] == pid.arm_u_min[:4])
