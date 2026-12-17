"""Calibration PID must not depend on the dynamics being identified."""
from pathlib import Path
from unittest.mock import Mock
import casadi as ca
import numpy as np
from simlab.controllers.pid import LowLevelPidController
from simlab.controller_profiles import select_controller_defaults


def controller():
    c=LowLevelPidController.__new__(LowLevelPidController)
    c.node=Mock();c.arm_dof=4
    arm,vehicle=select_controller_defaults('robot_1_')
    root=Path(__file__).parents[1]/'resource/model_functions'
    c.uv_pid_controller=ca.Function.load(str(root/'vehicle/uv_reg_pid_controller.casadi'))
    c.arm_pid_controller=ca.Function.load(str(root/'arm/arm_pid.casadi'))
    c.vehicle_model_params=np.asarray(vehicle.model_params,dtype=float).copy()
    c.arm_model_params=np.asarray(arm.sim_p,dtype=float).copy()
    c.kp=np.ones(6);c.ki=np.ones(6)*.1;c.kd=np.ones(6)
    c.vehicle_i_limit=np.ones(6)*100
    c.uv_u_min=np.full(6,-100.);c.uv_u_max=np.full(6,100.)
    c.arm_kp=np.ones(5)*2;c.arm_ki=np.ones(5)*.1;c.arm_kd=np.ones(5)
    c.arm_u_min=np.full(5,-100.);c.arm_u_max=np.full(5,100.)
    c.calibration_feedback_only=True
    c.reset_controller_state()
    return c


def test_feedback_only_vehicle_is_invariant_to_every_dynamics_parameter():
    c=controller();x=np.array([0.,0.,2.,.1,-.1,.2]+[.01]*6)
    target=x[:6]+.02;v=np.zeros(6)
    first=c.vehicle_controller(x,target,v,v,.01)
    c.reset_controller_state();c.vehicle_model_params*=1.7
    second=c.vehicle_controller(x,target,v,v,.01)
    np.testing.assert_array_equal(first,second)
    c.calibration_feedback_only=False;c.reset_controller_state()
    with_model=c.vehicle_controller(x,target,v,v,.01)
    assert np.linalg.norm(with_model-first)>1.


def test_feedback_only_arm_is_invariant_to_every_dynamics_parameter():
    c=controller();q=np.array([3.1,1.86,2.1,2.1,.007]);v=np.ones(5)*.001
    first=c.arm_controller(q,v,q+.01,v,v,.01)
    c.reset_controller_state();c.arm_model_params*=1.7
    second=c.arm_controller(q,v,q+.01,v,v,.01)
    np.testing.assert_array_equal(first,second)
    c.calibration_feedback_only=False;c.reset_controller_state()
    with_model=c.arm_controller(q,v,q+.01,v,v,.01)
    assert np.linalg.norm(with_model-first)>.01
