from pathlib import Path
from unittest.mock import Mock
import casadi as ca
import numpy as np
import pytest
from simlab.controllers.pid import LowLevelPidController
from simlab.controllers.invDyn import LowLevelInvDynController
from simlab.controller_profiles import select_controller_defaults


@pytest.fixture(params=['PID', 'InvDyn'])
def vehicle(request):
    _, p = select_controller_defaults('robot_real_')
    cls = LowLevelPidController if request.param == 'PID' else LowLevelInvDynController
    c = cls.__new__(cls);c.node=Mock()
    root=Path(__file__).parents[1]/'resource/model_functions/vehicle'
    c.uv_pid_controller=ca.Function.load(str(root/'uv_reg_pid_controller.casadi'))
    c.tracking_uv_controller=ca.Function.load(str(root/'uv_trackingController.casadi'))
    c.vehicle_model_params=p.model_params;c.v_c=p.v_c
    c.vehicle_pid_i_buffer=np.zeros(6);c.vehicle_i_limit=np.ones(6)*100
    c.uv_u_min=np.asarray(p.u_min);c.uv_u_max=np.asarray(p.u_max)
    c.kp=np.ones(6);c.ki=np.ones(6);c.kd=np.ones(6)
    return c


def test_vehicle_saturation_and_unwinding(vehicle):
    c=vehicle;x=np.zeros(12);target=np.zeros(6);target[0]=100;z=np.zeros(6)
    for _ in range(30):
        u=c.vehicle_controller(x,target,z,z,.01)
        assert u[0]==c.uv_u_max[0]
    np.testing.assert_array_equal(c.vehicle_pid_i_buffer,z)
    c.kp[:]=0;c.vehicle_pid_i_buffer[0]=100;target[0]=-1
    c.vehicle_controller(x,target,z,z,.01)
    assert c.vehicle_pid_i_buffer[0]==pytest.approx(99.99)
    c.ki[:]=0
    c.vehicle_controller(x,target,z,z,.01)
    np.testing.assert_array_equal(c.vehicle_pid_i_buffer,z)



@pytest.fixture(scope='module')
def oges():
    pytest.importorskip('namor')
    from independent_oges import IndependentController
    node = Mock()
    node.get_parameter.return_value.value = ''
    node.get_clock().now().nanoseconds = 0
    return IndependentController(node,4,'robot_real_')


def test_oges_shared_model_and_gripper_caps(oges):
    c=oges;p,v=select_controller_defaults('robot_real_')
    np.testing.assert_allclose(np.asarray(c.alpha_params.step_model_params)[:75],np.asarray(p.sim_p).ravel())
    np.testing.assert_allclose(np.asarray(c.blue.sim_p)[:27],np.asarray(v.model_params).ravel())
    q=np.array([3.1,.7,.4,2.1,.01]);z=np.zeros(5)
    for sign in [-1,1]:
        t=q.copy();t[-1]+=sign*.03
        effort=c.arm_controller(q,z,t,z,z,.005)
        assert effort[-1]==pytest.approx(sign*10)
