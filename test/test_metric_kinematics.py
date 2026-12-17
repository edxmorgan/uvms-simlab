from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from simlab.motion_planning.kinematics.forward import tool_pose_from_sample
from simlab.motion_planning.kinematics.forward import load_forward_kinematics
from simlab.controller_profiles import ARM_DEFAULTS


@pytest.fixture
def fk():
    return load_forward_kinematics(Path(__file__).parents[1] / 'resource')


def tool(sample, fk):
    return tool_pose_from_sample(sample, fk, ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)


def test_vehicle_translation_maps_ned_to_nwu_without_changing_tool_rotation(fk):
    sample = dict(pose=np.array([1., 2., 3., .1, -.2, .4]), q=np.array([3.1, .7, .4, 2.1]))
    a = tool(sample, fk)
    moved = sample['pose'].copy()
    moved[:3] += [2., 3., 4.]
    b = tool(sample | {'pose': moved}, fk)
    np.testing.assert_allclose(b[:3] - a[:3], [2., -3., -4.], atol=1e-12)
    assert (Rotation.from_euler('xyz', a[3:]).inv() * Rotation.from_euler('xyz', b[3:])).magnitude() < 1e-12


def test_tool_detects_arm_motion_with_stationary_vehicle(fk):
    sample = dict(pose=np.zeros(6), q=np.array([3.1, .7, .4, 2.1]))
    a = tool(sample, fk)
    b = tool(sample | {'q': sample['q'] + [0., .1, 0., 0.]}, fk)
    assert np.linalg.norm(a[:3] - b[:3]) > .001


@pytest.mark.parametrize('sample', [dict(pose=[0]*5, q=[0]*4), dict(pose=[0]*6, q=[0]*3), dict(pose=[float('nan')]*6, q=[0]*4)])
def test_invalid_samples_do_not_call_fk(sample):
    fk = Mock()
    with pytest.raises(ValueError):
        tool(sample, fk)
    fk.assert_not_called()


def test_source_tool_velocity_matches_pose_derivative_for_combined_motion(fk):
    from simlab.motion_planning.kinematics.forward import (
        load_tool_geometric_jacobian, tool_velocity_from_sample)
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    from simlab.utils.frames import PoseX
    jacobian = load_tool_geometric_jacobian(Path(__file__).parents[1] / 'resource')
    rng = np.random.default_rng(28)
    def measured(sample):
        xyz, rpy = PoseX.from_pose(xyz=sample.vehicle_pose[:3], rot=sample.vehicle_pose[3:],
            rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
        return dict(pose=np.r_[xyz, rpy], q=sample.arm_position,
                    body_vel=sample.body_velocity, dq=sample.arm_velocity)
    for _ in range(25):
        configurations = np.column_stack((rng.uniform(-2., 2., (2, 3)),
            Rotation.from_euler('xyz', rng.uniform(-1., 1., (2, 3))).as_quat()[:, [3, 0, 1, 2]],
            rng.uniform([1., .01, .01, .01], [5.5, 3.4, 3.4, 5.7], (2, 4))))
        trajectory = WholeBodyTrajectory(configurations, [3.])
        for t in (.2, 1.4, 2.8):
            state = measured(trajectory.sample(t))
            velocity = tool_velocity_from_sample(state, jacobian,
                ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
            h = 1e-5
            derivative = (tool(measured(trajectory.sample(t+h)), fk)[:3]
                          - tool(measured(trajectory.sample(t-h)), fk)[:3]) / (2*h)
            np.testing.assert_allclose(velocity, derivative, atol=2e-9, rtol=2e-8)
