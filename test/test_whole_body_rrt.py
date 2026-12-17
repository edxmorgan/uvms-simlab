"""Whole-body path/derivative/dynamics validation, independent of robot execution."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.whole_body import WholeBodyLimits, WholeBodyPlanningRequest, WholeBodyReference
from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.whole_body_model import WholeBodyModel, WholeBodyCollisionScene

ROOT = Path(__file__).resolve().parents[1]



@pytest.fixture(scope='module')
def physical_model():
    import xacro
    from ament_index_python.packages import get_package_share_directory
    description_root = Path(get_package_share_directory('ros2_control_blue_reach_5'))
    document = xacro.parse(f'''<robot name="test" xmlns:xacro="http://www.ros.org/wiki/xacro">
      <xacro:include filename="{description_root}/xacro/urdf.xacro"/>
      <xacro:bluerov2_heavy_alpha_urdf robot_name="dory" prefix="robot_1_" attach_to_world="false"/>
      </robot>''')
    xacro.process_doc(document)
    description = document.toxml()
    names = tuple(f'robot_1__axis_{letter}' for letter in 'edcb')
    start = WholeBodyReference([0, 0, -2, 1, 0, 0, 0], np.zeros(6), np.zeros(6),
                              [3.1, .7, .4, 2.1], np.zeros(4), np.zeros(4))
    limits = WholeBodyLimits([[-3, 3], [-3, 3], [-5, 0]]+[[1, 5.5], [.01, 3.4], [.01, 3.4], [.01, 5.7]],
        [.15]*3+[.2]*3+[.3]*4, [.1]*3+[.2]*3+[.5]*4,
        tuple(f'robot_1_thruster_{i}' for i in range(1, 9))+names,
        [[-30, 30]]*8+[[-1.5, 1.5], [-1, 1], [-1, 1], [-.54, .54]], [1]*10,
        max_vehicle_tilt=np.deg2rad(10))
    request = WholeBodyPlanningRequest('robot_1_', 'world', 1, start,
        [0, 0, -2, 1, 0, 0, 0], names, limits,
        (ROOT/'resource/dynamics_profiles/dory_alpha.json').read_text(), 'scene', time_limit=5., heading_mode='free')
    import xml.etree.ElementTree as ET
    frozen = {j.get('name'): 0. for j in ET.fromstring(description).findall('joint')
              if j.get('name') not in names and j.get('type') != 'fixed' and j.find('mimic') is None}
    model = WholeBodyModel(ROOT/'resource', request, description, fixed_joint_positions=frozen)
    goal = model.tool_pose(np.r_[start.vehicle_pose, start.arm_position])
    request = replace(request, goal_tool_pose=goal+np.r_[.1, np.zeros(6)])
    model.request = request
    return model, request, description



def make_scene(model, request, description):
    from simlab.utils.meshes import collect_env_meshes
    from simlab.fcl_checker import FCLWorld
    world = FCLWorld.__new__(FCLWorld)
    world.env_xyz_bounds = (-3, 3, -3, 3, -5, 0)
    world.bodies_robot = world._build_fcl_bodies(collect_env_meshes(description)[0], 'robot')
    world.bodies_env = []
    world.bodies_dynamic = []
    return WholeBodyCollisionScene(model, world, request.scene_revision), world



def test_whole_body_plan_uses_real_models_and_preserves_source_path(physical_model):
    model, request, description = physical_model
    scene, _ = make_scene(model, request, description)
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request)
    assert result.is_success, result.message
    restored = WholeBodyTrajectory.from_payload(result.as_whole_body_payload()['trajectory_representation'])
    final = restored.sample(restored.duration)
    np.testing.assert_allclose(model.tool_pose(np.r_[final.vehicle_pose, final.arm_position])[:3],
                               request.goal_tool_pose[:3], atol=1e-7)
    assert result.metadata['dynamics_samples'] > 2
    assert not result.can_transport_over_plan_vehicle_action
    assert all(scene.is_valid(np.r_[r.vehicle_pose, r.arm_position])
               for r in (restored.sample(t) for t in np.linspace(0., restored.duration, 31)))
    print('Whole-body direct plan seconds:', result.metadata['elapsed_seconds'])



@pytest.mark.parametrize('heading_mode', ['free', 'path_heading'])
def test_native_rrt_connect_detours_around_obstacle(heading_mode):
    # Exercise the actual native search, rather than only its direct-edge fast path.
    start = np.array([-1., 0, -2, 1, 0, 0, 0, .5])
    goal = start.copy(); goal[0] = 1.
    def valid(q):
        return not (abs(q[0]) < .3 and abs(q[1]) < .5)
    def edge(a, b):
        return all(valid(a+(b-a)*s) for s in np.linspace(0, 1, 101))
    from simlab.motion_planning.heading import heading_connection, compile_heading_path
    def connection(a, b):
        expanded = heading_connection(a, b, heading_mode, horizontal_resolution_m=.01)
        return all(edge(first, second) for first, second in zip(expanded[:-1], expanded[1:]))
    from time import monotonic
    path = WholeBodyRrtConnectPlanner._search(start, [goal],
        np.array([[-2, 2], [-2, 2], [-3, -1], [0, 1]]), valid, connection,
        monotonic()+3., lambda: False, velocity_limits=np.ones(7), motion_weights=np.ones(4),
        max_vehicle_tilt=np.deg2rad(10))
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], goal)
    expanded = compile_heading_path(path, heading_mode, horizontal_resolution_m=.01)
    assert all(edge(a, b) for a, b in zip(expanded[:-1], expanded[1:]))
    if heading_mode == 'path_heading':
        for a, b in zip(expanded[:-1], expanded[1:]):
            direction = b[:2]-a[:2]
            if np.linalg.norm(direction) > .01:
                forward = Rotation.from_quat(a[[4, 5, 6, 3]]).apply([1., 0., 0.])
                assert np.dot(forward[:2], direction) > 0.



def test_execution_samples_all_references_on_one_clock_and_rejects_clock_reset(physical_model):
    from types import SimpleNamespace
    from simlab.reference_execution import advance_reference as sample
    from simlab.motion_execution import MotionExecutionServer
    _, request, _ = physical_model
    a = np.r_[request.start.vehicle_pose, request.start.arm_position]
    b = a.copy(); b[0] += .1; b[7] += .1
    trajectory = WholeBodyTrajectory([a, b], [2.])
    ticks = iter([10., 11., 12., 13., 11.])
    motion = dict(sampler=trajectory, clock=None, previous=None, guard=lambda: None,
                  grasper=np.array([0.]), finished=False)
    robot = SimpleNamespace(_whole_body_motion=motion,
        world_nwu_to_map_ned=lambda p, q: (p, np.zeros(3)), normalize_angle=lambda a, b: a,
        pose_command=[0.]*6, arm=SimpleNamespace(),
        planner_action_client=SimpleNamespace(busy=False), _planning_settle_timer=None,
        _motion_calculation=None, execution_gate=SimpleNamespace(releasing=False))
    def execution_now():
        value = next(ticks)
        robot._control_ros_stamp_ns = int(value*1e9)
        return value
    robot._execution_now = execution_now
    sample(robot, {'grasper_q': [.0004]})  # Normal startup feedback quantization.
    assert MotionExecutionServer.pending(robot)
    sample(robot, {'grasper_q': [.0004]})
    reference = trajectory.sample(1.)
    np.testing.assert_array_equal(robot.pose_command[:3], reference.vehicle_pose[:3])
    np.testing.assert_array_equal(robot.body_vel_command, reference.body_velocity)
    np.testing.assert_array_equal(robot.body_acc_command, reference.body_acceleration)
    np.testing.assert_array_equal(robot.arm.q_command, reference.arm_position)
    np.testing.assert_array_equal(robot.arm.dq_command, reference.arm_velocity)
    np.testing.assert_array_equal(robot.arm.ddq_command, reference.arm_acceleration)
    np.testing.assert_array_equal(motion['reference'].vehicle_pose, reference.vehicle_pose)
    assert motion['sample_stamp'].sec == 11 and motion['sample_stamp'].nanosec == 0
    sample(robot, {'grasper_q': [.0004]})
    assert motion['finished'] and not MotionExecutionServer.pending(robot)
    from unittest.mock import patch
    final_reference = motion['reference']
    with patch.object(trajectory, 'sample', side_effect=AssertionError('resampled a final hold')):
        sample(robot, {'grasper_q': [.0004]})
    assert motion['reference'] is final_reference and motion['sample_stamp'].sec == 13
    with pytest.raises(ValueError, match='backwards'):
        sample(robot, {'grasper_q': [.0004]})
    # A new accepted motion owns a new clock and must never reuse the old end.
    robot._whole_body_motion = dict(sampler=trajectory, clock=None, previous=None,
        guard=lambda: None, grasper=np.array([0.]), finished=False)
    robot._execution_now = lambda: 20.
    robot._control_ros_stamp_ns = 20_000_000_000
    sample(robot, {'grasper_q': [.0004]})
    np.testing.assert_array_equal(robot._whole_body_motion['reference'].vehicle_pose, a[:7])
