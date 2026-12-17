"""Protect full-state planning transport from reference loss and frame ambiguity."""
import json
from dataclasses import replace

import numpy as np
import pytest

from simlab.motion_planning import (
    MotionPlanKind, MotionPlanResult, WholeBodyLimits,
    WholeBodyPlanningRequest, WholeBodyReference,
)


def reference():
    return WholeBodyReference(
        [0, 0, -2, 1, 0, 0, 0], [.1, 0, 0, 0, 0, 0], [0]*6,
        [3.1, .7, .4, 2.1], [.01]*4, [0]*4)


def request():
    return WholeBodyPlanningRequest(
        robot_prefix='robot_1_', frame_id='world', state_stamp_ns=123,
        start=reference(), goal_tool_pose=[.5, 0, -2, 1, 0, 0, 0],
        joint_names=('e', 'd', 'c', 'b'),
        limits=WholeBodyLimits(
            position_bounds=[[-10, 10]]*3+[[0, 6]]*4,
            velocity_limits=[1]*10, acceleration_limits=[2]*10,
            actuator_names=tuple(f'actuator_{i}' for i in range(12)),
            effort_bounds=[[-10, 10]]*12, jerk_limits=[3]*10, max_vehicle_tilt=np.deg2rad(10)),
        model_profile_json=json.dumps({'vehicle': {'mass': 10}, 'manipulator': {'payload': 0}}),
        scene_revision='scene-4')


def result():
    return MotionPlanResult(
        is_success=True, kind=MotionPlanKind.TIMED_TRAJECTORY,
        frame_id='world', joint_names=('e', 'd', 'c', 'b'),
        time_from_start=np.array([0., 1.]),
        xyz=np.array([[0., 0., -2.], [.1, 0., -2.]]),
        quat_wxyz=np.array([[1., 0., 0., 0.], [-1., 0., 0., 0.]]),
        velocity=np.arange(12).reshape(2, 6)/100,
        acceleration=np.arange(12).reshape(2, 6)/1000,
        arm_position=np.tile([3.1, .7, .4, 2.1], (2, 1)),
        arm_velocity=np.arange(8).reshape(2, 4)/100,
        arm_acceleration=np.arange(8).reshape(2, 4)/1000,
        trajectory_representation={'type': 'test_curve', 'coefficients': [[1., 2.]]},
        metadata={'model_revision': 'model-2', 'scene_revision': 'scene-4'},
        path_length_cost=.1, geom_length=.1)


def test_request_json_roundtrip_preserves_start_motion_limits_and_model():
    original = replace(request(), vehicle_heading=[1., 0., .1], heading_mode='hold')
    wire = json.loads(json.dumps(original.as_payload(), allow_nan=False))
    restored = WholeBodyPlanningRequest.from_payload(wire)
    assert restored.as_payload() == original.as_payload()
    np.testing.assert_array_equal(restored.start.body_velocity, reference().body_velocity)
    # Returned model dictionaries are copies of the immutable serialized snapshot.
    restored.model_profile['vehicle']['mass'] = 999
    assert restored.model_profile['vehicle']['mass'] == 10
    with pytest.raises(ValueError):
        restored.start.arm_position[0] = 0
    with pytest.raises(ValueError):
        restored.limits.effort_bounds[0, 0] = -999



def test_timed_result_json_roundtrip_retains_every_reference_and_evaluator():
    original = result()
    wire = json.loads(json.dumps(original.as_whole_body_payload(), allow_nan=False))
    restored = MotionPlanResult.from_whole_body_payload(wire)
    assert restored.as_whole_body_payload() == original.as_whole_body_payload()
    restored.metadata['scene_revision'] = 'changed'
    assert original.metadata['scene_revision'] == 'scene-4'
    assert not original.can_transport_over_plan_vehicle_action
    with pytest.raises(ValueError, match='PlanVehicle'):
        original.as_action_payload()
