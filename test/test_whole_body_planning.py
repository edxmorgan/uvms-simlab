"""Protect full-state planning transport from reference loss and frame ambiguity."""
import json
from dataclasses import replace

import numpy as np
import pytest

from simlab.motion_planning import (
    MotionPlanKind, MotionPlanResult, WholeBodyLimits,
    WholeBodyPlanningRequest, WholeBodyReference,
)
from simlab.motion_planning.planners.base import PlannerTemplate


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


@pytest.mark.parametrize('mode', ['swept', 'sampled'])
def test_collision_policy_survives_request_transport(mode):
    original = replace(request(), collision_validation=mode)
    restored = WholeBodyPlanningRequest.from_payload(json.loads(json.dumps(original.as_payload())))
    assert restored.collision_validation == mode
    assert restored.as_payload()['limits'] == original.as_payload()['limits']


@pytest.mark.parametrize('mode', ['off', None, False, ['sampled']])
def test_unknown_collision_policy_is_rejected(mode):
    with pytest.raises(ValueError, match='collision_validation'):
        replace(request(), collision_validation=mode)


def test_tool_position_constraint_is_immutable_and_survives_transport():
    from simlab.motion_planning.whole_body import ToolPositionConstraint
    center = np.array([.5, 0., -2.])
    original = replace(request(), tool_position_constraint=ToolPositionConstraint(center, .01),
                       heading_preference_weight=2.)
    center[:] = 999
    restored = WholeBodyPlanningRequest.from_payload(json.loads(json.dumps(original.as_payload())))
    assert restored.tool_position_constraint.contains([.5, 0., -2.])
    assert not restored.tool_position_constraint.contains([.52, 0., -2.])
    assert restored.heading_preference_weight == 2.
    with pytest.raises(ValueError):
        restored.tool_position_constraint.center[0] = 1.


@pytest.mark.parametrize('constraint', [
    {'center': [0., 0., -2.], 'radius': .01},
    {'center': [.5, 0., -2.], 'radius': 0.},
    {'center': [.5, 0., -2.], 'radius': float('nan')},
])
def test_invalid_tool_path_constraints_are_rejected(constraint):
    with pytest.raises(ValueError):
        replace(request(), tool_position_constraint=constraint)


@pytest.mark.parametrize('change', [
    {'goal_tool_pose': [0]*7},
    {'time_limit': float('nan')},
    {'joint_names': ('e', 'd', 'c')},
    {'model_profile_json': '{"vehicle":{}}'},
    {'heading_mode': 'unknown'},
    {'start': replace(reference(), vehicle_pose=[100, 0, -2, 1, 0, 0, 0])},
])
def test_invalid_requests_rejected_before_solver(change):
    with pytest.raises(ValueError):
        replace(request(), **change)


def test_request_detects_model_snapshot_tampering():
    wire = request().as_payload()
    wire['model_profile']['vehicle']['mass'] = 11
    with pytest.raises(ValueError, match='revision'):
        WholeBodyPlanningRequest.from_payload(wire)


def test_request_rejects_old_wire_without_explicit_travel_heading_contract():
    wire = request().as_payload()
    wire['schema'] = 'simlab.whole_body_request.v2'
    wire.pop('heading_mode')
    with pytest.raises(ValueError, match='Unsupported whole-body request schema'):
        WholeBodyPlanningRequest.from_payload(wire)


def test_vehicle_only_reference_is_allowed_but_whole_body_request_requires_arm():
    sample = WholeBodyReference([0, 0, -2, 1, 0, 0, 0], [0]*6, [0]*6, [], [], [])
    assert sample.arm_position.shape == (0,)
    with pytest.raises(ValueError, match='At least one arm joint'):
        replace(request(), start=sample, joint_names=())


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


@pytest.mark.parametrize('change', [
    {'time_from_start': [0., 0.]},
    {'time_from_start': [.1, 1.]},
    {'arm_velocity': np.zeros((1, 4))},
    {'acceleration': np.full((2, 6), np.nan)},
    {'quat_wxyz': np.zeros((2, 4))},
    {'trajectory_representation': {}},
    {'control_sequence': np.zeros((2, 12))},
])
def test_timed_transport_rejects_missing_or_ambiguous_data(change):
    with pytest.raises(ValueError):
        replace(result(), **change).as_whole_body_payload()


def test_derivative_frame_cannot_be_silently_reinterpreted():
    wire = result().as_whole_body_payload()
    wire['velocity_frame'] = 'world'
    with pytest.raises(ValueError, match='convention'):
        MotionPlanResult.from_whole_body_payload(wire)


def test_existing_vehicle_planner_explicitly_rejects_whole_body_request():
    class VehiclePlanner(PlannerTemplate):
        registry_name = 'vehicle_only'

        def plan_vehicle(self, **kwargs):
            return MotionPlanResult(is_success=True)

    planner = VehiclePlanner(None)
    response = planner.plan_whole_body(request())
    assert not planner.supports_whole_body
    assert not response.is_success
    assert response.xyz is None
    assert 'does not support' in response.message


@pytest.mark.parametrize('margin', [-.01, float('nan'), np.pi])
def test_invalid_tilt_tracking_margin_is_rejected(margin):
    with pytest.raises(ValueError, match='vehicle_tilt_tracking_margin'):
        replace(request().limits, vehicle_tilt_tracking_margin=margin).validate(4)
