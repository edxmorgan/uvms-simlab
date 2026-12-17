"""The launched service and offline callers share one prepared compute owner."""
from dataclasses import asdict
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock
import json

import fcl
import numpy as np
import pytest

from simlab.planning_engine import PlanningEngine, json_data
from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKRequest, IKResult, IKStatus
from simlab.motion_planning.whole_body_model import WholeBodyModel
from simlab.motion_planning.trajectory_generators.vehicle_reference import calculate_vehicle_reference
from test_whole_body_rrt import physical_model, make_scene, ROOT


def engine_scene(physical_model):
    model, request, description = physical_model
    _, world = make_scene(model, request, description)
    return PlanningEngine(ROOT/'resource', description, world), model, request


def test_endpoint_json_roundtrip_uses_registered_source_solver(physical_model):
    engine, model, request = engine_scene(physical_model)
    start = request.start
    pose = np.r_[start.vehicle_pose[:3], np.zeros(3)]
    goal = model.tool_pose(np.r_[start.vehicle_pose, start.arm_position])
    from scipy.spatial.transform import Rotation
    args = WholeBodyIKRequest(start.arm_position, pose, goal[:3],
        Rotation.from_quat(goal[[4, 5, 6, 3]]).as_matrix(), model.mount, model.tip,
        model.arm_bounds[:, 0], model.arm_bounds[:, 1])
    result = engine.solve_endpoint('whole_body_endpoint', json_data(asdict(args)), monotonic()+1.)
    assert result['status'] == 'success'
    assert result['joints'] is not None and result['vehicle_pose'] is not None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert engine.solvers['whole_body_endpoint'].time_budget > 0


def test_vehicle_preparation_equals_canonical_compiler(physical_model):
    engine, _, _ = engine_scene(physical_model)
    settings = dict(current_position=[0., 0., -2.], current_velocity=[0.]*3,
        current_acceleration=[0.]*3, target_position=[.2, 0., -2.], target_velocity=[0.]*3,
        target_acceleration=[0.]*3, max_velocity=[.15]*3, max_acceleration=[.1]*3,
        max_jerk=[1.]*3, intermediate_positions=[])
    payload = dict(settings=settings, configurations=[[0, 0, -2, 1, 0, 0, 0],
        [.2, 0, -2, 1, 0, 0, 0]], heading_mode='path_heading',
        angular_limits=dict(velocity=[.2]*3, acceleration=[.2]*3, jerk=[1.]*3),
        horizontal_resolution_m=.01)
    assert engine.prepare_vehicle(payload, monotonic()+2.) == calculate_vehicle_reference(**payload)


def test_prepared_exports_and_parsed_tree_are_reused_without_live_model_state(physical_model, monkeypatch):
    engine, model, request = engine_scene(physical_model)
    monkeypatch.setattr('simlab.motion_planning.whole_body_model.ca.Function.load',
                        Mock(side_effect=AssertionError('request reloaded source export')))
    auxiliary = {name: transform for name, _, _, transform in model.joints
                 if name not in request.joint_names}
    first = WholeBodyModel(ROOT/'resource', request, engine.description,
        fixed_joint_positions={}, fixed_link_transforms=auxiliary, assets=engine.assets,
        endpoint_ik=engine.solvers['whole_body_endpoint'])
    second = WholeBodyModel(ROOT/'resource', request, engine.description,
        fixed_joint_positions={}, fixed_link_transforms=auxiliary, assets=engine.assets,
        endpoint_ik=engine.solvers['whole_body_endpoint'])
    assert first.fk is second.fk and first.arm_inverse is second.arm_inverse
    assert first.nominal is not second.nominal and first._effort_maps is not second._effort_maps
    first.mount[:] = 999
    assert not np.any(second.mount == 999)
    with pytest.raises(TypeError):
        engine.assets.geometry['base_pose'] = ()


def test_whole_body_result_uses_request_local_environment_objects(physical_model):
    engine, model, request = engine_scene(physical_model)
    geometry = fcl.Sphere(.01)
    original = fcl.CollisionObject(geometry, fcl.Transform(np.eye(3), [20., 20., 20.]))
    engine.world.bodies_env.append(dict(frame='test_obstacle', geom=geometry, fcl_obj=original,
        local_bounds=np.array([[-.01]*3, [.01]*3])))
    auxiliary = {name: transform for name, _, _, transform in model.joints
                 if name not in request.joint_names}
    result = engine.plan_whole_body(dict(request=request.as_payload(), planner='WholeBodyRRTConnect',
        environment={'test_obstacle': [np.eye(3).tolist(), [25., 25., 25.]]},
        obstacles=[], auxiliary=json_data(auxiliary), diagnostic_id='engine-test'), monotonic()+5.)
    assert 'display_paths' in result and 'display_paths' not in result['metadata']
    np.testing.assert_array_equal(original.getTranslation(), [20., 20., 20.])
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_deadline_cancellation_and_unknown_payload_never_call_solver():
    engine = PlanningEngine.__new__(PlanningEngine)
    engine.solvers = {'test': Mock()}
    with pytest.raises(ValueError, match='deadline'):
        engine.solve_endpoint('test', {}, monotonic()-1.)
    with pytest.raises(ValueError, match='cancelled'):
        engine.prepare_vehicle({}, monotonic()+1., termination_requested=lambda: True)
    with pytest.raises(ValueError, match='fields'):
        engine.solve_endpoint('test', {'callable': 'invalid'}, monotonic()+1.)
    engine.solvers['test'].solve_request.assert_not_called()
    with pytest.raises(ValueError, match='Unknown whole-body planner'):
        engine.plan_whole_body(dict(request={}, environment={}, obstacles=[], auxiliary={},
                                    planner='unregistered'), monotonic()+1.)


def test_json_data_rejects_objects_and_nonfinite_values():
    assert json_data(asdict(IKResult(IKStatus.FAILED)))['status'] == 'failed'
    for invalid in (float('nan'), np.array([float('inf')]), object(), {1: 'bad'}):
        with pytest.raises((ValueError, TypeError)):
            json_data(invalid)


def test_scene_replacement_reuses_exports_and_commits_only_complete_assets(physical_model, monkeypatch):
    engine, _, _ = engine_scene(physical_model)
    old_assets, old_world, old_description = engine.assets, engine.world, engine.description
    monkeypatch.setattr('simlab.motion_planning.whole_body_model.ca.Function.load',
                        Mock(side_effect=AssertionError('scene replacement reloaded export')))
    replacement = SimpleNamespace()
    engine.replace_scene(old_description, replacement)
    assert engine.world is replacement
    assert engine.assets.arm_inverse is old_assets.arm_inverse
    assert engine.assets.fk is old_assets.fk
    assert engine.assets.joints == old_assets.joints
    committed = engine.assets
    with pytest.raises(Exception):
        engine.replace_scene('invalid XML', old_world)
    assert engine.assets is committed and engine.world is replacement
    assert engine.description == old_description


def test_optional_preview_budget_preserves_admitted_result(physical_model, monkeypatch):
    engine, model, request = engine_scene(physical_model)
    auxiliary = {name: transform for name, _, _, transform in model.joints
                 if name not in request.joint_names}
    clock = [monotonic()]
    deadline = clock[0]+5.
    monkeypatch.setattr('simlab.planning_engine.monotonic', lambda: clock[0])

    def exhaust_preview(sampler, fk, mounting, tip, *, check_budget):
        clock[0] = deadline-.01
        check_budget()
        raise AssertionError('preview should yield before delivery reserve')

    monkeypatch.setattr('simlab.planning_engine.task_path_samples', exhaust_preview)
    result = engine.plan_whole_body(dict(request=request.as_payload(),
        environment={}, obstacles=[], auxiliary=json_data(auxiliary)), deadline)
    assert result['metadata']['preview_status'] == 'budget_exhausted'
    assert 'display_paths' not in result
    assert json.loads(json.dumps(result, allow_nan=False)) == result
