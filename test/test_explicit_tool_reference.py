import json
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
from simlab import mcap_to_replay_profile as converter
from simlab.controllers.cmd_replay import CmdReplayController
from simlab.reference_runtime import IssuedReference
from simlab.robot import Robot
import simlab.robot as robot_module


def make_profile(tmp_path):
    folder=tmp_path/'explicit';folder.mkdir()
    rows=[]
    for t in (1.,0.):
        row=dict(time_sec=t,**{k:0. for k in converter.TARGET_COLUMNS})
        row.update(zip(converter.TOOL_POSE_COLUMNS,[t+10]*6))
        row.update(zip(converter.TOOL_VELOCITY_COLUMNS,[t+20]*3))
        rows.append(row)
    converter._write_commands_csv(folder/'commands.csv',rows)
    columns=dict(vehicle=converter.VEHICLE_REFERENCE_POSE_COLUMNS,
        vehicle_velocity=converter.VEHICLE_REFERENCE_VELOCITY_COLUMNS,
        vehicle_acceleration=converter.VEHICLE_REFERENCE_ACCELERATION_COLUMNS,
        manipulator=converter.ARM_REFERENCE_POSITION_COLUMNS,
        manipulator_velocity=converter.ARM_REFERENCE_VELOCITY_COLUMNS,
        manipulator_acceleration=converter.ARM_REFERENCE_ACCELERATION_COLUMNS)
    manifest=dict(csv='commands.csv',columns=columns,reset={'robot_dynamics_profile':'dory_alpha'},
        subsystem_mode=dict(vehicle='track_reference',manipulator='track_reference'),
        tool_reference=dict(frame='map_nwu',pose_columns=converter.TOOL_POSE_COLUMNS,
                            velocity_columns=converter.TOOL_VELOCITY_COLUMNS))
    (folder/'replay.json').write_text(json.dumps(manifest))
    node=Mock();params={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda key:NS(value=params[key])
    controller=CmdReplayController(node,robot_prefix='robot_1_');controller.profiles_root=tmp_path
    return controller,folder


def test_explicit_tool_values_follow_selected_sorted_sample(tmp_path):
    controller,_=make_profile(tmp_path)
    assert controller.load_profile('explicit')
    np.testing.assert_array_equal(controller.tool_reference_at(0)[0],[10.]*6)
    np.testing.assert_array_equal(controller.tool_reference_at(1)[1],[21.]*3)
    assert controller.tool_reference_at(None) is None


@pytest.mark.parametrize('invalid',['missing','nonfinite','frame'])
def test_explicit_tool_metadata_is_strict(tmp_path,invalid):
    controller,folder=make_profile(tmp_path)
    if invalid=='frame':
        manifest=json.loads((folder/'replay.json').read_text());manifest['tool_reference']['frame']='other'
        (folder/'replay.json').write_text(json.dumps(manifest))
    else:
        text=(folder/'commands.csv').read_text()
        text=text.replace('tool_ref_x','missing_tool') if invalid=='missing' else text.replace('10','nan')
        (folder/'commands.csv').write_text(text)
    assert not controller.load_profile('explicit')
    assert controller.times_sec.size==0


def test_metrics_preserve_explicit_tool_reference_without_reference_fk(monkeypatch):
    reference=dict(pose=[0.]*6,body_vel=[0.]*6,q=[0.]*5,dq=[0.]*5,
                   tool_pose=[10.]*6,tool_velocity=[20.]*3)
    issued=IssuedReference.capture(state=dict(pose=[0.]*6,body_vel=[0.]*6,q=[0.]*5,dq=[0.]*5),
        reference=reference,active=True)
    def measured_tool_only(sample, *args):
        assert 'tool_pose' not in sample
        return np.zeros(6)
    fk=Mock(side_effect=measured_tool_only)
    monkeypatch.setattr(robot_module,'tool_pose_from_sample',fk)
    monkeypatch.setattr(robot_module,'tool_velocity_from_sample',Mock(side_effect=AssertionError('reference velocity recalculated')))
    robot=NS(fk_eval=Mock(),tool_jacobian=Mock(),performance_metrics=NS(update=Mock(return_value={})))
    Robot._update_controller_performance_metrics(robot,issued)
    assert fk.call_count==1
    np.testing.assert_array_equal(robot._issued_reference.reference['tool_pose'],reference['tool_pose'])
    np.testing.assert_array_equal(robot._issued_reference.reference['tool_velocity'],reference['tool_velocity'])
