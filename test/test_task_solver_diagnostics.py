"""Diagnostic records must stay usable when inputs/solver results are invalid."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from simlab.task_solver_diagnostics import TaskSolverDiagnostics, trajectory_summary
from simlab.motion_planning.kinematics.inverse.base import IKStatus
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory


def test_failure_logs_preserve_request_id_and_invalid_values_as_valid_json():
    logger = Mock()
    robot = SimpleNamespace(prefix='robot_1_', node=SimpleNamespace(get_logger=lambda: logger))
    trace = TaskSolverDiagnostics(robot, 'endpoint_ik')
    trace.emit('input', value=np.array([np.nan, np.inf, 1.]))
    trace.emit('solver_output', warning=True, status=IKStatus.FAILED)
    first = json.loads(logger.debug.call_args_list[0].args[0].removeprefix('[task_solver] '))
    second = json.loads(logger.debug.call_args_list[1].args[0].removeprefix('[task_solver] '))
    assert first['request_id'] == second['request_id'] == trace.request_id
    assert first['value'] == ['nan', 'inf', 1.]
    assert second['status'] == 'failed'
    logger.info.assert_not_called()
    assert trace.request_id in logger.warning.call_args.args[0]


def test_normal_execution_logs_only_a_short_acceptance_without_serializing_evidence():
    logger = Mock()
    logger.is_enabled_for.return_value = False
    robot = SimpleNamespace(prefix='robot_1_', node=SimpleNamespace(get_logger=lambda: logger))
    trace = TaskSolverDiagnostics(robot, 'WholeBodyRRTConnect')
    evidence = Mock()
    evidence.__str__ = Mock(side_effect=AssertionError('debug evidence serialized'))
    for event in ('input', 'solver_output', 'prepared', 'accepted'):
        trace.emit(event, evidence=evidence, duration_sec=2.58)
    logger.debug.assert_not_called()
    logger.info.assert_called_once_with(
        f'[{trace.request_id}] WholeBodyRRTConnect accepted; duration=2.58s')


def test_path_log_is_bounded_and_always_includes_real_first_and_last_knots():
    path = np.tile([0.,0.,-2.,1.,0.,0.,0.,3.1,.7,.4,2.1], (40,1))
    path[:,0] = np.linspace(0,1,40)
    curve = WholeBodyTrajectory(path, np.ones(39))
    summary = trajectory_summary(curve)
    assert summary['knot_count'] == 40 and summary['knots_truncated']
    assert len(summary['knot_indices']) == 16
    np.testing.assert_array_equal(summary['configurations_world_xyz_quat_wxyz_arm'][[0,-1]], path[[0,-1]])
