"""Result subscription transport failures must revoke planner ownership."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from action_msgs.msg import GoalStatus
from rclpy.task import Future

from simlab.planning_client import PlanningClient


def client_fixture():
    client = PlanningClient.__new__(PlanningClient)
    client.node = Mock()
    client._group = object()
    client._generation = 0
    client._active = client._watchdog = None
    client._closed = False
    client._watchdog_clock = object()
    action_client = Mock()
    client._clients = {'vehicle': action_client}
    callbacks = []
    action_client.send_goal_async.return_value.add_done_callback.side_effect = callbacks.append
    return client, action_client, callbacks


def test_result_request_failure_releases_client_and_reports_failure():
    client, _, callbacks = client_fixture()
    handle = Mock(accepted=True)
    handle.get_result_async.side_effect = RuntimeError('result transport disconnected')
    failures, received = [], []
    assert client.submit_vehicle({}, robot_prefix='r_', scene_revision='scene', time_limit=1.,
                                 on_success=received.append, on_failure=failures.append)
    assert client.busy
    # Acceptance arrives later, as it does through the ROS executor.
    callbacks[0](SimpleNamespace(result=lambda: handle))
    assert not client.busy
    assert not received
    assert len(failures) == 1 and 'result transport disconnected' in failures[0]
    handle.cancel_goal_async.assert_called_once()
    client.node.destroy_timer.assert_called_once()


def test_completed_ros_future_does_not_hide_success_callback_exception():
    client, _, callbacks = client_fixture()
    result = Future()
    result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,
        result=SimpleNamespace(success=True, trajectory_json='{}')))
    handle = Mock(accepted=True)
    handle.get_result_async.return_value = result
    on_success = Mock(side_effect=RuntimeError('admission callback failed'))
    on_failure = Mock()
    assert client.submit_vehicle({}, robot_prefix='r_', scene_revision='scene', time_limit=1.,
                                 on_success=on_success, on_failure=on_failure)
    with pytest.raises(RuntimeError, match='admission callback failed'):
        callbacks[0](SimpleNamespace(result=lambda: handle))
    assert not client.busy
    on_success.assert_called_once_with({})
    on_failure.assert_not_called()
