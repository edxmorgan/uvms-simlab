"""Asynchronous, generation-owned clients for the launch-prepared calculators."""
import json
from time import monotonic

import numpy as np
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from action_msgs.msg import GoalStatus

from simlab.action import PlanWholeBody, PrepareVehicleTrajectory, SolveEndpointIK
from simlab.planning_protocol import json_data, endpoint_result


class PlanningClient:
    action_types = {'endpoint': SolveEndpointIK, 'vehicle': PrepareVehicleTrajectory,
                    'whole_body': PlanWholeBody}
    names = {'endpoint': 'planner/endpoint_ik', 'vehicle': 'planner/vehicle_trajectory',
             'whole_body': 'planner/whole_body'}

    def __init__(self, node):
        self.node = node
        # Completion owns Robot mutations, so share the control callback owner.
        self._group = node.default_callback_group
        self._clients = {kind: ActionClient(node, action, self.names[kind], callback_group=self._group)
                         for kind, action in self.action_types.items()}
        self._generation = 0
        self._active = None
        self._watchdog = None
        self._closed = False
        self._watchdog_clock = Clock(clock_type=ClockType.STEADY_TIME)

    @property
    def busy(self):
        return self._active is not None

    def ready(self, kind=None):
        return (not self._closed and all(client.server_is_ready() for client in
                (self._clients.values() if kind is None else [self._clients[kind]])))

    def submit_endpoint(self, solver_name, request, **kwargs):
        return self._submit('endpoint', request, solver_name=solver_name, **kwargs)

    def submit_vehicle(self, payload, **kwargs):
        return self._submit('vehicle', payload, **kwargs)

    def submit_whole_body(self, payload, **kwargs):
        return self._submit('whole_body', payload, **kwargs)

    def _clear(self):
        active, self._active = self._active, None
        if self._watchdog is not None:
            self._watchdog.cancel()
            self.node.destroy_timer(self._watchdog)
            self._watchdog = None
        return active

    def cancel(self):
        self._generation += 1
        active = self._clear()
        if active is not None and active.get('handle') is not None:
            self._cancel_handle(active['handle'])
        return active is not None

    def _cancel_handle(self, handle):
        # Remote cancellation is best effort. Local generation revocation must
        # still let the execution owner close its gate if transport has failed.
        try:
            handle.cancel_goal_async()
        except Exception as error:
            self.node.get_logger().warning(f'Planning cancellation transport failed: {error}')

    def close(self):
        self.cancel()
        self._closed = True
        for client in self._clients.values():
            client.destroy()

    def _submit(self, kind, payload, *, robot_prefix, scene_revision, time_limit,
                on_success, on_failure, progress=None, solver_name=None):
        if self.busy or not self.ready(kind):
            on_failure('Planning calculator is busy or unavailable')
            return False
        try:
            limit = float(time_limit)
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError('Calculation time limit must be finite and positive')
            goal = self.action_types[kind].Goal()
            goal.robot_prefix, goal.scene_revision, goal.time_limit = robot_prefix, scene_revision, limit
            goal.request_json = json.dumps(json_data(payload), allow_nan=False, separators=(',', ':'))
            if kind == 'endpoint':
                goal.solver_name = solver_name
        except (ValueError, TypeError) as error:
            on_failure(str(error))
            return False
        self._generation += 1
        generation = self._generation
        active = self._active = {'handle': None, 'deadline': monotonic()+limit, 'last_stage': None}
        def current():
            return self._generation == generation and self._active is active
        def fail(message):
            if current():
                self.cancel()
                on_failure(message)
        def deadline_message(message):
            last_stage = active['last_stage']
            return message if last_stage is None else f'{message}; last stage: {last_stage}'
        def watchdog():
            if current() and monotonic() >= active['deadline']:
                fail(deadline_message('Planning calculation timed out; previous reference retained'))
        def feedback(message):
            if current() and monotonic() < active['deadline']:
                active['last_stage'] = message.feedback.stage
                if progress is not None:
                    progress(message.feedback.stage)
        def result_done(future):
            if not current():
                return
            if monotonic() >= active['deadline']:
                fail(deadline_message('Planning result arrived after its deadline'))
                return
            try:
                envelope = future.result()
                response = envelope.result
                if envelope.status != GoalStatus.STATUS_SUCCEEDED or not response.success:
                    fail(response.message or 'Planning calculation failed')
                    return
                field = 'result_json' if kind == 'endpoint' else 'trajectory_json'
                result = json.loads(getattr(response, field))
                if not isinstance(result, dict):
                    raise ValueError('Planning result must be an object')
                if kind == 'endpoint':
                    result = endpoint_result(result)
            except Exception as error:
                fail(f'Invalid planning response: {error}')
                return
            self._clear()
            on_success(result)
        def accepted(future):
            try:
                handle = future.result()
            except Exception as error:
                fail(f'Planning request failed: {error}')
                return
            if not current():
                if handle.accepted:
                    self._cancel_handle(handle)
                return
            if not handle.accepted:
                fail('Planning calculation rejected (busy, stale scene or invalid request)')
                return
            active['handle'] = handle
            if monotonic() >= active['deadline']:
                fail(deadline_message('Planning request expired before acceptance'))
                return
            try:
                result_future = handle.get_result_async()
            except Exception as error:
                fail(f'Planning result subscription failed: {error}')
                return
            result_future.add_done_callback(result_done)
        try:
            self._watchdog = self.node.create_timer(.01, watchdog, callback_group=self._group,
                                                   clock=self._watchdog_clock)
            self._clients[kind].send_goal_async(goal, feedback_callback=feedback).add_done_callback(accepted)
        except Exception as error:
            fail(f'Planning request could not start: {error}')
            return False
        return True
