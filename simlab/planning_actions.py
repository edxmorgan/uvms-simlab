"""Explicit ROS calculation adapters around the launch-prepared planning engine."""
import hashlib
import json
import math
import threading
from time import monotonic

from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.task import Future

from simlab.action import PlanWholeBody, PrepareVehicleTrajectory, SolveEndpointIK
from simlab.task_solver_diagnostics import failure_summary


class PlanningAdmission:
    """One bounded calculation across all action interfaces, without a work queue."""
    def __init__(self):
        self._lock = threading.Lock()
        self._reserved = False
        self.handle = None
        self.deadline = None

    def reserve(self, time_limit):
        with self._lock:
            if self._reserved:
                return False
            self._reserved = True
            self.deadline = monotonic() + time_limit
            return True

    def claim(self, handle):
        with self._lock:
            self.handle = handle
            return self.deadline

    def release(self, handle):
        with self._lock:
            if self.handle is handle:
                self.handle = None
                self.deadline = None
                self._reserved = False


class PlanningActions:
    """ROS callbacks stay responsive while the server's single thread runs mathematics."""
    specifications = (
        ('endpoint', SolveEndpointIK, 'planner/endpoint_ik', 'result_json'),
        ('vehicle', PrepareVehicleTrajectory, 'planner/vehicle_trajectory', 'trajectory_json'),
        ('whole_body', PlanWholeBody, 'planner/whole_body', 'trajectory_json'),
    )

    def __init__(self, node, engine, admission):
        self.node, self.engine, self.admission = node, engine, admission
        self._closing = threading.Event()
        self.servers = []
        for kind, action_type, name, field in self.specifications:
            def execution_callback(k, a, f):
                async def execute(handle):
                    return await self.execute(handle, k, a, f)
                return execute
            self.servers.append(ActionServer(node, action_type, name,
                goal_callback=lambda request, k=kind: self.goal(request, k),
                handle_accepted_callback=self.accepted,
                cancel_callback=lambda _: CancelResponse.ACCEPT,
                execute_callback=execution_callback(kind, action_type, field),
                callback_group=ReentrantCallbackGroup()))

    def revision(self):
        return hashlib.sha256(self.engine.description.encode()).hexdigest()

    def goal(self, request, kind):
        if self.node.scene_participant.held:
            return GoalResponse.REJECT
        try:
            if request.robot_prefix not in self.node.fcl_world.robot_prefixes:
                raise ValueError('Unknown robot')
            if request.scene_revision != self.revision():
                raise ValueError('Stale scene revision')
            limit = float(request.time_limit)
            if not math.isfinite(limit) or limit <= 0 or limit > self.node.max_calculation_time:
                raise ValueError('Invalid calculation budget')
            payload = json.loads(request.request_json)
            if not isinstance(payload, dict):
                raise ValueError('Calculation input must be an object')
            if kind == 'endpoint' and not request.solver_name:
                raise ValueError('Endpoint solver is required')
            if kind == 'whole_body':
                captured = payload.get('request', {})
                if (captured.get('robot_prefix') != request.robot_prefix
                        or captured.get('scene_revision') != request.scene_revision):
                    raise ValueError('Whole-body payload identity differs from action goal')
        except (ValueError, TypeError) as error:
            self.node.get_logger().warning(f'Calculation rejected: {error}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT if self.admission.reserve(limit) else GoalResponse.REJECT

    def accepted(self, handle):
        self.admission.claim(handle)
        try:
            handle.execute()
        except Exception:
            self.admission.release(handle)
            raise

    async def execute(self, handle, kind, action_type, result_field):
        request = handle.request
        deadline = self.admission.deadline
        completion = Future(executor=self.node.executor)
        last_progress = {'stage': 'accepted_request'}
        failure_logged = False

        def log_failure(message):
            """Diagnostics survive transport expiry without reviving a result."""
            nonlocal failure_logged
            if failure_logged:
                return
            failure_logged = True
            try:
                if message.startswith('[task_solver] '):
                    # The engine owns the complete physics/search failure record.
                    # Preserve it verbatim rather than replacing it at the deadline.
                    record = message
                else:
                    try:
                        payload = json.loads(request.request_json)
                    except (ValueError, TypeError, AttributeError):
                        payload = {}
                    diagnostic_id = payload.get('diagnostic_id')
                    record = '[task_solver] '+json.dumps(dict(
                        schema='simlab.task_solver.v1', request_id=diagnostic_id,
                        robot=request.robot_prefix, solver=(getattr(request, 'solver_name', None)
                            if kind == 'endpoint' else payload.get('planner', 'WholeBodyRRTConnect') if kind == 'whole_body'
                            else 'PrepareVehicleTrajectory'),
                        event='solver_output', status='failed', reason=message,
                        diagnostics=dict(last_progress)), allow_nan=False, separators=(',', ':'))
                self.node.get_logger().debug(record)
                self.node.get_logger().warning(failure_summary(record))
            except Exception:
                # Observational failures must not strand the result or its
                # shared calculation slot, including during ROS teardown.
                pass
        def interrupted():
            return (handle.is_cancel_requested or not handle.is_active
                    or self._closing.is_set()
                    or self.node.scene_participant.held
                    or request.scene_revision != self.revision()
                    or monotonic() >= deadline)
        def progress(value):
            last_progress.clear()
            last_progress.update(value if isinstance(value, dict) else {'stage': str(value)})
            if not interrupted():
                feedback = action_type.Feedback()
                feedback.stage = str(value.get('stage', value) if isinstance(value, dict) else value)
                handle.publish_feedback(feedback)
        def run():
            result = action_type.Result()
            try:
                with self.node._scene_execution_lock:
                    if interrupted():
                        raise ValueError('Calculation cancelled, expired or scene changed')
                    payload = json.loads(request.request_json)
                    if kind == 'endpoint':
                        output = self.engine.solve_endpoint(request.solver_name, payload, deadline, interrupted)
                    elif kind == 'vehicle':
                        output = self.engine.prepare_vehicle(payload, deadline, interrupted)
                    else:
                        output = self.engine.plan_whole_body(payload, deadline, progress, interrupted)
                    if interrupted():
                        raise ValueError('Calculation cancelled, expired or scene changed; result discarded')
                    setattr(result, result_field, json.dumps(output, allow_nan=False, separators=(',', ':')))
                    result.success = True
            except Exception as error:
                result.message = str(error) or type(error).__name__
                log_failure(result.message)
            completion.set_result(result)
        try:
            self.node._planning_pool.submit(run)
        except RuntimeError as error:
            result = action_type.Result()
            result.message = f'Calculation executor unavailable: {error}'
            log_failure(result.message)
            completion.set_result(result)
        try:
            result = await completion
            if interrupted():
                result.success = False
                setattr(result, result_field, '')
                if not result.message:
                    result.message = 'Calculation cancelled, expired or scene changed; result discarded'
                log_failure(result.message)
            if handle.is_active:
                if handle.is_cancel_requested:
                    handle.canceled()
                elif result.success:
                    handle.succeed()
                else:
                    handle.abort()
            return result
        finally:
            self.admission.release(handle)

    def stop(self):
        self._closing.set()

    def close(self):
        self.stop()
        for server in self.servers:
            server.destroy()
