"""Request-scoped task solver logs; no control-loop sampling or solver policy."""
import json
import math
import uuid
from enum import Enum

import numpy as np
from rclpy.logging import LoggingSeverity


def failure_summary(message):
    """Keep transported solver evidence out of normal terminal messages."""
    if message.startswith('[task_solver] '):
        try:
            record = json.loads(message.removeprefix('[task_solver] '))
            reason = record.get('reason') or record.get('status', 'Calculation failed')
            request_id = record.get('request_id')
            message = f'{reason} (request {request_id})' if request_id else str(reason)
        except (ValueError, TypeError, AttributeError):
            message = 'Calculation failed; see DEBUG diagnostics'
    return ' '.join(str(message).split())[:500]


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # Preserve invalid inputs without emitting invalid JSON.
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class TaskSolverDiagnostics:
    def __init__(self, robot, solver):
        self.logger = robot.node.get_logger()
        self.robot = robot.prefix
        self.solver = solver
        self.request_id = f'{self.robot}{uuid.uuid4().hex[:10]}'

    def emit(self, event, *, warning=False, **data):
        record = dict(schema='simlab.task_solver.v1', request_id=self.request_id,
                      robot=self.robot, solver=self.solver, event=event, **data)
        if self.logger.is_enabled_for(LoggingSeverity.DEBUG):
            message = '[task_solver] '+json.dumps(_json_value(record), allow_nan=False, separators=(',', ':'))
            self.logger.debug(message)
        if warning:
            reason = failure_summary(str(data.get('reason', data.get('status', event))))
            self.logger.warning(f'[{self.request_id}] {self.solver} {event}: {reason}')
        elif event == 'accepted':
            duration = data.get('duration_sec')
            timing = f'; duration={duration:.2f}s' if duration is not None else ''
            self.logger.info(f'[{self.request_id}] {self.solver} accepted{timing}')


def trajectory_summary(sampler):
    """Bound log size while identifying the actual stored path knots."""
    count = len(sampler.configurations)
    indices = np.unique(np.linspace(0, count-1, min(count, 16), dtype=int))
    region = getattr(sampler, 'position_constraint', None)
    return dict(representation_type=sampler.representation_type,
                orientation_modes=getattr(sampler, 'orientation_modes', None),
                tool_position_constraint=None if region is None else dict(region),
                duration_sec=sampler.duration, knot_count=count,
                knot_indices=indices, knots_truncated=count > len(indices),
                # Each row: world XYZ, quaternion WXYZ, arm joints e/d/c/b.
                configurations_world_xyz_quat_wxyz_arm=sampler.configurations[indices])
