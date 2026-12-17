"""Data-only planning transport shared by clients and the calculation owner."""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
import json

import numpy as np
from simlab.motion_planning.kinematics.inverse.base import IKResult, IKStatus


def json_data(value):
    """Convert declared data, rejecting callables, nonfinite values and invalid keys."""
    if is_dataclass(value) and not isinstance(value, type):
        return json_data(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return json_data(value.tolist())
    if isinstance(value, np.generic):
        return json_data(value.item())
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('Planning payload keys must be strings')
        return {key: json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        sequence = sorted(value) if isinstance(value, (set, frozenset)) else value
        return [json_data(item) for item in sequence]
    if value is None or isinstance(value, (str, bool, int, float)):
        json.dumps(value, allow_nan=False)
        return value
    raise TypeError(f'Unsupported planning payload value: {type(value).__name__}')


def endpoint_result(payload):
    return IKResult(status=IKStatus(payload['status']),
        joints=None if payload.get('joints') is None else tuple(payload['joints']),
        vehicle_pose=None if payload.get('vehicle_pose') is None else tuple(payload['vehicle_pose']),
        message=payload.get('message', ''), guarantees=frozenset(payload.get('guarantees', ())),
        diagnostics=payload.get('diagnostics', {}))
