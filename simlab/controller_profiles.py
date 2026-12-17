"""Cached controller defaults and generated arm model; independent controller copies."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import json
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


@lru_cache(maxsize=1)
def _defaults():
    path = Path(get_package_share_directory('simlab')) / 'controller_profiles/defaults.yaml'
    data = yaml.safe_load(path.read_text())
    if data['schema_version'] != 1:
        raise ValueError('Unsupported controller defaults schema')
    return data


@lru_cache(maxsize=2)
def _arm_model(resource_directory=None):
    """Generated Floating-KinDyn configuration; no controller-profile overrides."""
    directory = Path(resource_directory or get_package_share_directory('simlab')) / 'model_functions/arm'
    data = json.loads((directory / 'workspace.json').read_text())
    if data.get('schema_version') != 1 or data.get('frame') != 'vehicle_base':
        raise ValueError('Unsupported arm workspace model schema/frame; regenerate the export')
    for key in ('base_pose', 'tip_offset'):
        value = np.asarray(data[key], dtype=float)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError(f'Invalid arm model {key}')
    limits = np.asarray(data['joint_limits'], dtype=float)
    if (limits.shape != (4, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError('Invalid arm workspace joint limits')
    tolerance = float(data['tolerance_m'])
    if not np.isfinite(tolerance) or tolerance < 0.:
        raise ValueError('Invalid workspace sampling tolerance')
    if hashlib.sha256((directory / 'workspace.npy').read_bytes()).hexdigest() != data['points_sha256']:
        raise ValueError('Arm workspace points/configuration mismatch; regenerate and install together')
    return data


def arm_model_configuration(resource_directory=None):
    """Return an independent copy of the source-generated workspace model."""
    return copy.deepcopy(_arm_model() if resource_directory is None else _arm_model(str(resource_directory)))


def profile_name(prefix):
    return 'real' if 'real' in str(prefix) else 'sim'


def select_controller_defaults(prefix=''):
    data = _defaults()
    name = profile_name(prefix)
    profile = data['profiles'][name]
    model = _arm_model()
    parts = []
    for part in ('arm', 'vehicle'):
        values = data['common'][part] | profile.get(part, {})
        if part == 'arm':
            if {'base_T0_new', 'tipOffset', 'sim_p'} & values.keys():
                raise ValueError('Arm geometry belongs to the generated model, not controller defaults')
            coefficients = np.asarray(values['model_coefficients'], dtype=float)
            if coefficients.shape != (63,) or not np.isfinite(coefficients).all():
                raise ValueError('Expected 63 finite arm dynamics coefficients')
            values = {key: value for key, value in values.items() if key != 'model_coefficients'}
            values = values | dict(base_T0_new=model['base_pose'], tipOffset=model['tip_offset'],
                                   sim_p=np.r_[coefficients, model['base_pose'], np.zeros(6)])
        parts.append(SimpleNamespace(profile_name=name, **{
            key: np.asarray(value, dtype=float).copy() if isinstance(value, list) else value
            for key, value in values.items()}))
    return tuple(parts)


def controller_defaults(controller, prefix, *, execution_options=True):
    values = copy.deepcopy(_defaults()['profiles'][profile_name(prefix)]['controllers'][controller])
    if execution_options and controller.startswith('Ours'):
        # Opt-in execution/effort tuning. Historical profiles retain exactly
        # their old command law with zero slew limits and power penalty.
        values.setdefault('vehicle_slew_rate', [0.] * 6)
        values.setdefault('arm_slew_rate', [0.] * 4)
        values.setdefault('power_penalty', 0.)
        values.setdefault('reference_acceleration_feedforward', 0.)
        values.setdefault('damping_correction_scale', 1.)
        values.setdefault('sum_decrease', 0.)
        values.setdefault('weighted_selection', 0.)
        values.setdefault('relaxation_weight', 1.)
    return values


def read_profile(path, controller):
    data = yaml.safe_load(Path(path).expanduser().read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        raise ValueError('Expected controller profile schema version 1')
    if data.get('controller') != controller or not isinstance(data.get('parameters'), dict):
        raise ValueError(f'Expected a {controller} parameter profile')
    return data['parameters']


def write_profile(path, controller, parameters):
    Path(path).expanduser().write_text(yaml.safe_dump(dict(
        schema_version=1, controller=controller, parameters=parameters), sort_keys=False))


ARM_DEFAULTS, VEHICLE_DEFAULTS = select_controller_defaults()
