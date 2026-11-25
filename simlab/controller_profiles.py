"""YAML controller defaults, loaded once; independent copies for each controller."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import copy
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


def profile_name(prefix):
    return 'real' if 'real' in str(prefix) else 'sim'


def select_controller_defaults(prefix=''):
    data = _defaults()
    name = profile_name(prefix)
    profile = data['profiles'][name]
    return tuple(SimpleNamespace(profile_name=name, **{
        key: np.asarray(value, dtype=float).copy() if isinstance(value, list) else value
        for key, value in (data['common'][part] | profile.get(part, {})).items()
    }) for part in ('arm', 'vehicle'))


def controller_defaults(controller, prefix):
    return copy.deepcopy(_defaults()['profiles'][profile_name(prefix)]['controllers'][controller])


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
