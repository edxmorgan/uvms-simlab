"""Launch-owned, ROS-independent preparation using the canonical source solvers.

One serialized owner supplies the prepared FCL world. Requests own all measured
state and collision transforms; compiled results contain data, never callables.
The same methods are used by ROS action adapters and offline replay.
"""
from dataclasses import MISSING, asdict, fields, replace
from pathlib import Path
from time import monotonic
import copy
import json

import numpy as np

from simlab.motion_planning.kinematics.inverse import DEFAULT_IK_CLASSES, IKCapability
from simlab.motion_planning.kinematics.inverse.base import WholeBodyIKRequest
from simlab.motion_planning.whole_body import WholeBodyPlanningRequest
from simlab.motion_planning.whole_body_model import (
    WholeBodySourceAssets, WholeBodyModel, WholeBodyCollisionScene, task_path_samples)
from simlab.motion_planning.planners.whole_body import WHOLE_BODY_PLANNERS
from simlab.motion_planning.trajectory_generators.vehicle_reference import calculate_vehicle_reference
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload


from simlab.planning_protocol import json_data


def _check(deadline, termination_requested):
    if termination_requested is not None and termination_requested():
        raise ValueError('Motion preparation cancelled')
    if not np.isfinite(deadline) or monotonic() >= deadline:
        raise ValueError('Motion preparation deadline exceeded')


def _fields(payload, required, optional=()):
    if not isinstance(payload, dict) or set(payload)-set(required)-set(optional) or set(required)-set(payload):
        raise ValueError('Invalid motion preparation payload fields')
    return json_data(payload)


class PlanningEngine:
    """Prepared resources owned by the launched planner's serial execution lane."""
    def __init__(self, resource_directory, description, world):
        self.resource_directory = str(Path(resource_directory).resolve())
        self.solvers = {cls.registry_name: cls(self.resource_directory)
                        for cls in DEFAULT_IK_CLASSES if cls.capability is IKCapability.WHOLE_BODY_POSE}
        if not self.solvers:
            raise ValueError('No registered whole-body pose IK solver')
        self.replace_scene(description, world)

    def replace_scene(self, description, world):
        # Construct first: a load/parse error must leave the old prepared scene intact.
        assets = WholeBodySourceAssets.load(self.resource_directory, description,
            exports=getattr(self, 'assets', None))
        self.description, self.world, self.assets = description, world, assets

    def solve_endpoint(self, solver_name, requestdict, deadline, termination_requested=None):
        _check(deadline, termination_requested)
        names = {field.name for field in fields(WholeBodyIKRequest)}
        mandatory = {field.name for field in fields(WholeBodyIKRequest)
                     if field.default is MISSING and field.default_factory is MISSING}
        payload = _fields(requestdict, mandatory, names-mandatory)
        if solver_name not in self.solvers:
            raise ValueError(f'Unknown whole-body pose solver: {solver_name}')
        solver = self.solvers[solver_name]
        budget = getattr(solver, 'time_budget', None)
        try:
            if budget is not None:
                solver.time_budget = min(budget, deadline-monotonic())
            result = solver.solve_request(WholeBodyIKRequest(**payload))
        finally:
            if budget is not None:
                solver.time_budget = budget
        _check(deadline, termination_requested)
        return json_data(asdict(result))

    def prepare_vehicle(self, payload, deadline, termination_requested=None):
        _check(deadline, termination_requested)
        payload = _fields(payload, ('settings', 'configurations', 'heading_mode', 'angular_limits',
                                    'horizontal_resolution_m'),
                          ('motion_weights', 'heading_preference_weight'))
        result = calculate_vehicle_reference(**payload,
            check_budget=lambda: _check(deadline, termination_requested))
        _check(deadline, termination_requested)
        return json_data(result)

    def plan_whole_body(self, payload, deadline, progress=None, termination_requested=None):
        from bringup.collision_geometry import collision_geometry
        _check(deadline, termination_requested)
        payload = _fields(payload, ('request', 'environment', 'obstacles', 'auxiliary'),
                          ('diagnostic_id', 'planner'))
        planner_name = payload.get('planner', 'WholeBodyRRTConnect')
        if planner_name not in WHOLE_BODY_PLANNERS:
            raise ValueError(f'Unknown whole-body planner: {planner_name}')
        started = monotonic()
        report = progress or (lambda status: None)
        report({'stage': 'model preparation', 'elapsed_seconds': 0.})
        request = WholeBodyPlanningRequest.from_payload(payload['request'])
        model = WholeBodyModel(self.resource_directory, request, self.description,
            fixed_joint_positions={}, fixed_link_transforms=payload['auxiliary'], assets=self.assets,
            endpoint_ik=self.solvers['whole_body_endpoint'])
        world = copy.copy(self.world)
        # Captured stationary obstacle records below are the request snapshot.
        # The server's live dynamic proxies belong to its navigation queries.
        world.bodies_dynamic = []
        # The collision scene constructs mutable request objects once. Geometry
        # and logical bodies stay launch-owned; captured poses travel as data.
        world.bodies_env = list(self.world.bodies_env)
        for record in payload['obstacles']:
            geometry, radius = collision_geometry(record['kind'], record['dimensions'], record['resource'], record['scale'])
            world.bodies_env.append(dict(geom=geometry,
                captured_transform=(record['rotation'], record['xyz']),
                local_bounds=np.array([[-radius]*3, [radius]*3])))
        report({'stage': 'collision scene preparation', 'elapsed_seconds': monotonic()-started})
        _check(deadline, termination_requested)
        scene = WholeBodyCollisionScene(model, world, request.scene_revision,
                                       environment_transforms=payload['environment'])
        remaining = deadline-monotonic()-.05
        if remaining <= 0:
            raise ValueError('Whole-body model/scene preparation exceeded the deadline')
        result = WHOLE_BODY_PLANNERS[planner_name](model, scene).plan_whole_body(
            replace(request, time_limit=remaining), progress=report,
            termination_requested=termination_requested)
        if not result.is_success:
            raise ValueError('[task_solver] '+json.dumps(dict(schema='simlab.task_solver.v1',
                request_id=payload.get('diagnostic_id'), robot=request.robot_prefix,
                solver=planner_name, event='solver_output', status='failed',
                reason=result.message, diagnostics=result.metadata), allow_nan=False, separators=(',', ':')))
        _check(deadline, termination_requested)
        report({'stage': 'result serialization', 'elapsed_seconds': monotonic()-started})
        result_payload = json_data(result.as_whole_body_payload())
        _check(deadline, termination_requested)
        # Preview is optional. Reserve the final delivery check and transport
        # preparation before spending remaining time on observer samples.
        class PreviewBudgetExceeded(Exception):
            pass

        def preview_budget():
            _check(deadline, termination_requested)
            if monotonic() >= deadline-.02:
                raise PreviewBudgetExceeded()

        try:
            preview_budget()
            report({'stage': 'display preparation', 'elapsed_seconds': monotonic()-started})
            sampler = trajectory_from_payload(result.trajectory_representation, self.resource_directory)
            vehicle_path, tool_path = task_path_samples(sampler, model.fk, model.mount, model.tip,
                                                       check_budget=preview_budget)
            preview_budget()
            result_payload['display_paths'] = dict(vehicle=vehicle_path.tolist(), tool=tool_path.tolist())
        except PreviewBudgetExceeded:
            result_payload['metadata']['preview_status'] = 'budget_exhausted'
        _check(deadline, termination_requested)
        result_payload['metadata']['total_preparation_seconds'] = monotonic()-started
        return result_payload
