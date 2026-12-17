"""Whole-body geometric and executable-edge planning with shared admission.

Model and scene owners supply endpoint configurations, source FK, full-link
collision queries and actuator feasibility. No controller law is implemented
here. Every successful result includes the exact validated timed evaluator.
"""
import heapq
from collections import deque
from itertools import count
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
from ompl import base as ob, geometric as og, util as ou

from simlab.motion_planning.planners.base import PlannerTemplate
from simlab.motion_planning.planners.candidate_roadmap import CandidateRoadmap
from simlab.motion_planning.result import MotionPlanResult, MotionPlanKind
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.motion_planning.whole_body import vehicle_tilt
from simlab.motion_planning.kinematics.inverse.base import horizontal_heading
from simlab.motion_planning.heading import rank_heading_connections
from simlab.motion_planning.motion_cost import trajectory_cost, endpoint_cost_lower_bound
from simlab.motion_planning.motion_validation import (
    interpolate_configuration as interpolate_configuration,
    edge_within_tilt as edge_within_tilt, validate_swept_edge, validate_sampled_edge,
    SAMPLED_TRANSLATION_RESOLUTION_M, SAMPLED_ANGULAR_RESOLUTION_RAD)


__all__ = ['WholeBodyRrtConnectPlanner', 'WHOLE_BODY_PLANNERS',
           'interpolate_configuration', 'edge_within_tilt']


class _WholeBodyPlanner(PlannerTemplate):
    native_search_algorithm = 'RRTConnect'
    supports_whole_body = True
    visible = False  # Separate whole-body entry point; never put in PlanVehicle menus.

    def __init__(self, model, scene, *, validation_dt=.02):
        self.model, self.scene = model, scene
        if not np.isfinite(validation_dt) or validation_dt <= 0:
            raise ValueError('Validation interval must be positive')
        self.validation_dt = float(validation_dt)

    def plan_vehicle(self, **kwargs):
        return MotionPlanResult(False, message='Use the whole-body planning interface')

    def plan_whole_body(self, request, *, termination_requested=None, progress=None):
        started = monotonic()
        deadline = started+request.time_limit
        cancelled = termination_requested or (lambda: False)
        checks = 0
        sample_count = 0
        roadmap = None
        graph_search_used = False
        shortcut_deadline_reached = False
        optional_deadline = None
        timing_refinement = {}

        class OptionalWorkExpired(Exception):
            pass

        class DeadlineExceeded(ValueError):
            pass
        stage, phase_started, phase_seconds = 'request validation', started, {}
        timing_attempts = []
        admission_unknowns = []
        preparation = dict(endpoint_expansions=0,source_timing_certifications=0,peak_connection_candidates=0)
        initial_queries = getattr(self.scene, 'query_counts', {})
        initial_queries = dict(initial_queries) if isinstance(initial_queries, dict) else {}

        def query_counts():
            current = getattr(self.scene, 'query_counts', {})
            return ({name: int(value)-int(initial_queries.get(name, 0))
                     for name, value in current.items()} if isinstance(current, dict) else {})

        def enter(name, **details):
            nonlocal stage, phase_started
            now = monotonic()
            phase_seconds[stage] = phase_seconds.get(stage, 0.) + now-phase_started
            stage, phase_started = name, now
            if progress is not None:
                progress(dict(stage=name, elapsed_seconds=now-started,
                              collision_checks=checks, dynamics_samples=sample_count, **details))

        def check_budget():
            if cancelled():
                raise ValueError('Whole-body planning cancelled')
            if optional_deadline is not None and monotonic() >= optional_deadline:
                raise OptionalWorkExpired()
            if monotonic() >= deadline:
                raise DeadlineExceeded(f'Whole-body planning deadline exceeded during {stage} '
                                 f'(collision_checks={checks}, dynamics_samples={sample_count})')

        try:
            enter('request validation')
            self.model.validate_request(request)
            self.scene.validate_request(request)
            if getattr(self.scene, 'time_dependent', True):
                raise ValueError('Executable-edge planning requires a captured stationary collision scene')
            check_budget()
            moving = np.r_[request.start.body_velocity, request.start.body_acceleration,
                            request.start.arm_velocity, request.start.arm_acceleration]
            if np.max(np.abs(moving)) > 1e-6:
                raise ValueError('Whole-body rest-to-rest planning requires a settled start')
            bounds = request.limits.position_bounds
            start = np.r_[request.start.vehicle_pose, request.start.arm_position]
            constraint = getattr(request, 'tool_position_constraint', None)
            constrained = constraint is not None
            collision_validator = (validate_sampled_edge if request.collision_validation == 'sampled'
                                   else validate_swept_edge)
            if constrained:
                from simlab.motion_planning.trajectory_generators.task_curve import (
                    TaskCurveTrajectory, source_configuration)
                start_tool = np.asarray(self.model.tool_pose(start), float)
                if not constraint.contains(start_tool[:3]):
                    raise ValueError('Measured start tool position is outside the required path region')
                if not constraint.contains(request.goal_tool_pose[:3]):
                    raise ValueError('Goal tool position is outside the required path region')
                task_start = np.r_[start_tool, start[7:]]
            start_tilt = vehicle_tilt(start[3:7])
            # Only the captured tracking deviation can exceed the operating
            # cone; never allow a larger excursion while connecting inward.
            captured_tilt_limit = max(request.limits.max_vehicle_tilt, start_tilt)

            def valid(q, t=0.):
                nonlocal checks
                check_budget()
                checks += 1
                position = np.r_[q[:3], q[7:]]
                return (np.isfinite(q).all()
                        and np.all(position >= bounds[:, 0]) and np.all(position <= bounds[:, 1])
                        and vehicle_tilt(q[3:7]) <= captured_tilt_limit+1e-9
                        and (not constrained or constraint.contains(self.model.tool_pose(q)[:3]))
                        and self.scene.is_valid(q, t))

            def edge_valid(a, b):
                edge_tilt = max(request.limits.reference_vehicle_tilt, vehicle_tilt(a[3:7]))
                return collision_validator(self.model, self.scene, a, b, check_budget,
                    state_valid=valid, max_vehicle_tilt=edge_tilt, position_bounds=bounds)

            def heading_variants(a, b, *, evaluations=12):
                return rank_heading_connections(a, b, request.heading_mode,
                    horizontal_resolution_m=request.position_tolerance,
                    evaluate=lambda path: WholeBodyTrajectory.from_path(path, request.limits),
                    score=cost_for, check_budget=check_budget, max_evaluations=evaluations)

            def task_curve(rows, orientation_mode='tool'):
                values = np.asarray(rows, float)
                if any(not constraint.contains(row[:3]) for row in values):
                    raise ValueError('Task curve node leaves the required tool-position region')
                return TaskCurveTrajectory.from_task_path(values, self.model.assets,
                    durations=np.ones(len(values)-1),position_constraint=constraint,
                    orientation_mode=orientation_mode)

            def task_modes(rows):
                # With a fixed local arm transform, right multiplication maps
                # the tool geodesic to the same body geodesic. These two labels
                # describe one identical primitive and need only one preparation.
                rows = np.asarray(rows)
                fixed_arm = np.array_equal(rows[0,7:],rows[-1,7:])
                cut_locus = abs(np.dot(rows[0,3:7],rows[-1,3:7])) <= 1e-12
                return ('tool',) if fixed_arm and not cut_locus else ('tool','vehicle')

            def path_valid(proposed, trajectory=None):
                if not constrained:
                    return all(edge_valid(first, second)
                               for first, second in zip(proposed[:-1], proposed[1:]))
                curve = trajectory if trajectory is not None else task_curve(proposed)
                return all(collision_validator(self.model, self.scene,
                    curve.configurations[index], curve.configurations[index+1], check_budget,
                    curve=curve, segment_index=index, state_valid=valid,
                    max_vehicle_tilt=max(request.limits.reference_vehicle_tilt,
                                        vehicle_tilt(curve.configurations[index,3:7])),
                    position_bounds=bounds, position_constraint=constraint)
                    for index in range(len(curve.task_nodes)-1))

            class CandidateRejected(ValueError):
                pass

            class AdmissionUnknown(ValueError):
                pass

            class TimingRejected(CandidateRejected):
                def __init__(self, trajectory):
                    super().__init__('No actuator-feasible timing at current duration')
                    self.trajectory = trajectory

            effort_witnesses = {}
            admission_jobs = {}
            admission_records = {}
            admission_outcomes = {}

            def admission_steps(trajectory, *, attempt=0, candidate=None, cost=None):
                nonlocal sample_count
                check_budget()
                enter('actuator feasibility validation', attempt=attempt, duration=trajectory.duration,
                      candidate=candidate)
                record = dict(candidate=candidate, attempt=attempt, duration_sec=trajectory.duration,
                              dynamics_samples=0, screening_samples=0, status='checking',
                              cost=(cost or cost_for(trajectory)).as_payload())
                admission_records[id(trajectory)] = len(timing_attempts)
                timing_attempts.append(record)
                grid_count = max(2, int(np.ceil(trajectory.duration/self.validation_dt))+1)
                if grid_count > 10000:
                    record.update(status='unknown', reason='Whole-body validation sample capacity exceeded')
                    raise AdmissionUnknown(record['reason'])
                times = np.unique(np.r_[trajectory.times,
                    np.linspace(0., trajectory.duration, grid_count)])
                if len(times) > 10000:
                    record.update(status='unknown', reason='Whole-body validation sample capacity exceeded')
                    raise AdmissionUnknown(record['reason'])
                # Geometry was checked in the request's collision mode.
                # Physical admission samples that same timed primitive only.
                batch = getattr(self.model, 'effort_feasible_many', None)
                batch_size = getattr(self.model, 'effort_batch_size', 1) if callable(batch) else 1
                # Necessary-condition screening rejects a duration cheaply; it
                # never admits one. Recheck actual failing phases on retimings
                # of this exact geometry, without assuming effort is monotone
                # in duration. Every surviving duration still receives the
                # original complete time grid and derivative checks below.
                geometry = path_key(getattr(trajectory, 'task_nodes', trajectory.configurations), trajectory)
                witnesses = effort_witnesses.setdefault(geometry, set())
                phases = witnesses | {(index, phase) for index in range(len(trajectory.durations))
                                      for phase in (.25, .5, .75)}
                screen_times = np.unique([np.clip(trajectory.times[index]+phase*trajectory.durations[index],
                                                 trajectory.times[index], trajectory.times[index+1])
                                          for index, phase in sorted(phases)])
                blocks = [(True, screen_times[first:first+batch_size])
                          for first in range(0, len(screen_times), batch_size)]
                blocks.extend((False, times[first:first+batch_size])
                              for first in range(0, len(times), batch_size))
                for screening, block_times in blocks:
                    check_budget()
                    sample_many = getattr(trajectory, 'sample_many', None)
                    references = (sample_many(block_times) if callable(sample_many)
                                  else [trajectory.sample(t) for t in block_times])
                    check_budget()
                    if len(references) != len(block_times):
                        raise ValueError('Trajectory returned invalid reference sample batch')
                    for reference in references:
                        rates = np.r_[reference.body_velocity, reference.arm_velocity]
                        accelerations = np.r_[reference.body_acceleration, reference.arm_acceleration]
                        if (np.any(np.abs(rates) > request.limits.velocity_limits*(1.+1e-8))
                                or np.any(np.abs(accelerations) > request.limits.acceleration_limits*(1.+1e-8))):
                            raise CandidateRejected('Timed trajectory exceeds derivative limits')
                    feasible = (np.asarray(batch(references, request.limits)) if callable(batch)
                                else np.array([self.model.effort_feasible(references[0], request.limits)]))
                    if feasible.shape != (len(references),) or feasible.dtype != np.dtype(bool):
                        raise ValueError('Model returned invalid actuator feasibility batch')
                    sample_count += len(references)
                    record['dynamics_samples'] += len(references)
                    if screening:
                        record['screening_samples'] += len(references)
                    check_budget()
                    failed = np.flatnonzero(~feasible)
                    if len(failed):
                        failed_time = float(block_times[failed[0]])
                        index = int(np.clip(np.searchsorted(trajectory.times, failed_time, side='right')-1,
                                            0, len(trajectory.durations)-1))
                        phase = float(np.clip((failed_time-trajectory.times[index])/trajectory.durations[index], 0., 1.))
                        record.update(status='infeasible', failed_time_sec=failed_time,
                                      failed_segment=index, failed_segment_phase=phase,
                                      failure_check='screening' if screening else 'full_grid')
                        diagnose = getattr(self.model, 'effort_failure', None)
                        if callable(diagnose):
                            record['actuator_failure'] = diagnose(references[failed[0]], request.limits)
                            check_budget()
                            violations = record['actuator_failure'].get('timed_violations', ())
                            if any(isinstance(item, dict) and item.get('finite') is False for item in violations):
                                record.update(status='unknown', reason='Nonfinite nominal effort evaluation')
                                raise AdmissionUnknown(record['reason'])
                        witnesses.add((index, phase))
                        raise TimingRejected(trajectory)
                    yield None
                record['status'] = 'feasible'
                return trajectory

            def admit_path(trajectory, *, attempt=0, candidate=None, cost=None, max_blocks=None):
                enter('actuator feasibility validation', attempt=attempt, duration=trajectory.duration,
                      candidate=candidate)
                key = id(trajectory)
                if key in admission_outcomes:
                    outcome = admission_outcomes[key]
                    if isinstance(outcome, (CandidateRejected, AdmissionUnknown)):
                        raise outcome
                    return outcome
                if key not in admission_jobs:
                    admission_jobs[key] = (trajectory, admission_steps(trajectory, attempt=attempt,
                                                                       candidate=candidate, cost=cost))
                job = admission_jobs[key][1]
                serviced = 0
                while max_blocks is None or serviced < max_blocks:
                    check_budget()
                    try:
                        next(job)
                    except StopIteration as completed:
                        admission_outcomes[key] = completed.value
                        return completed.value
                    except (CandidateRejected, AdmissionUnknown) as error:
                        admission_outcomes[key] = error
                        raise
                    serviced += 1
                return None

            serial = count()

            def cost_for(trajectory):
                return trajectory_cost(trajectory, request.limits, request.motion_weights,
                    heading_mode=request.heading_mode,
                    heading_preference_weight=getattr(request, 'heading_preference_weight', 1.))

            enter('start collision checking')
            if not valid(start):
                raise ValueError('Whole-body start is in collision or outside bounds')
            goals, endpoint_rejections = [], []
            enter('source endpoint optimization')
            self.model.endpoint_candidate_filter = valid
            for index, candidate in enumerate(self.model.goal_configurations(request)):
                enter('endpoint collision checking', candidate=index)
                check_budget()
                candidate = np.asarray(candidate, dtype=float)
                if candidate.shape != start.shape or not np.isfinite(candidate).all():
                    raise ValueError('Model returned an invalid endpoint configuration')
                if vehicle_tilt(candidate[3:7]) > request.limits.reference_vehicle_tilt+1e-8:
                    continue
                tool = np.asarray(self.model.tool_pose(candidate))
                error = (Rotation.from_quat(tool[[4, 5, 6, 3]]).inv()
                         * Rotation.from_quat(request.goal_tool_pose[[4, 5, 6, 3]])).magnitude()
                if (np.linalg.norm(tool[:3]-request.goal_tool_pose[:3]) > request.position_tolerance
                        or error > request.orientation_tolerance):
                    continue
                heading = horizontal_heading(request.vehicle_heading)
                if heading is not None:
                    forward = Rotation.from_quat(candidate[[4,5,6,3]]).as_matrix()[:2, 0]
                    dot = np.dot(heading, forward)
                    angle = np.arctan2(heading[0]*forward[1]-heading[1]*forward[0], dot)
                    if np.linalg.norm(forward) <= 1e-8 or dot <= 0 or abs(angle) > 1e-5:
                        continue
                if valid(candidate):
                    goals.append(candidate)
                else:
                    endpoint_rejections.append(dict(candidate=index, reason='endpoint collision or bounds'))
            if not goals:
                raise ValueError('No collision-free endpoint meets the tool-pose tolerances')
            path = trajectory = None
            selected_cost = None
            checked_paths = {}

            def path_key(proposed, trajectory=None):
                geometry = getattr(trajectory, '_geometry', trajectory)
                return (np.asarray(proposed).tobytes(), tuple(getattr(geometry, 'orientation_modes', ())),
                        getattr(geometry, 'source_signature', None),
                        np.asarray(getattr(geometry, 'controls', ())).tobytes())

            def task_key(a, b):
                # Native SO(3) copies can change quaternion sign. Canonicalize
                # only that representation, never round geometric coordinates.
                def canonical(row):
                    row = np.asarray(row, float).copy()
                    nonzero = np.flatnonzero(row[3:7])
                    if len(nonzero) and row[3+nonzero[0]] < 0:
                        row[3:7] *= -1
                    return row.tobytes()
                return canonical(a), canonical(b)

            executable_edges = {}

            def admitted_connection(first, last, *, candidate=None, cost_limit=None, geometry_only=False, retained=None, max_blocks=None, next_geometry=False):
                """Resolve one directed local family; retain the admitted evaluator.

                Geometry, timing and effort evidence stay distinct. Duration
                rejection retimes the same geometry before abandoning it. Only
                an exhausted family is an invalid graph edge; a cost-limited
                shortcut leaves unexamined work available to later graph calls.
                """
                key = task_key(first, last)
                if retained is not None:
                    key = (*key, path_key(retained[0], retained[1]))
                if key not in executable_edges:
                    pending = []
                    if retained is not None:
                        proposed, curve, geometric_cost, _ = retained
                        phase = 'certify' if constrained else 'admit'
                        heapq.heappush(pending, (geometric_cost.total, next(serial), phase,
                                                proposed, curve, geometric_cost, 0))
                    elif constrained:
                        proposed = np.array([first, last])
                        for mode in task_modes(proposed):
                            curve = task_curve(proposed, mode)
                            try:
                                geometric_cost = cost_for(curve)
                            except ValueError as error:
                                if 'no horizontal forward direction' not in str(error):
                                    raise
                                continue
                            lower = geometric_cost.retimed(curve.timing_lower_bound(
                                request.limits, check_budget=check_budget))
                            heapq.heappush(pending, (lower.total, next(serial), 'geometry',
                                proposed, curve, geometric_cost, 0))
                    else:
                        for item in heading_variants(first, last, evaluations=6):
                            heapq.heappush(pending, (item.cost.total, next(serial), 'geometry',
                                item.path, item.trajectory, item.cost, 0))
                    preparation['peak_connection_candidates'] = max(
                        preparation['peak_connection_candidates'], len(pending))
                    executable_edges[key] = dict(pending=pending, admitted=None, geometry_valid=False)
                record = executable_edges[key]
                if geometry_only and not next_geometry and record.get('geometric') is not None:
                    return record['geometric']
                if record['admitted'] is not None and not next_geometry:
                    return record['admitted']
                pending = record['pending']
                while pending:
                    check_budget()
                    if next_geometry:
                        geometries = [(item, index) for index, item in enumerate(pending)
                                      if item[2] == 'geometry']
                        if not geometries:
                            return None
                        item, index = min(geometries, key=lambda value: value[0][:2])
                        pending.pop(index)
                        heapq.heapify(pending)
                    else:
                        # Once geometry is valid, advance its physical admission
                        # before preparing more heading variants. Their geometric
                        # cost estimates cannot certify an executable incumbent.
                        ready = [(entry, index) for index, entry in enumerate(pending)
                                 if entry[2] != 'geometry'] if max_blocks is not None else []
                        if ready:
                            item, index = min(ready, key=lambda value: value[0][:2])
                            pending.pop(index)
                            heapq.heapify(pending)
                        else:
                            item = heapq.heappop(pending)
                    lower_cost, _, phase, proposed, timed, cost, attempt = item
                    if (cost_limit is not None and lower_cost >= cost_limit
                            and (phase != 'geometry' or record['geometry_valid'])
                            and not (max_blocks is not None and phase != 'geometry')):
                        heapq.heappush(pending,item)
                        return None
                    if phase == 'geometry':
                        enter('directed connection geometry validation', candidate=candidate)
                        geometry_key = path_key(proposed, timed)
                        if geometry_key not in checked_paths:
                            checked_paths[geometry_key] = path_valid(
                                proposed, timed if constrained else None)
                        if not checked_paths[geometry_key]:
                            continue
                        record['geometry_valid'] = True
                        phase = 'certify' if constrained else 'admit'
                        heapq.heappush(pending, (lower_cost, next(serial), phase,
                                                proposed, timed, cost, attempt))
                        record['geometric'] = (np.asarray(proposed).copy(), timed, cost, None)
                        if geometry_only:
                            return record['geometric']
                        continue
                    if phase == 'certify':
                        enter('trajectory timing certification', candidate=candidate)
                        preparation['source_timing_certifications'] += 1
                        timed = timed.timed(request.limits, check_budget=check_budget)
                        cost = cost.retimed(timed.duration)
                        heapq.heappush(pending, (cost.total, next(serial), 'admit',
                                                proposed, timed, cost, attempt))
                        continue
                    record['geometric'] = (np.asarray(proposed).copy(), timed, cost, None)
                    if geometry_only:
                        heapq.heappush(pending, item)
                        return record['geometric']
                    try:
                        admitted = admit_path(timed, attempt=attempt,
                                              candidate=candidate, cost=cost, max_blocks=max_blocks)
                    except AdmissionUnknown as error:
                        admission_unknowns.append(dict(candidate=candidate, attempt=attempt,
                            duration_sec=timed.duration, reason=str(error)))
                        if max_blocks is not None:
                            return None
                    except TimingRejected as error:
                        if attempt < 7:
                            slower = (timed.scaled(1.5) if constrained else
                                      WholeBodyTrajectory(proposed, timed.durations*1.5))
                            slower_cost = cost.retimed(slower.duration)
                            heapq.heappush(pending, (slower_cost.total, next(serial), 'admit',
                                proposed, slower, slower_cost, attempt+1))
                        endpoint_rejections.append(dict(candidate=candidate,
                            reason=str(error), attempt=attempt, duration_sec=timed.duration))
                        if max_blocks is not None:
                            return None
                    except CandidateRejected as error:
                        endpoint_rejections.append(dict(candidate=candidate, reason=str(error)))
                    else:
                        if admitted is None:
                            heapq.heappush(pending, item)
                            return None
                        record['admitted'] = (np.asarray(proposed).copy(), admitted, cost, admission_records[id(timed)])
                        return record['admitted']
                return None

            search_start, search_goals, search_bounds = start, goals, bounds
            state_valid, sampler = valid, None
            if constrained:
                search_start = task_start
                search_goals = [np.r_[self.model.tool_pose(goal), goal[7:]] for goal in goals]
                search_bounds = np.vstack((np.column_stack((constraint.center-constraint.radius,
                                                           constraint.center+constraint.radius)), bounds[3:]))
                state_valid = lambda row: (constraint.contains(row[:3])
                    and valid(source_configuration(row, self.model.assets)))
                sampler = self._task_sampler(self.model, request, source_configuration, check_budget)
            roadmap = CandidateRoadmap(lambda q: task_key(q, q)[0])
            for configuration in [search_start, *search_goals]:
                roadmap.vertices[roadmap.key(configuration)] = configuration.copy()

            def geometric_connection(first, last, *, expand=False):
                key = task_key(first, last)
                existing = executable_edges.get(key)
                saved = None if existing is None else dict(existing, pending=list(existing['pending']))
                try:
                    primitive = admitted_connection(first, last, geometry_only=True, next_geometry=expand)
                except OptionalWorkExpired:
                    if saved is None:
                        executable_edges.pop(key, None)
                    else:
                        executable_edges[key] = saved
                    raise
                if primitive is not None:
                    roadmap.add(first, last, primitive, primitive[2].total,
                                identity=path_key(primitive[0], primitive[1]))
                return primitive is not None

            direct_jobs = [(endpoint_cost_lower_bound(start, goal, request.limits,
                            request.motion_weights), next(serial), index)
                           for index, goal in enumerate(goals)]
            heapq.heapify(direct_jobs)
            expanded_goals = set()
            routes = deque()
            growth = deque()
            geometry_quanta = {}
            roadmap_start, roadmap_goals = search_start, list(search_goals)
            rng, rotation_rng = np.random.default_rng(0), ou.RNG()
            direct = None
            admitted = None
            explore = False
            seeded = False
            seed_quantum = .05
            services = 0
            while direct is None and admitted is None:
                check_budget()
                services += 1
                # One source effort block per candidate service. The persistent
                # generator keeps completed coverage while other jobs receive work.
                if direct_jobs:
                    ready_jobs = [(job, offset) for offset, job in enumerate(direct_jobs)
                                  if any(item[2] != 'geometry' for item in
                                         executable_edges.get(task_key(search_start, search_goals[job[2]]),
                                                              {}).get('pending', ()))]
                    if ready_jobs:
                        _, offset = min(ready_jobs, key=lambda pair: pair[0][:2])
                        _, _, index = direct_jobs.pop(offset)
                        heapq.heapify(direct_jobs)
                    else:
                        _, _, index = heapq.heappop(direct_jobs)
                    expanded_goals.add(index)
                    preparation['endpoint_expansions'] = len(expanded_goals)
                    direct = admitted_connection(search_start, search_goals[index],
                                                 candidate=index, max_blocks=1,
                                                 cost_limit=(np.nextafter(direct_jobs[0][0], np.inf)
                                                             if direct_jobs else None))
                    family = executable_edges[task_key(search_start, search_goals[index])]
                    if direct is not None:
                        break
                    if family['pending']:
                        heapq.heappush(direct_jobs, (family['pending'][0][0], next(serial), index))
                    explore |= not family['pending'] or any(
                        row['status'] == 'infeasible' for row in timing_attempts)
                else:
                    explore = True
                explore |= services >= 8
                if not explore:
                    continue
                if not seeded:
                    seeded = True
                    enter('geometric route seeding', goal_count=len(search_goals))
                    optional_deadline = min(deadline, monotonic()+seed_quantum)
                    try:
                        seed_path = self._search(search_start, search_goals, search_bounds,
                            state_valid, geometric_connection, optional_deadline, cancelled,
                            velocity_limits=request.limits.velocity_limits,
                            motion_weights=request.motion_weights,
                            max_vehicle_tilt=request.limits.reference_vehicle_tilt,
                            state_sampler=sampler, algorithm=self.native_search_algorithm)
                    except OptionalWorkExpired:
                        seeded = request.time_limit <= 2.
                        seed_quantum = min(.5, 2*seed_quantum)
                    except ValueError as error:
                        if not any(reason in str(error) for reason in (
                                'No exact whole-body path found', 'rotation sampling deadline exceeded')):
                            raise
                        seeded = request.time_limit <= 2.
                        seed_quantum = min(.5, 2*seed_quantum)
                    else:
                        optional_deadline = None
                        for first, last in zip(seed_path[:-1], seed_path[1:]):
                            geometric_connection(first, last)
                        roadmap_start = seed_path[0].copy()
                        roadmap_goals.append(seed_path[-1].copy())
                        primitives = tuple(admitted_connection(first, last, geometry_only=True)
                                           for first, last in zip(seed_path[:-1], seed_path[1:]))
                        if primitives:
                            routes.append(dict(path=seed_path, primitives=primitives, records=[], index=0))
                    finally:
                        optional_deadline = None
                route = roadmap.advance(roadmap_start, roadmap_goals)
                if route is not None and len(route) > 1:
                    routes.append(dict(path=np.asarray(route), primitives=roadmap.selected_primitives,
                                       records=[], index=0))
                if routes:
                    job = routes.popleft()
                    index = job['index']
                    first, last = job['path'][index:index+2]
                    primitive = job['primitives'][index]
                    result = admitted_connection(first, last, retained=primitive, max_blocks=1)
                    if result is not None:
                        job['records'].append(result)
                        job['index'] += 1
                        if job['index'] == len(job['primitives']):
                            graph_path, admitted = job['path'], job['records']
                            break
                        routes.append(job)
                    else:
                        key = (*task_key(first, last), path_key(primitive[0], primitive[1]))
                        if executable_edges[key]['pending']:
                            routes.append(job)
                        else:
                            # Retain geometric truth and request another branch.
                            growth.append((first, last, True))
                # One directed connection per turn interleaves topology with
                # timing. Prefix extraction also has its own bounded cursor.
                if services % 8:
                    continue
                if not growth:
                    if sampler is not None:
                        sample = sampler()
                    else:
                        sample = search_start.copy()
                        position = rng.uniform(search_bounds[:, 0], search_bounds[:, 1])
                        sample[:3], sample[7:] = position[:3], position[3:]
                        rotation = self._upright_rotation(rotation_rng, request.limits.reference_vehicle_tilt)
                        sample[3:7] = rotation.as_quat()[[3, 0, 1, 2]]
                    if state_valid(sample):
                        neighbors = sorted(roadmap.vertices.values(), key=lambda q:
                            np.linalg.norm(np.r_[q[:3]-sample[:3], q[7:]-sample[7:]]))[:8]
                        for neighbor in neighbors:
                            growth.extend(((neighbor, sample, False), (sample, neighbor, False)))
                if growth:
                    first, last, expand = growth.popleft()
                    geometry_key = (*task_key(first, last), expand)
                    quantum = geometry_quanta.get(geometry_key, .01)
                    optional_deadline = min(deadline, monotonic()+quantum)
                    try:
                        geometric_connection(first, last, expand=expand)
                    except OptionalWorkExpired:
                        geometry_quanta[geometry_key] = min(.1, 2*quantum)
                        growth.append((first, last, expand))
                    finally:
                        optional_deadline = None
            if direct is not None and direct_jobs:
                # Keep the first executable incumbent deliverable while allowing
                # cheaper endpoint proposals to compete within remaining time.
                optional_deadline = monotonic()+max(0., (deadline-monotonic())*.5)
                try:
                    while direct_jobs and direct_jobs[0][0] < direct[2].total:
                        check_budget()
                        _, _, other = heapq.heappop(direct_jobs)
                        expanded_goals.add(other)
                        preparation['endpoint_expansions'] = len(expanded_goals)
                        candidate = admitted_connection(search_start, search_goals[other],
                                                        candidate=other, max_blocks=1)
                        if candidate is not None and candidate[2].total < direct[2].total:
                            direct = candidate
                        family = executable_edges[task_key(search_start, search_goals[other])]
                        if candidate is None and family['pending']:
                            heapq.heappush(direct_jobs, (family['pending'][0][0], next(serial), other))
                except OptionalWorkExpired:
                    pass
                finally:
                    optional_deadline = None
            if direct is not None:
                _, trajectory, selected_cost, selected_attempt = direct
                issued_attempts = [selected_attempt]
            else:
                graph_search_used = True
                def assemble(records):
                    edges = [item[1] for item in records]
                    joined = (TaskCurveTrajectory.concatenate(edges) if constrained else
                              WholeBodyTrajectory.concatenate(edges))
                    return joined, cost_for(joined)

                trajectory, selected_cost = assemble(admitted)
                preparation['graph_edges_before_shortcut'] = len(admitted)
                preparation['shortcut_attempts'] = 0
                preparation['shortcuts_accepted'] = 0
                # Native vertices are search subdivisions, not mandatory stops.
                # Replace subchains only with the same source-owned, geometrically
                # certified and actuator-admitted connector used by graph search.
                index = 0
                while index < len(admitted)-1:
                    for last in range(len(admitted), index+1, -1):
                        try:
                            check_budget()
                            enter('graph shortcut validation', first=index, last=last)
                            replaced_cost = sum(item[2].total for item in admitted[index:last])
                            preparation['shortcut_attempts'] += 1
                            shortcut = admitted_connection(graph_path[index],graph_path[last],
                                                           cost_limit=replaced_cost)
                            if shortcut is None or shortcut[2].total >= replaced_cost:
                                continue
                            candidate_records = admitted[:index]+[shortcut]+admitted[last:]
                            candidate_trajectory, candidate_cost = assemble(candidate_records)
                            if candidate_cost.total >= selected_cost.total:
                                continue
                            admitted = candidate_records
                            graph_path = np.vstack((graph_path[:index+1],graph_path[last:]))
                            trajectory, selected_cost = candidate_trajectory, candidate_cost
                            preparation['shortcuts_accepted'] += 1
                            break
                        except DeadlineExceeded:
                            shortcut_deadline_reached = True
                            if timing_attempts and timing_attempts[-1]['status']=='checking':
                                timing_attempts[-1]['status'] = 'interrupted'
                            break
                    if shortcut_deadline_reached:
                        break
                    # The farthest improving shortcut was tried first. Continue
                    # from its retained endpoint; a failed attempt keeps the
                    # already admitted reference and all its evidence intact.
                    index += 1
                preparation['graph_edges_after_shortcut'] = len(admitted)
                issued_attempts = [item[3] for item in admitted]
            if constrained and graph_search_used and len(trajectory.durations) > 1:
                from simlab.motion_planning.trajectory_generators.nonlinear_timing import optimize_task_timing
                remaining = deadline-monotonic()
                if remaining > .1:
                    optional_deadline = monotonic()+min(.5, remaining*.5)
                    try:
                        from simlab.motion_planning.trajectory_generators.smooth_task_curve import smooth_task_route
                        resource_directory = getattr(self.model, 'resource_directory', None)
                        smooth = (smooth_task_route(trajectory, resource_directory)
                                  if resource_directory is not None else None)
                        if smooth is not None and path_valid(smooth.task_nodes, smooth):
                            smooth = smooth.timed(request.limits, check_budget=check_budget)
                            smooth_cost = cost_for(smooth)
                            if smooth_cost.total < selected_cost.total:
                                smooth = admit_path(smooth, candidate='smooth_path', cost=smooth_cost)
                                trajectory, selected_cost = smooth, smooth_cost
                                issued_attempts = [admission_records[id(smooth)]]
                        candidate, timing_refinement = optimize_task_timing(
                            trajectory, self.model, request.limits, check_budget)
                        if candidate is not None:
                            candidate_cost = cost_for(candidate)
                            if candidate_cost.total < selected_cost.total:
                                admitted_candidate = admit_path(candidate, candidate='whole_path',
                                                                cost=candidate_cost)
                                trajectory, selected_cost = admitted_candidate, candidate_cost
                                issued_attempts = [len(timing_attempts)-1]
                    except OptionalWorkExpired:
                        timing_refinement = dict(status='unknown', reason='optional work budget exhausted')
                        if timing_attempts and timing_attempts[-1]['status'] == 'checking':
                            timing_attempts[-1]['status'] = 'interrupted'
                    except AdmissionUnknown as error:
                        timing_refinement = dict(status='unknown', reason=str(error))
                    except CandidateRejected as error:
                        timing_refinement = dict(status='rejected', reason=str(error))
                    except ValueError as error:
                        if cancelled():
                            raise
                        timing_refinement = dict(status='unknown', reason=str(error))
                    finally:
                        optional_deadline = None
            path = trajectory.configurations
            preparation['admitted_directed_connections'] = sum(
                record['admitted'] is not None for record in executable_edges.values())


            if path is None:
                raise ValueError('No actuator-feasible timing found for the available endpoint paths')
            # Work admission has completed. The engine owns the delivery
            # deadline, including result construction and serialization reserve.
            if cancelled():
                raise ValueError('Whole-body planning cancelled')
            preparation['route_frontier_truncated'] = roadmap.incomplete
            preparation['route_ordering'] = 'hop count then geometric cost'
            enter('result construction')
            knots = [trajectory.sample(t) for t in trajectory.times]
            final_tool = np.asarray(self.model.tool_pose(path[-1]), float)
            endpoint_errors = dict(
                tool_pose_world_xyz_quat_wxyz=final_tool.tolist(),
                position_error_m=float(np.linalg.norm(final_tool[:3]-request.goal_tool_pose[:3])),
                orientation_error_rad=float((Rotation.from_quat(final_tool[[4,5,6,3]]).inv()
                    * Rotation.from_quat(request.goal_tool_pose[[4,5,6,3]])).magnitude()))
            endpoint_report = dict(getattr(self.model, 'endpoint_report', {}))
            selected = None
            for item in endpoint_report.get('candidates', []):
                q = np.asarray(item['configuration'])
                if (np.allclose(q[:3], path[-1,:3], atol=1e-6, rtol=0.)
                        and np.allclose(q[7:], path[-1,7:], atol=1e-6, rtol=0.)
                        and abs(np.dot(q[3:7],path[-1,3:7])) > 1-1e-10):
                    selected = item
                    break
            endpoint_report['preferred_candidate_id'] = endpoint_report.get('selected_candidate_id')
            endpoint_report['selected_candidate_id'] = selected['candidate_id'] if selected else None
            length = selected_cost.translation_length
            result = MotionPlanResult(True, kind=MotionPlanKind.TIMED_TRAJECTORY,
                frame_id=request.frame_id, joint_names=request.joint_names,
                time_from_start=trajectory.times, xyz=np.array([r.vehicle_pose[:3] for r in knots]),
                quat_wxyz=np.array([r.vehicle_pose[3:] for r in knots]),
                velocity=np.array([r.body_velocity for r in knots]),
                acceleration=np.array([r.body_acceleration for r in knots]),
                arm_position=np.array([r.arm_position for r in knots]),
                arm_velocity=np.array([r.arm_velocity for r in knots]),
                arm_acceleration=np.array([r.arm_acceleration for r in knots]),
                trajectory_representation=trajectory.as_payload(), geom_length=length,
                metadata=dict(model_revision=request.model_revision, scene_revision=request.scene_revision,
                    planner=self.registry_name, graph_search_used=graph_search_used,
                    search_algorithm=self.native_search_algorithm,
                    search_policy='cost-ranked direct families; directed geometry roadmap with timed route admission',
                    issued_timing_attempts=issued_attempts,
                    whole_path_timing=timing_refinement,
                    shortcut_deadline_reached=shortcut_deadline_reached,
                    endpoint_errors=endpoint_errors,
                    elapsed_seconds=monotonic()-started, collision_checks=checks,
                    collision_query_counts=query_counts(),
                    stage_seconds=phase_seconds,
                    dynamics_samples=sample_count, validation_dt=self.validation_dt,
                    timing_attempts=timing_attempts, admission_unknowns=admission_unknowns,
                    preparation=preparation,
                    motion_cost=selected_cost.as_payload(),
                    tool_position_constraint=(None if constraint is None else constraint.as_payload()),
                    collision_validation=request.collision_validation,
                    collision_sampling_resolution=(dict(translation_m=SAMPLED_TRANSLATION_RESOLUTION_M,
                        rotation_rad=SAMPLED_ANGULAR_RESOLUTION_RAD,
                        arm_joint_rad=SAMPLED_ANGULAR_RESOLUTION_RAD)
                        if request.collision_validation == 'sampled' else None),
                    validation=(('source-exact tool-position region; ' if constrained else '')
                                + ('sampled full-link collisions' if request.collision_validation == 'sampled'
                                   else 'swept-bound full-link clearance')
                                + ' and sampled nominal actuator feasibility'),
                    endpoint_ik=endpoint_report, selected_endpoint_candidate=selected,
                    endpoint_rejections=endpoint_rejections,
                    max_vehicle_tilt=request.limits.max_vehicle_tilt,
                    start_vehicle_tilt=start_tilt,
                    tilt_recovery=start_tilt > request.limits.max_vehicle_tilt+1e-9,
                    vehicle_tilt_tracking_margin=request.limits.vehicle_tilt_tracking_margin,
                    reference_vehicle_tilt=request.limits.reference_vehicle_tilt,
                    motion_weights=request.motion_weights.tolist(),
                    vehicle_heading=None if request.vehicle_heading is None else request.vehicle_heading.tolist(),
                    heading_mode=request.heading_mode,
                    heading_horizontal_resolution_m=request.position_tolerance,
                    objective='cost-ranked local primitives; executable graph path with validated cost-reducing shortcuts'),
                message='Whole-body trajectory validated against the captured scene and nominal model')
            result.as_whole_body_payload()
            # Work admission has completed. The engine owns the delivery
            # deadline, including result construction and serialization reserve.
            if cancelled():
                raise ValueError('Whole-body planning cancelled')
            return result
        except (ValueError, RuntimeError) as error:
            if roadmap is not None:
                preparation['route_frontier_truncated'] = roadmap.incomplete
            if timing_attempts and timing_attempts[-1]['status'] == 'checking':
                timing_attempts[-1]['status'] = 'interrupted'
            return MotionPlanResult(False, message=str(error),
                metadata=dict(elapsed_seconds=monotonic()-started, stage=stage,
                              collision_validation=request.collision_validation,
                              collision_checks=checks, collision_query_counts=query_counts(),
                              dynamics_samples=sample_count,
                              stage_seconds={**phase_seconds, stage: phase_seconds.get(stage, 0.)+monotonic()-phase_started},
                              timing_attempts=timing_attempts, admission_unknowns=admission_unknowns, preparation=preparation,
                              endpoint_ik=dict(getattr(self.model, 'endpoint_report', {}))))
        finally:
            self.model.endpoint_candidate_filter = None

    @staticmethod
    def _task_sampler(model, request, decode, check_budget):
        """Sample the task chart through the already-valid upright body cone.

        Independent tool rotation and arm sampling would almost always decode
        outside the small operating cone. Coupling their sample generation does
        not add a tool-orientation path constraint: the entire valid cone and
        arm interval retain support.
        """
        rng = ou.RNG()
        constraint = request.tool_position_constraint
        lower, upper = request.limits.position_bounds[3:].T
        rates = request.limits.velocity_limits

        def uniform_attitude():
            return _WholeBodyPlanner._upright_rotation(rng,
                request.limits.reference_vehicle_tilt)

        def normal(size):
            return np.array([rng.gaussian(0., 1.) for _ in range(size)])

        def sample(near=None, spread=None, gaussian=False):
            check_budget()
            if near is None:
                arm = np.array([rng.uniformReal(float(a), float(b)) for a, b in zip(lower, upper)])
                body_rotation = uniform_attitude()
                direction = normal(3)
                length = np.linalg.norm(direction)
                offset = np.zeros(3) if length == 0 else (direction/length
                    *constraint.radius*rng.uniformReal(0., 1.)**(1./3.))
                point = constraint.center+offset
            else:
                spread = float(spread)
                arm = np.clip(near[7:]+normal(len(lower))*rates[6:]*spread, lower, upper)
                body = decode(near, model.assets)
                original = Rotation.from_quat(body[[4, 5, 6, 3]])
                while True:
                    check_budget()
                    body_rotation = original*Rotation.from_rotvec(normal(3)*min(rates[3:6])*spread)
                    if vehicle_tilt(body_rotation.as_quat()[[3,0,1,2]]) <= request.limits.reference_vehicle_tilt:
                        break
                point = near[:3]+normal(3)*min(rates[:3])*spread
                offset = point-constraint.center
                distance = np.linalg.norm(offset)
                if distance > constraint.radius:
                    point = constraint.center+offset*(constraint.radius/distance)
            body = np.r_[np.zeros(3), body_rotation.as_quat()[[3, 0, 1, 2]], arm]
            orientation = np.asarray(model.tool_pose(body))[3:7]
            return np.r_[point, orientation, arm]
        return sample

    @staticmethod
    def _upright_rotation(rng, maximum):
        yaw = rng.uniformReal(-np.pi, np.pi)
        azimuth = rng.uniformReal(-np.pi, np.pi)
        tilt = np.arccos(rng.uniformReal(np.cos(maximum), 1.))
        return Rotation.from_euler('z', yaw)*Rotation.from_rotvec(
            tilt*np.array([np.cos(azimuth), np.sin(azimuth), 0.]))

    @staticmethod
    def _search(start, goals, bounds, valid, edge_valid, deadline, cancelled, *, velocity_limits, motion_weights,
                max_vehicle_tilt, state_sampler=None, algorithm='RRTConnect'):
        # Dimensionless coordinates: motion relative to one second at the
        # declared rates. Quaternion rotation remains a native SO(3) subspace.
        linear_scale = np.full(3, np.min(velocity_limits[:3]))
        angular_scale = np.min(velocity_limits[3:6])
        joint_scale = np.asarray(velocity_limits[6:])
        space = ob.RealVectorStateSpace(3)
        xyz_bounds = ob.RealVectorBounds(3)
        for i in range(3):
            xyz_bounds.setLow(i, float(bounds[i, 0]/linear_scale[i]))
            xyz_bounds.setHigh(i, float(bounds[i, 1]/linear_scale[i]))
        space.setBounds(xyz_bounds)
        joints = ob.RealVectorStateSpace(len(start)-7)
        joint_bounds = ob.RealVectorBounds(len(start)-7)
        for i in range(len(start)-7):
            joint_bounds.setLow(i, float(bounds[i+3, 0]/joint_scale[i]))
            joint_bounds.setHigh(i, float(bounds[i+3, 1]/joint_scale[i]))
        joints.setBounds(joint_bounds)
        compound = ob.CompoundStateSpace()
        compound.addSubspace(space, float(np.sqrt(motion_weights[0])))
        orientation = ob.SO3StateSpace()
        samplers = []  # Retain Python trampolines through native planning.

        class UprightSampler(ob.StateSampler):
            def __init__(self, space):
                super().__init__(space)
                self.rng, self.default = ou.RNG(), space.allocDefaultStateSampler()

            def sampleUniform(self, state):
                # Haar measure restricted to the upright cone: uniform heading,
                # uniform tilt azimuth, and uniform cosine of tilt.
                q = _WholeBodyPlanner._upright_rotation(self.rng, max_vehicle_tilt).as_quat()
                state.w, state.x, state.y, state.z = map(float, q[[3,0,1,2]])

            def _conditional(self, method, state, near, spread):
                while True:
                    if cancelled() or monotonic() >= deadline:
                        raise ValueError('Whole-body rotation sampling deadline exceeded')
                    method(state, near, spread)
                    if vehicle_tilt([state.w,state.x,state.y,state.z]) <= max_vehicle_tilt+1e-9:
                        return

            def sampleUniformNear(self, state, near, distance):
                self._conditional(self.default.sampleUniformNear, state, near, distance)

            def sampleGaussian(self, state, mean, stddev):
                self._conditional(self.default.sampleGaussian, state, mean, stddev)

        def allocate_orientation(space):
            sampler = UprightSampler(space)
            samplers.append(sampler)
            return sampler

        if state_sampler is None:
            orientation.setStateSamplerAllocator(ob.StateSamplerAllocator(allocate_orientation))
        # OMPL SO(3) distance is the quaternion half-angle.
        compound.addSubspace(orientation, float(2*np.sqrt(motion_weights[2])/angular_scale))
        compound.addSubspace(joints, float(np.sqrt(motion_weights[1])))

        def read(state):
            rotation = state[1]
            return np.r_[[state[0][i]*linear_scale[i] for i in range(3)], rotation.w,
                         rotation.x, rotation.y, rotation.z,
                         [state[2][i]*joint_scale[i] for i in range(len(start)-7)]]

        def assign(state, q):
            for i in range(3):
                state[0][i] = float(q[i]/linear_scale[i])
            state[1].w, state[1].x, state[1].y, state[1].z = map(float, q[3:7])
            for i, value in enumerate(q[7:]):
                state[2][i] = float(value/joint_scale[i])

        def write(q):
            state = ob.State(compound)
            assign(state(), q)
            return state

        if state_sampler is not None:
            class TaskSampler(ob.StateSampler):
                def sampleUniform(self, state):
                    assign(state, state_sampler())

                def sampleUniformNear(self, state, near, distance):
                    assign(state, state_sampler(read(near), distance, False))

                def sampleGaussian(self, state, mean, stddev):
                    assign(state, state_sampler(read(mean), stddev, True))

            def allocate_task(space):
                sampler = TaskSampler(space)
                samplers.append(sampler)
                return sampler
            compound.setStateSamplerAllocator(ob.StateSamplerAllocator(allocate_task))

        setup = og.SimpleSetup(compound)
        si = setup.getSpaceInformation()
        setup.setStateValidityChecker(ob.StateValidityCheckerFn(lambda state: valid(read(state))))

        class Validator(ob.MotionValidator):
            def checkMotion(self, a, b):
                return edge_valid(read(a), read(b))

        validator = Validator(si)
        si.setMotionValidator(validator)
        setup.setStartState(write(start))
        goal_set = ob.GoalStates(si)
        goal_states = [write(goal) for goal in goals]
        for goal in goal_states:
            goal_set.addState(goal())
        setup.setGoal(goal_set)
        if algorithm not in ('RRTConnect', 'LazyRRT'):
            raise ValueError(f'Unknown native whole-body search algorithm: {algorithm}')
        planner = (og.LazyRRT if algorithm == 'LazyRRT' else og.RRTConnect)(si)
        # One normalized motion unit per extension, independent of scene extent.
        planner.setRange(1.)
        setup.setPlanner(planner)
        condition = ob.PlannerTerminationCondition(ob.PlannerTerminationConditionFn(
            lambda: cancelled() or monotonic() >= deadline))
        setup.solve(condition)
        if not setup.haveExactSolutionPath():
            raise ValueError('No exact whole-body path found within the planning budget')
        return np.array([read(state) for state in setup.getSolutionPath().getStates()])


class WholeBodyRrtConnectPlanner(_WholeBodyPlanner):
    """Directed native RRTConnect with retained executable edge admission."""
    registry_name = 'WholeBodyRRTConnect'


WHOLE_BODY_PLANNERS = {WholeBodyRrtConnectPlanner.registry_name: WholeBodyRrtConnectPlanner}
