#!/usr/bin/env python3
"""Isolated native OMPL control benchmark; never registers a ROS planner.

Requires models exported by Floating-KinDyn's export_planning_models.py.
All models/meshes, compiled evaluations, paths and results go in --output.
State: world NWU/FLU pose, arm positions, FRD twist, joint velocities,
eight thruster forces, four joint torques, elapsed time and objective integral.
Controls: normalized actuator effort rates, hence continuous physical efforts.
The dynamics are the unlocked *uncoupled* nominal source model, not a coupled
UVMS model or the simulator's hybrid motor-lock model. Source Coulomb/Stribeck friction is nonsmooth: sampled jerk checks
must not be described as a global jerk certificate.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import casadi as ca
import fcl
import numpy as np
from ompl import base as ob, control as oc, util as ou
from scipy.spatial.transform import Rotation
import trimesh
import xacro
from ament_index_python.packages import get_package_share_directory

from simlab.controller_profiles import arm_model_configuration
from simlab.fcl_checker import FCLWorld
from simlab.motion_planning.whole_body import WholeBodyLimits, WholeBodyPlanningRequest, WholeBodyReference
from simlab.motion_planning.whole_body_model import WholeBodyModel, WholeBodyCollisionScene
from simlab.motion_planning.kinematics.inverse.whole_body import EndpointIK


ROOT = Path(__file__).resolve().parents[1]
FLIP = np.array([1., -1., -1.])


def source_frame(x):
    """NWU/FLU <-> NED/FRD involution; body twist is already FRD."""
    out = np.array(x, dtype=float, copy=True)
    out[:3] *= FLIP
    out[5:7] *= -1
    return out


def pose_error(a, b):
    return (float(np.linalg.norm(a[:3]-b[:3])), float((
        Rotation.from_quat(a[[4, 5, 6, 3]]).inv()*Rotation.from_quat(b[[4, 5, 6, 3]])).magnitude()))


class Problem:
    def __init__(self, models, output, tilt_degrees=10., dt=.02):
        self.dt, self.max_tilt = dt, np.deg2rad(tilt_degrees)
        self.output = output
        profile = json.loads((ROOT/'resource/dynamics_profiles/dory_alpha.json').read_text())
        geometry = arm_model_configuration(ROOT/'resource')
        joints = tuple(f'robot_1__axis_{letter}' for letter in 'edcb')
        self.initial = np.r_[0., 0., -2., 1., 0., 0., 0., [3.1, .7, .4, 2.1], np.zeros(10)]
        self.limits = WholeBodyLimits([[-2., 2.], [-2., 2.], [-4., -.5]]+geometry['joint_limits'],
            [.15]*3+[.2]*3+[.3]*4, [.1]*3+[.2]*3+[.5]*4,
            tuple(f'robot_1_thruster_{i}' for i in range(1, 9))+joints,
            [[-30., 30.]]*8+[[-1.5, 1.5], [-1., 1.], [-1., 1.], [-.54, .54]], [1.]*10,
            max_vehicle_tilt=self.max_tilt).validate(4)
        reference = WholeBodyReference(self.initial[:7], np.zeros(6), np.zeros(6),
                                       self.initial[7:11], np.zeros(4), np.zeros(4))
        self.request = WholeBodyPlanningRequest('robot_1_', 'world', 1, reference,
            self.initial[:7], joints, self.limits, json.dumps(profile), 'benchmark', time_limit=1.)
        package = Path(get_package_share_directory('ros2_control_blue_reach_5'))
        doc = xacro.parse(f'''<robot name="benchmark" xmlns:xacro="http://www.ros.org/wiki/xacro">
          <xacro:include filename="{package}/xacro/urdf.xacro"/>
          <xacro:bluerov2_heavy_alpha_urdf robot_name="dory" prefix="robot_1_" attach_to_world="false"/>
          </robot>''')
        xacro.process_doc(doc)
        floor = output/'floor.stl'
        trimesh.creation.box([8., 8., .1]).export(floor)
        self.description = doc.toxml().replace('</robot>', f'''
          <link name="world"/>
          <joint name="benchmark_base" type="fixed"><parent link="world"/><child link="robot_1_base_link"/></joint>
          <link name="bathymetry_benchmark"><collision><geometry><mesh filename="{floor}"/></geometry></collision></link>
          <joint name="benchmark_floor" type="fixed"><parent link="world"/><child link="bathymetry_benchmark"/><origin xyz="0 0 -5"/></joint>
          </robot>''')
        (output/'robot_scene.urdf').write_text(self.description)
        frozen = {j.get('name'): 0. for j in ET.fromstring(self.description).findall('joint')
                  if j.get('name') not in joints and j.get('type') != 'fixed' and j.find('mimic') is None}
        self.model = WholeBodyModel(ROOT/'resource', self.request, self.description, fixed_joint_positions=frozen)
        self.world = FCLWorld(self.description)
        self.world.bodies_env[0]['fcl_obj'].setTransform(fcl.Transform(np.eye(3), [0., 0., -5.]))
        self.world.env_xyz_bounds = self.limits.position_bounds[:3].ravel()
        self.world.floor_depth = -5.
        self.scene = WholeBodyCollisionScene(self.model, self.world, 'benchmark')
        self.ik = EndpointIK(ROOT/'resource')
        self.A = self.model.allocation
        self.effort_scale = np.max(np.abs(self.limits.effort_bounds), axis=1)
        # Sampling envelope derived from source mass/allocation and the declared
        # jerk scale. This is a benchmark control parameter, not a hardware spec.
        base = self.holding_effort(self.initial)
        columns = []
        for i in range(10):
            acceleration = np.eye(10)[i]
            columns.append(self.inverse(self.initial, acceleration)-base)
        self.rate_scale = np.maximum(np.sum(np.abs(np.column_stack(columns)), axis=1), 1e-3)
        self.start = np.r_[self.initial, base, 0., 0.]
        self._compile(models, output)
        self.integrators = {}
        # An axis-aligned physical rate box must account for coupled dynamics:
        # an inverse-dynamics row sum alone does not bound the forward jerk.
        # Shrink the sampling box to satisfy the initial linear jerk map at all
        # corners. This is local sampling calibration, not a trajectory guarantee.
        state = source_frame(self.start[:33])
        zero = np.asarray(self.native(state, np.zeros(12), .001)[2]).ravel()
        columns = [np.asarray(self.native(state, np.eye(12)[i]*self.rate_scale, .001)[2]).ravel()-zero
                   for i in range(12)]
        ratio = np.max((np.abs(zero)+np.sum(np.abs(np.column_stack(columns)), axis=1))/self.limits.jerk_limits)
        self.rate_scale /= max(1., ratio)
        self.sampling_box_shrink = float(max(1., ratio))
        self.reset_counters()

    def _compile(self, models, output):
        x, u, dt = ca.SX.sym('x', 33), ca.SX.sym('u', 12), ca.SX.sym('dt')
        n = self.model.nominal
        args = [x, u, ca.DM(self.A), ca.DM(n.vehicle_baseline), ca.DM(n.current_velocity), ca.DM(n.arm_baseline)]
        derivative = ca.Function.load(str(models/'actuated_derivatives.casadi'))
        step = ca.Function.load(str(models/'actuated_step.casadi'))
        self.raw = ca.Function('benchmark_dynamics', [x, u, dt], [step(*args, dt), *derivative(*args)[1:]])
        # Bind constant robot parameters before native compilation, outside the
        # query budget. No Python dynamics equations or alternative plant model.
        fingerprint = hashlib.sha256(self.raw.serialize().encode()).hexdigest()
        stamp = output/'benchmark_dynamics.sha256'
        cached = (output/'benchmark_dynamics.so').exists() and stamp.exists() and stamp.read_text() == fingerprint
        previous = Path.cwd()
        try:
            os.chdir(output)
            if not cached:
                self.raw.generate('benchmark_dynamics.c')
                subprocess.run(['cc', '-O3', '-fPIC', '-shared', 'benchmark_dynamics.c', '-lm',
                                '-o', 'benchmark_dynamics.so'], check=True, capture_output=True)
                stamp.write_text(fingerprint)
        finally:
            os.chdir(previous)
        self.native = ca.external('benchmark_dynamics', str(output/'benchmark_dynamics.so'))
        for fraction in (0., .5, 1.):
            state = source_frame(self.start[:33])
            rate = np.linspace(-.01, .01, 12)*fraction
            for actual, expected in zip(self.native(state, rate, .001), self.raw(state, rate, .001)):
                np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-10)

    def inverse(self, x, acceleration):
        pose = source_frame(x[:21])
        ned = np.r_[pose[:3], Rotation.from_quat(pose[[4, 5, 6, 3]]).as_euler('xyz')]
        n = self.model.nominal
        wrench = np.asarray(self.model.vehicle_inverse(ned, x[11:17], acceleration[:6],
            n.vehicle_baseline, n.current_velocity)).ravel()
        torque = np.asarray(self.model.arm_inverse(x[7:11], x[17:21], acceleration[6:], n.arm_baseline)).ravel()
        return np.r_[self.model.allocator@wrench, torque]

    def holding_effort(self, x):
        return self.inverse(x, np.zeros(10))

    def reset_counters(self):
        self.counts = dict(propagation=0, collision=0, derivative_rejection=0, bounds_rejection=0)

    def tilt(self, x):
        return float(np.arccos(np.clip(Rotation.from_quat(x[[4, 5, 6, 3]]).as_matrix()[2, 2], -1, 1)))

    def valid(self, x):
        if (not np.isfinite(x).all() or abs(np.linalg.norm(x[3:7])-1.) > 1e-6
                or np.any(x[:3] < self.limits.position_bounds[:3, 0])
                or np.any(x[:3] > self.limits.position_bounds[:3, 1])
                or np.any(x[7:11] < self.limits.position_bounds[3:, 0])
                or np.any(x[7:11] > self.limits.position_bounds[3:, 1])
                or np.any(np.abs(x[11:21]) > self.limits.velocity_limits)
                or np.any(x[21:33] < self.limits.effort_bounds[:, 0])
                or np.any(x[21:33] > self.limits.effort_bounds[:, 1])
                or self.tilt(x) > self.max_tilt):
            self.counts['bounds_rejection'] += 1
            return False
        self.counts['collision'] += 1
        return self.scene.is_valid(x[:11])

    def advance(self, x, control, dt, *, native=True):
        rate = np.asarray(control)*self.rate_scale
        self.counts['propagation'] += 1
        # Simulator's free-arm schedule: 30 RK4 elements per <=10 ms interval.
        # Independent validation halves this element size as well as the FCL step.
        count = int(np.ceil(dt/(.01/30 if native else .01/60)))
        state = source_frame(x[:33])
        key = (native, count)
        if key not in self.integrators:
            self.integrators[key] = (self.native if native else self.raw).mapaccum(count)
        result, acceleration, jerk = self.integrators[key](state,
            np.repeat(rate[:, None], count, axis=1), np.full((1, count), dt/count))
        if (not np.isfinite(np.r_[result.full().ravel(), acceleration.full().ravel(), jerk.full().ravel()]).all()
                or np.any(np.abs(acceleration.full()) > self.limits.acceleration_limits[:, None]+1e-9)
                or np.any(np.abs(jerk.full()) > self.limits.jerk_limits[:, None]+1e-9)):
            self.counts['derivative_rejection'] += 1
            return None
        state = result[:, -1]
        out = np.r_[source_frame(np.asarray(state).ravel()), x[33]+dt, x[34]]
        # Declared dimensionless cost: time + normalized effort + vehicle-motion
        # and tilt costs. It is not electrical energy, nor a universal preference.
        middle = .5*(x+out)
        running = (1.+np.mean((middle[21:33]/self.effort_scale)**2)
                   +4*np.mean((middle[11:17]/self.limits.velocity_limits[:6])**2)
                   +4*(self.tilt(out)/self.max_tilt)**2)
        out[34] += dt*running
        return out

    def goal_distance(self, x, goal):
        position, angle = pose_error(self.model.tool_pose(x[:11]), goal)
        return max(position/.01, angle/.05, np.linalg.norm(x[11:14])/.01,
                   np.linalg.norm(x[14:17])/.02, np.max(np.abs(x[17:21]))/.02)

    def goal_seed(self, goal):
        rotation = Rotation.from_quat(goal[[4, 5, 6, 3]]).as_matrix()
        pose, joints = self.ik.solve(self.start[7:11], np.r_[self.start[:3], [0., 0., 0.]],
            goal[:3], rotation, self.model.mount, self.model.tip,
            self.limits.position_bounds[3:, 0], self.limits.position_bounds[3:, 1],
            vehicle_bounds=self.limits.position_bounds[:3])
        x = self.start.copy()
        x[:3], x[3:7], x[7:11] = pose[:3], Rotation.from_euler('xyz', pose[3:]).as_quat()[[3, 0, 1, 2]], joints
        x[21:33] = self.holding_effort(x)
        return x if self.valid(x) and self.goal_distance(x, goal) <= 1. else None


def read(state):
    pose = state[0]
    q = pose.rotation()
    return np.r_[pose.getX(), pose.getY(), pose.getZ(), q.w, q.x, q.y, q.z,
                 [state[1][i] for i in range(26)], state[2][0], state[2][1]]


def write(values, state):
    state[0].setXYZ(*map(float, values[:3]))
    q = state[0].rotation()
    q.w, q.x, q.y, q.z = map(float, values[3:7])
    for i in range(26):
        state[1][i] = float(values[7+i])
    state[2][0], state[2][1] = map(float, values[33:35])


def run(problem, goal, planner_name, budget, seed):
    ou.RNG.setSeed(seed)
    began = time.monotonic()
    seed_state = None
    ik_error = None
    try:
        seed_state = problem.goal_seed(goal)
    except RuntimeError as error:
        ik_error = str(error)
    ik_seconds = time.monotonic()-began
    space = ob.CompoundStateSpace()
    pose = ob.SE3StateSpace()
    bounds = ob.RealVectorBounds(3)
    for i, (lo, hi) in enumerate(problem.limits.position_bounds[:3]):
        bounds.setLow(i, lo); bounds.setHigh(i, hi)
    pose.setBounds(bounds)
    rest = ob.RealVectorStateSpace(26)
    bounds = ob.RealVectorBounds(26)
    intervals = np.vstack((problem.limits.position_bounds[3:],
        np.c_[-problem.limits.velocity_limits, problem.limits.velocity_limits], problem.limits.effort_bounds))
    for i, (lo, hi) in enumerate(intervals):
        bounds.setLow(i, lo); bounds.setHigh(i, hi)
    rest.setBounds(bounds)
    bookkeeping = ob.RealVectorStateSpace(2)
    bounds = ob.RealVectorBounds(2); bounds.setLow(0.); bounds.setHigh(1e6); bookkeeping.setBounds(bounds)
    space.addSubspace(pose, 1.); space.addSubspace(rest, 1.); space.addSubspace(bookkeeping, 0.)
    controls = oc.RealVectorControlSpace(space, 12)
    bounds = ob.RealVectorBounds(12); bounds.setLow(-1.); bounds.setHigh(1.); controls.setBounds(bounds)
    setup = oc.SimpleSetup(controls)
    si = setup.getSpaceInformation()
    setup.setStateValidityChecker(ob.StateValidityCheckerFn(lambda s: problem.valid(read(s))))

    def propagate(state, control, duration, result):
        x = read(state)
        advanced = problem.advance(x, [control[i] for i in range(12)], duration)
        if advanced is None:
            advanced = x.copy(); advanced[0] = 100.  # explicit invalid propagation, never clipped into bounds
        write(advanced, result)
    si.setStatePropagator(oc.StatePropagatorFn(propagate))
    si.setPropagationStepSize(problem.dt)
    si.setMinMaxControlDuration(1, 10)

    class Goal(ob.GoalSampleableRegion):
        def __init__(self):
            super().__init__(si); self.setThreshold(1.)
        def distanceGoal(self, state):
            return problem.goal_distance(read(state), goal)
        def sampleGoal(self, state):
            write(seed_state, state)
        def maxSampleCount(self):
            return 1 if seed_state is not None else 0
    class Objective(ob.OptimizationObjective):
        def stateCost(self, state):
            return ob.Cost(0.)
        def motionCost(self, a, b):
            return ob.Cost(max(0., b[2][1]-a[2][1]))
        def isSymmetric(self):
            return False
    class Projection(ob.ProjectionEvaluator):
        def getDimension(self):
            return 3
        def project(self, state, projection):
            point = problem.model.tool_pose(read(state)[:11])[:3]
            for i in range(3): projection[i] = point[i]
    projection = Projection(space)
    cells = ou.vectorDouble(); cells.extend([.05]*3); projection.setCellSizes(cells)
    space.registerDefaultProjection(projection)
    initial = ob.State(space); write(problem.start, initial())
    region, objective = Goal(), Objective(si)
    setup.setStartState(initial)
    setup.setGoal(region)
    setup.getProblemDefinition().setOptimizationObjective(objective)
    planner = oc.SST(si) if planner_name == 'SST' else oc.KPIECE1(si)
    setup.setPlanner(planner)
    setup.setup()
    problem.reset_counters()
    remaining = max(0., budget-(time.monotonic()-began)-.05)
    if remaining:
        setup.solve(remaining)
    elapsed = time.monotonic()-began
    exact = setup.haveExactSolutionPath()
    record = dict(planner=planner_name, seed=seed, budget_seconds=budget,
        elapsed_seconds=elapsed, ik_seconds=ik_seconds, ik_error=ik_error,
        goal_sample_available=seed_state is not None, exact=exact,
        approximate=setup.haveSolutionPath() and not exact, counts=dict(problem.counts),
        cost_optimized=planner_name == 'SST')
    if setup.haveSolutionPath():
        path = setup.getSolutionPath()
        final = read(path.getStates()[-1])
        position, orientation = pose_error(problem.model.tool_pose(final[:11]), goal)
        record.update(position_error_m=position, orientation_error_rad=orientation,
                      terminal_speed_max=float(np.max(np.abs(final[11:21]))), duration=float(final[33]),
                      objective=float(final[34]), goal_distance=problem.goal_distance(final, goal))
        if exact:
            states = [read(s) for s in path.getStates()]
            actions = [[c[i] for i in range(12)] for c in path.getControls()]
            durations = list(path.getControlDurations())
            x = problem.start.copy()
            valid = True
            maximum_tilt, arm_travel, base_travel, work = 0., 0., 0., 0.
            for action, duration in zip(actions, durations):
                for _ in range(max(1, int(round(duration/(problem.dt/5))))):
                    y = problem.advance(x, action, problem.dt/5, native=False)
                    if y is None or not problem.valid(y): valid = False; break
                    maximum_tilt = max(maximum_tilt, problem.tilt(y))
                    base_travel += float(np.linalg.norm(y[:3]-x[:3]))
                    arm_travel += float(np.linalg.norm(y[7:11]-x[7:11]))
                    velocities = np.r_[problem.A.T@(.5*(x[11:17]+y[11:17])), .5*(x[17:21]+y[17:21])]
                    work += float(np.abs(.5*(x[21:33]+y[21:33])*velocities).sum())*problem.dt/5
                    x = y
                if not valid: break
            valid = valid and problem.goal_distance(x, goal) <= 1.
            record.update(independently_valid=bool(valid), maximum_tilt_degrees=float(np.rad2deg(maximum_tilt)),
                          arm_travel_rad=arm_travel, base_travel_m=base_travel, absolute_actuator_work_J=work)
            record['path'] = dict(states=[x.tolist() for x in states], controls=actions, durations=durations)
    record['search_and_setup_seconds'] = elapsed
    record['elapsed_seconds'] = time.monotonic()-began
    record['accepted'] = bool(exact and record.get('independently_valid') and record['elapsed_seconds'] <= budget)
    return record


def cases(problem):
    """Task poses only are given to IK/planners; witness configurations are withheld."""
    start = problem.initial[:11]
    variants = [('arm_small', [0., 0., 0.], [0., 0., 0.], [0., .08, -.05, .05]),
                ('arm_orientation', [0., 0., 0.], [0., 0., 0.], [.1, .1, -.08, .15]),
                ('translation_small', [.1, 0., 0.], [0., 0., 0.], [.05, .08, -.05, 0.]),
                ('translation_medium', [.4, .1, -.1], [0., 0., .1], [.1, .1, -.1, .1]),
                ('yaw_and_arm', [.1, .1, 0.], [0., 0., .4], [.1, .15, -.1, .2])]
    for name, xyz, rpy, joints in variants:
        q = start.copy(); q[:3] += xyz; q[3:7] = Rotation.from_euler('xyz', rpy).as_quat()[[3, 0, 1, 2]]; q[7:] += joints
        witness = np.r_[q, np.zeros(10)]
        witness = np.r_[witness, problem.holding_effort(witness), 0., 0.]
        if not problem.valid(witness): raise ValueError(f'Invalid benchmark endpoint witness: {name}')
        yield name, problem.model.tool_pose(q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--budget', type=float, default=1.)
    parser.add_argument('--tilt-degrees', type=float, default=10.)
    parser.add_argument('--case', default='')
    parser.add_argument('--planner', choices=('SST', 'KPIECE1'))
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if args.budget <= 0 or args.seeds < 1 or args.seed < 1 or not 0 < args.tilt_degrees < 90:
        parser.error('budget/seeds must be positive and tilt must lie between 0 and 90 degrees')
    available_cases = ('arm_small', 'arm_orientation', 'translation_small', 'translation_medium', 'yaw_and_arm')
    if args.case and args.case not in available_cases:
        parser.error(f'case must be one of {available_cases}')
    if args.planner and not args.case:
        parser.error('--planner requires --case for a single isolated trial')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    preparation_began = time.monotonic()
    problem = Problem(args.models.resolve(), output, args.tilt_degrees)
    preparation_seconds = time.monotonic()-preparation_began
    assert problem.valid(problem.start), 'Initial equilibrium violates benchmark constraints'
    libraries = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                        if '/libompl.so.' in line})
    result = dict(schema='whole_body_control_benchmark.v1', ompl_libraries=libraries,
        model='source uncoupled nominal vehicle/arm; unlocked joints; no disturbances; excludes simulator motor-lock hysteresis',
        nominal_profile_sha256=hashlib.sha256((ROOT/'resource/dynamics_profiles/dory_alpha.json').read_bytes()).hexdigest(),
        configuration_bounds=problem.limits.position_bounds.tolist(),
        velocity_limits=problem.limits.velocity_limits.tolist(),
        acceleration_limits=problem.limits.acceleration_limits.tolist(),
        jerk_limits=problem.limits.jerk_limits.tolist(),
        effort_bounds=problem.limits.effort_bounds.tolist(),
        goal_tolerances=dict(position_m=.01, orientation_rad=.05, body_linear_speed_norm=.01,
                             body_angular_speed_norm=.02, joint_speed_component=.02),
        static_preparation_seconds=preparation_seconds,
        max_tilt_degrees=args.tilt_degrees, propagation_step=problem.dt,
        independent_validation_step=problem.dt/5, rate_scale=problem.rate_scale.tolist(),
        sampling_box_shrink=problem.sampling_box_shrink,
        dynamics_element_seconds=.01/30,
        jerk_validation='sampled only; Coulomb/Stribeck switching prevents a global smooth jerk certificate',
        objective='integral of 1 + mean(normalized efforts squared) + 4*mean(normalized vehicle velocities squared) + 4*normalized tilt squared',
        mechanical_work='sum of absolute generalized actuator powers, integrated; not electrical consumption',
        source_models={name:hashlib.sha256((args.models/name).read_bytes()).hexdigest() for name in (
            'arm_inverse_dynamics.casadi', 'vehicle_inverse_dynamics.casadi',
            'arm_forward_dynamics.casadi', 'vehicle_forward_dynamics.casadi',
            'actuated_derivatives.casadi', 'actuated_step.casadi')}, trials=[])
    for name, goal in cases(problem):
        if args.case and name != args.case: continue
        if args.planner:
            row = run(problem, goal, args.planner, args.budget, args.seed)
            row.update(case=name, goal=goal.tolist(), preparation_seconds=preparation_seconds)
            (output/'trial.json').write_text(json.dumps(row, indent=2)+'\n')
            return
        for planner in ('SST', 'KPIECE1'):
            for seed in range(1, args.seeds+1):
                # OMPL's global RNG must be seeded before any RNG instance is
                # created. A fresh process makes each trial independently reproducible.
                subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    '--models', str(args.models.resolve()), '--output', str(output),
                    '--case', name, '--planner', planner, '--seed', str(seed),
                    '--budget', str(args.budget), '--tilt-degrees', str(args.tilt_degrees)], check=True)
                row = json.loads((output/'trial.json').read_text())
                result['trials'].append(row)
                (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
                print(json.dumps({k:row[k] for k in ('case','planner','seed','exact','accepted','elapsed_seconds','counts')}), flush=True)


if __name__ == '__main__':
    main()
