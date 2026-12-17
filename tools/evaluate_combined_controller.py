#!/usr/bin/env python3
"""Compare qpOASES and IPOPT on the same unified two-condition controller.

Requires Floating-KinDyn-Graph/usage/export_planning_models.py exports. This
headless test does not run the ROS hardware interfaces, motor-lock hysteresis,
EKF, or physically coupled hydrodynamics. No ROS commands are published.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation

from simlab.controllers.base import paired_control
from simlab.controllers.oges_combined import OgesCombinedController, OgesCombinedIpoptController
from simlab.dynamics_profiles import NominalModel
from simlab.motion_planning.kinematics.forward import load_forward_kinematics, tool_pose_from_sample

ROOT = Path(__file__).resolve().parents[1]
CONTROLLERS = {'OursQPOASES': OgesCombinedController, 'OursIPOPT': OgesCombinedIpoptController}


class OfflineNode:
    """Only the parameter access required by the production adapters."""
    def has_parameter(self, name):
        return False

    def declare_parameter(self, name, value):
        return None

    def get_parameter(self, name):
        from types import SimpleNamespace
        return SimpleNamespace(value='')


def reference(task, t):
    # Fully submerged: the source surface-support transition ends at 3 m.
    pose = np.array([0., 0., 4., 0., 0., 0.])
    q = np.array([3.1, .7, .4, 2.1, .01])
    velocity, acceleration, dq, ddq = np.zeros(6), np.zeros(6), np.zeros(5), np.zeros(5)
    if task == 'point_to_point':
        pose += [.12, -.08, .05, .03, -.02, .08]
        q[:4] += [.02, .08, -.04, .06]
    elif task == 'tracking':
        pose[:3] += [.06*np.sin(.25*t), .04*(1-np.cos(.25*t)), .03*np.sin(.2*t)]
        pose[5] = .1*np.sin(.2*t)
        pd = np.array([.015*np.cos(.25*t), .01*np.sin(.25*t), .006*np.cos(.2*t)])
        pdd = np.array([-.00375*np.sin(.25*t), .0025*np.cos(.25*t), -.0012*np.sin(.2*t)])
        R = Rotation.from_euler('xyz', pose[3:]).as_matrix()
        velocity[:3], velocity[5] = R.T@pd, .02*np.cos(.2*t)
        acceleration[:3] = R.T@pdd-np.cross(velocity[3:], velocity[:3])
        acceleration[5] = -.004*np.sin(.2*t)
        amplitude, frequency = np.array([.03, .05, .04, .04]), np.array([.25, .3, .35, .2])
        q[:4] += amplitude*np.sin(frequency*t)
        dq[:4] = amplitude*frequency*np.cos(frequency*t)
        ddq[:4] = -amplitude*frequency**2*np.sin(frequency*t)
    else:
        raise ValueError(task)
    return dict(pose=pose, body_vel=velocity, body_acc=acceleration, q=q, dq=dq, ddq=ddq)


def controller_inputs(x, ref):
    pose = np.r_[x[:3], Rotation.from_quat(x[[4, 5, 6, 3]]).as_euler('xyz')]
    return dict(vehicle=dict(state=np.r_[pose, x[11:17]], target_pos=ref['pose'],
                            target_vel=ref['body_vel'], target_acc=ref['body_acc']),
                arm=dict(q=np.r_[x[7:11], .01], q_dot=np.r_[x[17:21], 0.],
                         q_ref=ref['q'], dq_ref=ref['dq'], ddq_ref=ref['ddq']))


class SourcePlant:
    def __init__(self, models, output, profile, rate, integration_step):
        self.model = NominalModel.from_profile(profile)
        self.allocation = np.asarray(profile['vehicle']['thrust_configuration_matrix'], float).reshape(6, 8)
        self.allocator = np.linalg.pinv(self.allocation)
        self.dt = 1./rate
        self.elements = int(np.ceil(self.dt/integration_step))
        raw = ca.Function.load(str(models/'actuated_step.casadi'))
        self.derivatives = ca.Function.load(str(models/'actuated_derivatives.casadi'))
        x, u, h = ca.MX.sym('x', 21), ca.MX.sym('u', 12), ca.MX.sym('h')
        result = raw(ca.vertcat(x, u), ca.DM.zeros(12), self.allocation,
                     self.model.vehicle_baseline, self.model.current_velocity,
                     self.model.arm_baseline, h)[:21]
        bound = ca.Function('evaluation_plant_element', [x, u, h], [result])
        code = output/'evaluation_plant_element.c'
        # Generate into --output without changing a shared working directory.
        generator = ca.CodeGenerator(code.name)
        generator.add(bound)
        generator.generate(str(output)+'/')
        library = output/'evaluation_plant_element.so'
        subprocess.run(['cc', '-O3', '-fPIC', '-shared', str(code), '-lm', '-o', str(library)],
                       check=True, capture_output=True)
        native = ca.external('evaluation_plant_element', str(library))
        probe = np.r_[[0., 0., 4., 1., 0., 0., 0.], [3.1, .7, .4, 2.1], np.zeros(10)]
        np.testing.assert_allclose(native(probe, np.zeros(12), self.dt/self.elements),
                                   bound(probe, np.zeros(12), self.dt/self.elements), atol=1e-12)
        self.advance = native.mapaccum(self.elements)

    def step(self, state, actuator):
        values = self.advance(state, np.repeat(actuator[:, None], self.elements, axis=1),
                              np.full((1, self.elements), self.dt/self.elements))
        result = np.asarray(values)[:, -1]
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite source plant state')
        return result

    def acceleration(self, state, actuator):
        return np.asarray(self.derivatives(np.r_[state, actuator], np.zeros(12), self.allocation,
            self.model.vehicle_baseline, self.model.current_velocity, self.model.arm_baseline)[1]).ravel()


def rotation_error(actual, desired):
    return (Rotation.from_euler('xyz', desired).inv()*Rotation.from_euler('xyz', actual)).magnitude()


def run(name, task, seconds, rate, plant, fk, output):
    controller = CONTROLLERS[name](OfflineNode(), 4, 'robot_1_')
    controller.set_model_profile(plant.model)
    x = np.r_[[0., 0., 4., 1., 0., 0., 0.], [3.1, .7, .4, 2.1], np.zeros(10)]
    equilibrium = dict(pose=np.r_[x[:3], np.zeros(3)], q=np.r_[x[7:11], .01],
                       body_vel=np.zeros(6), body_acc=np.zeros(6), dq=np.zeros(5), ddq=np.zeros(5))
    holding = paired_control(controller.vehicle_controller, controller.arm_controller,
                            **controller_inputs(x, equilibrium), dt=plant.dt)
    acceleration = plant.acceleration(x, np.r_[plant.allocator@holding[0], holding[1][:4]])
    if np.max(abs(acceleration)) > 1e-8:
        raise ValueError(f'Controller/plant equilibrium mismatch: acceleration={acceleration}')
    # Warm up identical inputs before timing. These controllers have no integrals.
    for _ in range(10):
        paired_control(controller.vehicle_controller, controller.arm_controller,
                       **controller_inputs(x, reference(task, 0.)), dt=plant.dt)
    records = {key: [] for key in ('time', 'state', 'reference_pose', 'reference_q',
        'reference_velocity', 'reference_acceleration', 'tool_pose', 'reference_tool_pose', 'command',
        'actuator', 'realized_wrench', 'errors', 'runtime_seconds', 'lyapunov', 'decrease_residual')}
    bounds = np.r_[np.maximum(abs(controller.blue.u_min), abs(controller.blue.u_max)),
                    np.maximum(abs(controller.arm_u_min[:4]), abs(controller.arm_u_max[:4]))]
    maximum_command_bound_violation, maximum_allocation_error = 0., 0.
    began = time.perf_counter()
    for k in range(int(round(seconds*rate))):
        t = k*plant.dt
        ref = reference(task, t)
        inputs = controller_inputs(x, ref)
        started = time.perf_counter_ns()
        try:
            wrench, torque = paired_control(controller.vehicle_controller, controller.arm_controller,
                                            **inputs, dt=plant.dt)
        except (ValueError, RuntimeError) as exc:
            np.savez_compressed(output/(task+'-'+name+'-failure.npz'), state=x, time=t,
                                **{key: value for key, value in ref.items()})
            (output/(task+'-'+name+'-failure.json')).write_text(json.dumps(
                dict(controller=name, task=task, step=k, time=t, error=str(exc)), indent=2)+'\n')
            raise
        elapsed = (time.perf_counter_ns()-started)*1e-9
        command = np.r_[wrench, torque[:4]]
        lower = np.r_[controller.blue.u_min, controller.arm_u_min[:4]]
        upper = np.r_[controller.blue.u_max, controller.arm_u_max[:4]]
        maximum_command_bound_violation = max(maximum_command_bound_violation,
                                              float(np.max(lower-command)), float(np.max(command-upper)))
        thruster = np.clip(plant.allocator@wrench, -30., 30.)
        actuator = np.r_[thruster, torque[:4]]
        realized = plant.allocation@thruster
        maximum_allocation_error = max(maximum_allocation_error, float(np.max(abs(realized-wrench))))
        pose = inputs['vehicle']['state'][:6]
        actual_tool = tool_pose_from_sample(dict(pose=pose, q=x[7:11]), fk,
            controller.arm_params.base_T0_new, controller.arm_params.tipOffset)
        desired_tool = tool_pose_from_sample(ref, fk, controller.arm_params.base_T0_new,
                                             controller.arm_params.tipOffset)
        errors = np.r_[np.linalg.norm(actual_tool[:3]-desired_tool[:3]),
            rotation_error(actual_tool[3:], desired_tool[3:]),
            np.linalg.norm(pose[:3]-ref['pose'][:3]), rotation_error(pose[3:], ref['pose'][3:]),
            x[7:11]-ref['q'][:4]]
        diag = controller.last_diagnostics
        V, decay = float(diag['lyapunov'].item()), diag['decrease_residual'].ravel()
        for key, value in dict(time=t, state=x.copy(), reference_pose=ref['pose'], reference_q=ref['q'],
                reference_velocity=np.r_[ref['body_vel'], ref['dq']],
                reference_acceleration=np.r_[ref['body_acc'], ref['ddq']],
                tool_pose=actual_tool, reference_tool_pose=desired_tool,
                command=command, actuator=actuator, realized_wrench=realized, errors=errors,
                runtime_seconds=elapsed, lyapunov=V, decrease_residual=decay).items():
            records[key].append(value)
        x = plant.step(x, actuator)
    data = {key: np.asarray(value) for key, value in records.items()}
    data['terminal_state'] = x
    stem = task+'-'+name
    np.savez_compressed(output/(stem+'.npz'), **data)
    e, timing = data['errors'], data['runtime_seconds']
    labels = ['tool_position_m', 'tool_orientation_rad', 'vehicle_position_m', 'vehicle_orientation_rad']
    row = dict(controller=name, task=task, seconds=seconds, rate_hz=rate, steps=len(e),
               wall_seconds=time.perf_counter()-began,
               rms={label: float(np.sqrt(np.mean(e[:, i]**2))) for i, label in enumerate(labels)},
               joint_rms_rad=np.sqrt(np.mean(e[:, 4:]**2, axis=0)).tolist(),
               final_error=e[-1].tolist(),
               normalized_effort_squared_integral_s=float(np.sum((data['command']/bounds)**2)*plant.dt),
               control_runtime_ms=dict(median=float(np.median(timing)*1e3), p95=float(np.percentile(timing, 95)*1e3),
                                       maximum=float(max(timing)*1e3)),
               control_period_overruns=int(np.count_nonzero(timing > plant.dt)),
               maximum_command_bound_violation=maximum_command_bound_violation,
               maximum_allocation_error=maximum_allocation_error,
               equilibrium_acceleration_max=float(max(abs(acceleration))),
               controller_configuration=controller.configuration_snapshot(), raw_file=stem+'.npz')
    (output/(stem+'.json')).write_text(json.dumps(row, indent=2)+'\n')
    print(json.dumps({k: row[k] for k in ('controller', 'task', 'rms', 'control_runtime_ms')}), flush=True)
    return row


def plots(output, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    for task in sorted({row['task'] for row in trials}):
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.))
        for row in [r for r in trials if r['task'] == task]:
            with np.load(output/row['raw_file']) as d:
                values = [d['errors'][:, 0], d['errors'][:, 2], np.linalg.norm(d['errors'][:, 4:], axis=1),
                          d['errors'][:, 1], d['errors'][:, 3], d['lyapunov']]
                for ax, y in zip(axes.ravel(), values):
                    ax.plot(d['time'], y, label={'OursQPOASES': 'Unified qpOASES',
                            'OursIPOPT': 'Unified IPOPT'}[row['controller']],
                            linestyle='-' if row['controller'] == 'OursQPOASES' else '--', linewidth=1.2)
        for ax, title in zip(axes.ravel(), ['Tool position error (m)', 'Vehicle position error (m)',
                'Joint error norm (rad)', 'Tool orientation error (rad)', 'Vehicle orientation error (rad)', 'Lyapunov function']):
            ax.set(title=title, xlabel='Time (s)'); ax.grid(alpha=.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False)
        fig.subplots_adjust(left=.08, right=.98, bottom=.10, top=.86, wspace=.4, hspace=.55)
        fig.savefig(output/(task+'.pdf'), bbox_inches='tight', pad_inches=.04)
        fig.savefig(output/(task+'.png'), dpi=180, bbox_inches='tight', pad_inches=.04)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--rate', type=float, default=150.)
    parser.add_argument('--integration-step', type=float, default=.01/30)
    parser.add_argument('--controller', choices=tuple(CONTROLLERS), action='append')
    parser.add_argument('--task', choices=('point_to_point', 'tracking'), action='append')
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in (args.seconds, args.rate, args.integration_step)):
        parser.error('duration, rate and integration step must be finite and positive')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output/'results.json').exists():
        parser.error('output already contains a run; choose a new directory')
    profile_path = ROOT/'resource/dynamics_profiles/dory_alpha.json'
    profile = json.loads(profile_path.read_text())
    plant = SourcePlant(args.models.resolve(), output, profile, args.rate, args.integration_step)
    fk = load_forward_kinematics(ROOT/'resource')
    result = dict(schema='simlab.unified_controller_evaluation.v1', casadi_version=ca.__version__,
        formulation='Original vehicle and arm Lyapunov conditions preserved in one QP; no summed-condition substitution',
        plant='source unlocked independent vehicle and arm dynamics; no EKF, disturbances, or motor locks',
        frames='NED position and quaternion WXYZ; FRD twist; edcb joint order; tool errors in NWU',
        grasper='held at constant reference; excluded from the plant and Lyapunov metrics',
        seed=None, deterministic=True, integration_step_s=plant.dt/plant.elements,
        controller_period_s=plant.dt, profile_sha256=plant.model.sha256,
        profile=profile, tool_error_columns=['position_m', 'orientation_rad'],
        error_columns=['tool_position_m', 'tool_orientation_rad', 'vehicle_position_m',
                       'vehicle_orientation_rad', 'joint_e_rad', 'joint_d_rad', 'joint_c_rad', 'joint_b_rad'],
        timing='warmed desktop wall time of the production adapter call; not a hard real-time guarantee',
        source_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            [Path(__file__).resolve(), args.models/'actuated_step.casadi',
             args.models/'actuated_derivatives.casadi', profile_path]}, trials=[])
    for task in args.task or ('point_to_point', 'tracking'):
        for controller in args.controller or CONTROLLERS:
            result['trials'].append(run(controller, task, args.seconds, args.rate, plant, fk, output))
            (output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    with (output/'metrics.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'controller', 'tool_position_rms_m', 'tool_orientation_rms_rad',
                         'vehicle_position_rms_m', 'vehicle_orientation_rms_rad', 'control_p95_ms'])
        for row in result['trials']:
            writer.writerow([row['task'], row['controller'], *row['rms'].values(), row['control_runtime_ms']['p95']])
    plots(output, result['trials'])


if __name__ == '__main__':
    main()
