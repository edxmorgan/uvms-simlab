"""Regression checks for reachable-box optimization and consistent references."""
from unittest.mock import Mock
import numpy as np
from scipy.spatial.transform import Rotation
from simlab.controllers.oges_combined import OgesCombinedController
from simlab.replay_reference_curve import ReplayReferenceCurve
from test_combined_oges import inputs,evaluate
from simlab.lyapunov_observation import observed_intervals


def controller():
    node=Mock();node.get_parameter.return_value.value=''
    return OgesCombinedController(node,4,'robot_1_')


def test_slew_bound_is_inside_both_optimization_stages_and_resets():
    c=controller();args=inputs()
    c.apply_gains(dict(vehicle_slew_rate=[12.]*6,arm_slew_rate=[2.]*4))
    c._previous_effort=np.zeros(10)
    evaluate(c,args)
    recorded=c.last_evaluation['inputs'];u=c.last_evaluation['command'][:10]
    rate=np.r_[[12.]*6,[2.]*4]
    np.testing.assert_allclose(recorded['lower'][:10],-rate*args['dt'])
    np.testing.assert_allclose(recorded['upper'][:10],rate*args['dt'])
    assert np.all(abs(u)<=rate*args['dt']+1e-8)
    np.testing.assert_array_less(c.last_diagnostics['decrease_residual'].ravel()-c.last_diagnostics['minimum_violation'].ravel(),1e-6)
    old=u.copy();evaluate(c,args)
    assert np.all(abs(c.last_evaluation['command'][:10]-old)<=rate*args['dt']+1e-8)
    c.reset_controller_state();assert c._previous_effort is None


def test_power_penalty_does_not_change_first_stage_or_decrease_conditions():
    c=controller();args=inputs();evaluate(c,args)
    old=c.last_evaluation['command'][:10].copy();delta=c.last_diagnostics['minimum_violation'].copy()
    velocity=np.r_[args['vehicle']['state'][6:],args['arm']['q_dot'][:4]]
    c.apply_gains(dict(power_penalty=500.));evaluate(c,args)
    new=c.last_evaluation['command'][:10]
    np.testing.assert_allclose(c.last_diagnostics['minimum_violation'],delta,atol=1e-8)
    assert np.sum((new*velocity)**2)<=np.sum((old*velocity)**2)+1e-7
    assert np.all(c.last_diagnostics['decrease_residual'].ravel()<=delta.ravel()+1e-6)


def test_curve_derivatives_match_independent_pose_and_joint_steps(tmp_path):
    t=np.linspace(0,4,15)
    position=np.column_stack([.2*np.sin(t),.1*np.cos(t),t*.03])
    joint=np.column_stack([.1*np.sin(t+j) for j in range(5)])
    rotation=Rotation.from_euler('xyz',np.column_stack([.1*np.sin(t),.15*np.cos(t),.3*t]))
    file=tmp_path/'curve.npz';np.savez(file,time_sec=t,position_ned=position,joint_position=joint,quaternion_xyzw=rotation.as_quat())
    curve=ReplayReferenceCurve(file);h=1e-5
    for x in np.linspace(.3,3.7,20):
        p,v,a,q,dq,ddq=curve.sample(x);plus=curve.sample(x+h);minus=curve.sample(x-h)
        R=Rotation.from_euler('xyz',p[3:])
        np.testing.assert_allclose((plus[0][:3]-minus[0][:3])/(2*h),R.apply(v[:3]),atol=1e-8)
        Rp=Rotation.from_euler('xyz',plus[0][3:]);Rm=Rotation.from_euler('xyz',minus[0][3:])
        np.testing.assert_allclose((Rm.inv()*Rp).as_rotvec()/(2*h),v[3:],atol=1e-8)
        np.testing.assert_allclose((plus[1]-minus[1])/(2*h),a,atol=1e-7)
        np.testing.assert_allclose((plus[3]-minus[3])/(2*h),dq,atol=1e-8)
        np.testing.assert_allclose((plus[4]-minus[4])/(2*h),ddq,atol=1e-7)


def test_observed_interval_change_closes_on_irregular_time_grid():
    t=np.array([0.,.007,.012,.022,.029])
    V=np.column_stack([np.exp(-t),2*np.exp(-2*t)])
    result=observed_intervals(t,V,.1*V)
    np.testing.assert_allclose(result['observed_change'],V[-1]-V[0],atol=1e-15)
    np.testing.assert_allclose(result['integrated_mean_rate'],V[-1]-V[0],atol=1e-15)
    np.testing.assert_allclose(result['fraction_met'],[1,1])


def test_slew_does_not_publish_full_configuration_each_tick():
    from simlab.lyapunov_diagnostics import LyapunovRecorder
    c=controller();c.apply_gains(dict(vehicle_slew_rate=[10.]*6,arm_slew_rate=[2.]*4))
    node=Mock();node.create_publisher.side_effect=[Mock(),Mock()]
    recorder=LyapunovRecorder(node,'robot_1_')
    for i in range(3):
        evaluate(c,inputs())
        recorder.publish(c,c.last_evaluation,control_stamp_ns=i,feedback_stamp_ns=i,
            command_stamp_ns=i,interval_sec=.01,published_command=c.last_evaluation['command'])
    assert recorder.configuration_publisher.publish.call_count==1
    assert recorder.publisher.publish.call_count==3


def test_reference_acceleration_transport_matches_independent_rotation_steps():
    from simlab.controllers.oges_combined import reference_acceleration_in_current_body
    R=Rotation.from_euler('xyz',[.2,-.3,.4]).as_matrix()
    Rd=Rotation.from_euler('xyz',[-.15,.1,.7]).as_matrix()
    omega=np.array([.3,-.2,.1]);desired=np.array([.2,-.1,.05,-.1,.25,.2])
    acceleration=np.array([.03,-.02,.01,.04,-.01,.03]);h=1e-6
    def transported(sign):
        current=R@Rotation.from_rotvec(sign*h*omega).as_matrix()
        target=Rd@Rotation.from_rotvec(sign*h*desired[3:]).as_matrix()
        twist=desired+sign*h*acceleration;T=current.T@target
        return np.r_[T@twist[:3],T@twist[3:]]
    expected=(transported(1)-transported(-1))/(2*h)
    np.testing.assert_allclose(reference_acceleration_in_current_body(
        R,Rd,omega,desired,acceleration),expected,atol=1e-9)


def test_tracking_feedforward_removes_acceleration_mismatch_at_exact_reference():
    c=controller();a=inputs();a['vehicle']['target_pos']=a['vehicle']['state'][:6].copy()
    a['vehicle']['target_vel']=a['vehicle']['state'][6:].copy()
    a['arm']['q_ref']=a['arm']['q'].copy();a['arm']['dq_ref']=a['arm']['q_dot'].copy()
    c.apply_gains(dict(reference_acceleration_feedforward=1.));evaluate(c,a)
    args=c.last_evaluation['inputs']
    expected=args['modeled_effort']+args['mass']@np.r_[a['vehicle']['target_acc'],a['arm']['ddq_ref'][:4]]
    np.testing.assert_allclose(c.last_evaluation['command'][:10],expected,atol=1e-7)
    np.testing.assert_allclose(c.last_diagnostics['minimum_violation'],0.,atol=1e-10)


def test_feedforward_changes_only_second_stage_and_composes_with_power_penalty():
    c=controller();a=inputs();evaluate(c,a);delta=c.last_diagnostics['minimum_violation'].copy()
    c.apply_gains(dict(reference_acceleration_feedforward=1.));evaluate(c,a)
    inputs_ff=c.last_evaluation['inputs'];offset=inputs_ff['preferred_offset'].copy()
    np.testing.assert_allclose(c.last_diagnostics['minimum_violation'],delta,atol=1e-9)
    c.apply_gains(dict(power_penalty=10.));evaluate(c,a);combined=c.last_evaluation['inputs']
    R=Rotation.from_euler('xyz',a['vehicle']['state'][3:6]).as_matrix()
    Rd=Rotation.from_euler('xyz',a['vehicle']['target_pos'][3:]).as_matrix();T=R.T@Rd
    desired=np.r_[T@a['vehicle']['target_vel'][:3],T@a['vehicle']['target_vel'][3:]]
    base=combined['modeled_effort']-np.r_[combined['vehicle_damping']@(a['vehicle']['state'][6:]-desired),np.zeros(4)]
    expected=np.linalg.solve(combined['effort_metric'],inputs_ff['effort_metric']@(base+offset))
    np.testing.assert_allclose(base+combined['preferred_offset'],expected,atol=1e-10)
    np.testing.assert_allclose(c.last_diagnostics['minimum_violation'],delta,atol=1e-9)


def test_feedforward_tuning_publishes_one_new_configuration_revision():
    from simlab.lyapunov_diagnostics import LyapunovRecorder
    c=controller();node=Mock();node.create_publisher.side_effect=[Mock(),Mock()]
    c.apply_gains(dict(reference_acceleration_feedforward=0.))
    recorder=LyapunovRecorder(node,'robot_1_')
    for i in range(3):
        if i==1:c.apply_gains(dict(reference_acceleration_feedforward=1.))
        evaluate(c,inputs());recorder.publish(c,c.last_evaluation,
            control_stamp_ns=i,feedback_stamp_ns=i,command_stamp_ns=i,interval_sec=.01,
            published_command=c.last_evaluation['command'])
    assert recorder.configuration_publisher.publish.call_count==2


def test_feedforward_backend_agreement_for_base_mean_and_aware_with_disturbance():
    from simlab.controllers.oges_combined import (
        OgesCombinedIpoptController, OgesCombinedMeanController,
        OgesCombinedMeanIpoptController, OgesCombinedAwareController,
        OgesCombinedAwareIpoptController)
    from test_oges_disturbance_modes import snapshot
    vehicle,arm=snapshot(),snapshot(True)
    feedback=dict(vehicle_disturbance=vehicle,arm_disturbance=arm,
                  control_time_ns=vehicle['posterior_stamp_ns']+200_000_000)
    for pair in [(OgesCombinedController,OgesCombinedIpoptController),
                 (OgesCombinedMeanController,OgesCombinedMeanIpoptController),
                 (OgesCombinedAwareController,OgesCombinedAwareIpoptController)]:
        controllers=[]
        for cls in pair:
            node=Mock();node.get_parameter.return_value.value=''
            c=cls(node,4,'robot_1_');c.apply_gains(dict(reference_acceleration_feedforward=1.));controllers.append(c)
        for seed in [102,103,104]:
            for c in controllers:evaluate(c,inputs(seed),feedback=feedback)
            np.testing.assert_allclose(controllers[0].last_evaluation['command'],
                controllers[1].last_evaluation['command'],atol=2e-7,rtol=2e-7)
            np.testing.assert_allclose(controllers[0].last_diagnostics['minimum_violation'],
                controllers[1].last_diagnostics['minimum_violation'],atol=2e-7,rtol=2e-7)
