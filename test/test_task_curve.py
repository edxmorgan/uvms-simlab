"""Independent FK, derivative and transport invariants for source task curves."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from simlab.motion_planning.kinematics.forward import load_forward_kinematics
from simlab.motion_planning.trajectory_generators.task_curve import (
    TaskCurveTrajectory, load_task_curve_assets, source_configuration)
from simlab.motion_planning.whole_body import WholeBodyLimits


RESOURCE = Path(__file__).resolve().parents[1]/'resource'


@pytest.fixture(scope='module')
def assets():
    return load_task_curve_assets(str(RESOURCE))


def test_mixed_source_exports_are_rejected_before_use(assets):
    import casadi as ca
    from simlab.motion_planning.trajectory_generators.task_curve import validate_task_curve_source
    actual = load_forward_kinematics(RESOURCE)
    validate_task_curve_source(assets.task_curve, actual)
    value = ca.MX.sym('different_geometry', 1)
    changed = ca.Function(actual.name(), [value], [value+1])
    with pytest.raises(ValueError, match='exports differ'):
        validate_task_curve_source(assets.task_curve, changed)


def limits():
    return WholeBodyLimits([[-10,10]]*3+[[.01,5.7]]*4,
        [.15]*3+[.2]*3+[.3]*4,[.1]*3+[.2]*3+[.5]*4,
        tuple(f'actuator{i}' for i in range(12)),[[-30,30]]*12,
        jerk_limits=[1.]*10,max_vehicle_tilt=.1745).validate(4)


def tool(configuration, assets):
    xyz_rpy = np.r_[configuration[:3],Rotation.from_quat(configuration[[4,5,6,3]]).as_euler('xyz')]
    fk = load_forward_kinematics(RESOURCE)
    return np.asarray(fk(configuration[7:],assets.geometry['base_pose'],xyz_rpy,
        assets.geometry['tip_offset'])[-1]).ravel()


def recorded_curve(assets):
    initial = np.array([.7377862573408831,.023711176035059234,-.8912867090952298,
        .022210747029671886,8.983554307746288e-06,1.69775045182341e-05,-.9997533107459282,
        3.1327610373108388,1.9052663826014866,2.4639284518708795,5.215017020208776])
    final = np.array([.825281030212556,.02916041450204606,-1.0662534858565604,
        .023392119984353442,8.197278024235644e-05,5.737786975897876e-06,-.9997263635466351,
        3.14159185544838,1.6840027351360658,3.1554670555690447,5.2376454135482975])
    a,b = tool(initial,assets),tool(final,assets)
    curve = TaskCurveTrajectory.from_states(a,initial[7:],b,final[7:],assets,limits(),
        position_constraint=dict(center=b[:3],radius=.01))
    return curve,initial,final,a,b


def test_recorded_curve_preserves_tool_region_between_knots(assets):
    curve,initial,final,a,b = recorded_curve(assets)
    np.testing.assert_allclose(curve.configurations[[0,-1]],[initial,final],atol=1e-12)
    assert curve.duration<5.
    for s in np.linspace(0,1,101):
        actual = tool(curve.configuration_at(0,float(s)),assets)
        np.testing.assert_allclose(actual[:3],(1-s)*a[:3]+s*b[:3],atol=2e-13)
        assert np.linalg.norm(actual[:3]-b[:3]) <= .01
    # Full-configuration chord interpolation is a different curve and violates
    # this request. This regression prevents replacing the source evaluator.
    midpoint = .5*(initial+final)
    midpoint[3:7] /= np.linalg.norm(midpoint[3:7])
    assert np.linalg.norm(tool(midpoint,assets)[:3]-b[:3])>.01


def test_source_body_derivatives_match_differentiated_issued_reference(assets):
    curve,*_ = recorded_curve(assets)
    t,h = .37*curve.duration,1e-5
    before,at,after = (curve.sample(t+x) for x in (-h,0,h))
    sign = np.array([1.,-1.,-1.])
    rotation = Rotation.from_quat(at.vehicle_pose[[4,5,6,3]])
    world_velocity = (after.vehicle_pose[:3]-before.vehicle_pose[:3])/(2*h)
    np.testing.assert_allclose(rotation.inv().apply(world_velocity)*sign,
        at.body_velocity[:3],atol=1e-8,rtol=1e-7)
    np.testing.assert_allclose((after.body_velocity-before.body_velocity)/(2*h),
        at.body_acceleration,atol=1e-8,rtol=1e-6)
    np.testing.assert_allclose((after.arm_position-before.arm_position)/(2*h),
        at.arm_velocity,atol=1e-8)


def test_certified_interval_timing_bounds_cover_dense_source_derivatives(assets):
    curve,*_ = recorded_curve(assets)
    for t in np.linspace(0,curve.duration,1001):
        row=curve.sample(float(t))
        assert np.all(np.abs(np.r_[row.body_velocity,row.arm_velocity])<=limits().velocity_limits)
        assert np.all(np.abs(np.r_[row.body_acceleration,row.arm_acceleration])<=limits().acceleration_limits)
        u=t/curve.duration
        s=u**3*(10+u*(-15+6*u))
        ds=30*u*u*(1-u)**2/curve.duration
        dds=60*u*(1-u)*(1-2*u)/curve.duration**2
        ddds=60*(1-6*u+6*u*u)/curve.duration**3
        _,b1,b2,b3,_=[np.asarray(value).ravel() for value in curve._evaluate(0,float(s))]
        assert np.all(np.abs(b3*ds**3+3*b2*ds*dds+b1*ddds)<=limits().jerk_limits)


@pytest.mark.parametrize('offset',[-1e-10,0.,1e-10])
def test_source_path_jets_finite_across_first_arm_joint_pi(assets,offset):
    a=np.r_[[.3,.01,-1.3],[1.,0.,0.,0.],[np.pi+offset,1.5,2.3,5.2]]
    b=a.copy(); b[7]+=1e-5; b[8:]+=[.2,-.1,.01]
    curve=TaskCurveTrajectory.from_task_path([a,b],assets,durations=[1.])
    for s in (0.,.5,1.):
        assert all(np.isfinite(np.asarray(value)).all() for value in curve._evaluate(0,s))


def test_roundtrip_retiming_and_read_only_geometry(assets):
    curve,*_ = recorded_curve(assets)
    restored=TaskCurveTrajectory.from_payload(curve.as_payload(),resource_directory=RESOURCE)
    for t in np.linspace(0,curve.duration,11):
        np.testing.assert_array_equal(curve.sample(t).vehicle_pose,restored.sample(t).vehicle_pose)
    slower=curve.scaled(2.)
    original,retimed=curve.sample(.3*curve.duration),slower.sample(.3*slower.duration)
    np.testing.assert_array_equal(original.vehicle_pose,retimed.vehicle_pose)
    np.testing.assert_allclose(original.body_velocity,retimed.body_velocity*2)
    np.testing.assert_allclose(original.body_acceleration,retimed.body_acceleration*4)
    with pytest.raises(ValueError):
        curve.task_nodes[0,0]=0.
    for t in (0.,curve.duration):
        assert np.count_nonzero(curve.sample(t).body_velocity)==0
        assert np.count_nonzero(curve.sample(t).arm_velocity)==0


def test_transport_rejects_mismatched_mount_and_outside_region(assets):
    curve,*_ = recorded_curve(assets)
    geometry=dict(assets.geometry); geometry['base_pose']=list(geometry['base_pose'])
    geometry['base_pose'][0]+=.01
    with pytest.raises(ValueError,match='source export or mounting'):
        TaskCurveTrajectory.from_payload(curve.as_payload(),SimpleNamespace(task_curve=assets.task_curve,geometry=geometry))
    payload=curve.as_payload();payload['position_constraint']['radius']=.001
    with pytest.raises(ValueError,match='position region'):
        TaskCurveTrajectory.from_payload(payload,assets)


def test_concatenated_task_edges_keep_identical_continuous_geometry(assets):
    curve,*_ = recorded_curve(assets)
    first=TaskCurveTrajectory.from_task_path(curve.task_nodes,assets,durations=[2.])
    # Reversed traversal is a separate directed curve and can have independent timing.
    second=TaskCurveTrajectory.from_task_path(curve.task_nodes[::-1],assets,durations=[3.])
    combined=TaskCurveTrajectory.concatenate([first,second])
    for t in np.linspace(0,5,21):
        expected=first.sample(t) if t<=2 else second.sample(t-2)
        np.testing.assert_allclose(combined.sample(t).vehicle_pose,expected.vehicle_pose,atol=1e-14)
    invalid=curve.task_nodes[0].copy();invalid[3:7]*=2
    with pytest.raises(ValueError,match='unit WXYZ'):
        source_configuration(invalid,assets)


@pytest.mark.parametrize('slot', [0, 7])
def test_concatenation_does_not_refit_a_nearby_unvalidated_boundary(assets, slot):
    curve,*_ = recorded_curve(assets)
    first = TaskCurveTrajectory.from_task_path(curve.task_nodes, assets, durations=[2.])
    rows = curve.task_nodes[::-1].copy()
    rows[0, slot] += 5e-12
    second = TaskCurveTrajectory.from_task_path(rows, assets, durations=[3.])
    with pytest.raises(ValueError, match='exact boundary'):
        TaskCurveTrajectory.concatenate([first, second])


def test_concatenation_accepts_same_rotation_with_opposite_quaternion_sign(assets):
    curve,*_ = recorded_curve(assets)
    first = TaskCurveTrajectory.from_task_path(curve.task_nodes, assets, durations=[2.])
    rows = curve.task_nodes[::-1].copy()
    rows[:, 3:7] *= -1
    second = TaskCurveTrajectory.from_task_path(rows, assets, durations=[3.])
    combined = TaskCurveTrajectory.concatenate([first, second])
    for t in np.linspace(0., combined.duration, 41):
        expected = first.sample(float(t)) if t <= 2. else second.sample(float(t-2.))
        actual = combined.sample(float(t))
        np.testing.assert_allclose(actual.vehicle_pose[:3], expected.vehicle_pose[:3], atol=2e-14)
        assert abs(np.dot(actual.vehicle_pose[3:], expected.vehicle_pose[3:])) == pytest.approx(1.)
        np.testing.assert_allclose(actual.body_velocity, expected.body_velocity, atol=2e-14)


def test_derivative_nan_fails_before_installing_a_short_timeline(assets):
    import casadi as ca
    class BrokenKernel:
        def __getattr__(self, name):
            return getattr(assets.task_curve, name)

        def serialize(self):
            return assets.task_curve.serialize()

        def get_function(self,name):
            return assets.task_curve.get_function(name)

        def __call__(self, progress, *args):
            result=list(assets.task_curve(progress,*args))
            if isinstance(progress, ca.MX):
                result[2]=ca.if_else(progress>0, ca.DM(np.full((10,1),np.nan)), result[2])
            elif np.any(np.asarray(progress)>0):
                result[2]=np.full(np.asarray(result[2]).shape,np.nan)
            return result
    source=SimpleNamespace(task_curve=BrokenKernel(),geometry=assets.geometry)
    curve,*_=recorded_curve(assets)
    with pytest.raises(ValueError,match='nonfinite'):
        TaskCurveTrajectory.from_task_path(curve.task_nodes,source,limits())


def test_cached_assets_and_bound_geometry_cannot_be_mutated(assets):
    curve,*_=recorded_curve(assets)
    with pytest.raises(TypeError):
        assets.geometry['base_pose']=(0.,)*6
    with pytest.raises(ValueError):
        curve._mount[0]=99.


def test_fixed_arm_exact_swept_position_bounds_cover_interior_extrema(assets):
    start=np.r_[[.3,0.,-1.],[1.,0.,0.,0.],[np.pi,1.4,2.,5.2]]
    end=start.copy();end[3:7]=Rotation.from_euler('z',2.7).as_quat()[[3,0,1,2]]
    curve=TaskCurveTrajectory.from_task_path([start,end],assets,durations=[1.])
    bounds=curve.constant_arm_position_bounds(0)
    points=np.array([curve.configuration_at(0,float(s))[:3] for s in np.linspace(0,1,1001)])
    assert np.all(points>=bounds[:,0]-1e-12)
    assert np.all(points<=bounds[:,1]+1e-12)
    np.testing.assert_allclose(bounds[:,0],points.min(axis=0),atol=1e-6)
    np.testing.assert_allclose(bounds[:,1],points.max(axis=0),atol=1e-6)
    altered=end.copy();altered[8]+=.01
    variable=TaskCurveTrajectory.from_task_path([start,altered],assets,durations=[1.])
    assert variable.constant_arm_position_bounds(0) is None


def test_lazy_timing_lower_bound_is_necessary_not_installed_timing(assets):
    curve,*_=recorded_curve(assets)
    raw=TaskCurveTrajectory.from_task_path(curve.task_nodes,assets,durations=[1.])
    before=raw.durations.copy()
    lower=raw.timing_lower_bound(limits())
    assert 0.<lower<=curve.duration
    np.testing.assert_array_equal(raw.durations,before)
    slower=curve.scaled(2.)
    assert slower.timing_lower_bound(limits())==pytest.approx(lower)


def test_vehicle_geodesic_coordinates_arm_inside_fixed_tool_region(assets):
    arm0=np.array([np.pi,1.,1.5,2.1])
    arm1=np.array([np.pi,2.,.8,5.2])
    initial=np.r_[[0.,0.,-2.],[1.,0.,0.,0.],arm0]
    final=np.r_[[0.,0.,-2.],Rotation.from_euler('z',np.pi).as_quat()[[3,0,1,2]],arm1]
    a,b=tool(initial,assets),tool(final,assets)
    b[:3]=a[:3]
    region=dict(center=a[:3],radius=.01)
    guide=TaskCurveTrajectory.from_states(a,arm0,b,arm1,assets,durations=[1.],
        orientation_mode='vehicle',position_constraint=region)
    tool_guide=guide.with_orientation_mode('tool')
    assert guide.vehicle_rotation_is_geodesic(0)
    assert not tool_guide.vehicle_rotation_is_geodesic(0)
    source_angular=guide.path_jet_at(0,0.)[1][3:6]
    tool_tilts=[]
    for s in np.linspace(0,1,101):
        q,b1,b2,b3=guide.path_jet_at(0,float(s))
        np.testing.assert_allclose(tool(q,assets)[:3],a[:3],atol=2e-13)
        rotation=Rotation.from_quat(q[[4,5,6,3]])
        assert np.arccos(np.clip(rotation.as_matrix()[2,2],-1.,1.))<1e-7
        np.testing.assert_allclose(b1[3:6],source_angular,atol=1e-11)
        np.testing.assert_allclose(b2[3:6],0.,atol=1e-10)
        np.testing.assert_allclose(b3[3:6],0.,atol=1e-10)
        other=tool_guide.configuration_at(0,float(s))
        tool_tilts.append(np.arccos(np.clip(Rotation.from_quat(other[[4,5,6,3]]).as_matrix()[2,2],-1.,1.)))
    assert np.max(np.abs(tool_tilts))>.5
    np.testing.assert_allclose(guide.configurations[[0,-1]],tool_guide.configurations[[0,-1]],atol=1e-12)


def test_exact_pi_guides_keep_their_selected_source_arc_and_swept_bounds(assets):
    a=np.array([0.,0.,-2.,-.16308544215156978,.6292572225733932,
        -.7593294635343574,-.029278869617376316])
    b=np.array([0.,0.,-2.,.13488971043568818,.7751401885763644,
        .6152764937831731,-.04896213098160465])
    arm=np.array([3.1,.7,.4,2.1])
    curves=[TaskCurveTrajectory.from_states(a,arm,b,arm,assets,durations=[1.],orientation_mode=mode)
            for mode in ('tool','vehicle')]
    maximum=[]
    for curve in curves:
        bounds=curve.constant_arm_position_bounds(0)
        positions=[];tilts=[]
        for s in np.linspace(0,1,501):
            q=curve.configuration_at(0,float(s));positions.append(q[:3])
            tilts.append(np.arccos(np.clip(Rotation.from_quat(q[[4,5,6,3]]).as_matrix()[2,2],-1.,1.)))
        points=np.asarray(positions)
        assert np.all(points>=bounds[:,0]-1e-12)
        assert np.all(points<=bounds[:,1]+1e-12)
        maximum.append(max(tilts))
    assert maximum[0]>np.deg2rad(10.)
    assert maximum[1]<np.deg2rad(10.)
    assert np.linalg.norm(curves[0].configuration_at(0,.5)[:3]-curves[1].configuration_at(0,.5)[:3])>.01


def test_mixed_orientation_guides_survive_transport_scaling_and_concatenation(assets):
    curve,*_=recorded_curve(assets)
    first=TaskCurveTrajectory.from_task_path(curve.task_nodes,assets,durations=[2.],
        orientation_mode='tool',position_constraint=curve.position_constraint)
    second=TaskCurveTrajectory.from_task_path(curve.task_nodes[::-1],assets,durations=[3.],
        orientation_mode='vehicle',position_constraint=curve.position_constraint)
    combined=TaskCurveTrajectory.concatenate([first,second])
    assert combined.orientation_modes==('tool','vehicle')
    restored=TaskCurveTrajectory.from_payload(combined.as_payload(),assets)
    scaled=restored.scaled(2.)
    assert scaled.orientation_modes==combined.orientation_modes
    assert restored.retimed([1.,4.]).orientation_modes==combined.orientation_modes
    for t in np.linspace(0,combined.duration,31):
        np.testing.assert_allclose(combined.sample(float(t)).vehicle_pose,
            restored.sample(float(t)).vehicle_pose,atol=1e-14)
        np.testing.assert_allclose(combined.sample(float(t)).vehicle_pose,
            scaled.sample(float(2*t)).vehicle_pose,atol=1e-14)
    payload=combined.as_payload();payload['type']='simlab.source_task_curve.v1'
    with pytest.raises(ValueError,match='Unsupported'):
        TaskCurveTrajectory.from_payload(payload,assets)
    payload=combined.as_payload();del payload['orientation_modes']
    with pytest.raises(ValueError,match='Unsupported'):
        TaskCurveTrajectory.from_payload(payload,assets)
    payload=combined.as_payload();payload['orientation_modes']=['tool','unknown']
    with pytest.raises(ValueError,match='orientation guides'):
        TaskCurveTrajectory.from_payload(payload,assets)


def test_timing_budget_cancels_without_installing_a_partial_timeline(assets):
    curve,*_=recorded_curve(assets)
    raw=TaskCurveTrajectory.from_task_path(curve.task_nodes,assets,durations=[1.],orientation_mode='vehicle')
    calls=[]
    def check():
        calls.append(True)
        if len(calls)==4:
            raise ValueError('test timing deadline')
    with pytest.raises(ValueError,match='test timing deadline'):
        raw.timed(limits(),check_budget=check)
    assert len(calls)==4
    np.testing.assert_array_equal(raw.durations,[1.])


def test_native_batch_samples_match_scalar_across_mixed_guides_and_boundaries(assets):
    curve,*_=recorded_curve(assets)
    first=TaskCurveTrajectory.from_task_path(curve.task_nodes,assets,durations=[2.],orientation_mode='tool')
    second=TaskCurveTrajectory.from_task_path(curve.task_nodes[::-1],assets,durations=[3.],orientation_mode='vehicle')
    combined=TaskCurveTrajectory.concatenate([first,second])
    times=np.array([5.,0.,2.,.1,2.,4.8,1.,0.,2.000001,1.999999])
    rows=combined.sample_many(times)
    assert len(rows)==len(times)
    for t,reference in zip(times,rows):
        scalar=combined.sample(float(t))
        for name in scalar.__dataclass_fields__:
            np.testing.assert_allclose(getattr(reference,name),getattr(scalar,name),atol=1e-13,rtol=1e-13)
    assert combined.sample_many([])==[]
    for invalid in ([-.1],[5.000001],[np.nan],[np.inf],[[0.,1.]],np.array(0.)):
        with pytest.raises(ValueError,match='trajectory domain'):
            combined.sample_many(invalid)


def test_prepared_guide_projections_match_canonical_graph_at_rotation_boundaries(assets):
    from simlab.motion_planning.trajectory_generators.task_curve import _curve_functions
    prepared = _curve_functions(assets.task_curve)
    assert prepared is _curve_functions(assets.task_curve)
    arm0 = np.array([3.1, .7, .4, 2.1])
    arm1 = np.array([3.14, 1.8, 3.1, 5.2])
    a = np.array([.2, -.1, -2., 1., 0., 0., 0.])
    mount, tip = assets.geometry['base_pose'], assets.geometry['tip_offset']
    axis = np.array([.3, -.7, .2]); axis /= np.linalg.norm(axis)
    for angle in (0., 1e-12, np.pi-1e-12, np.pi, np.pi+1e-12):
        q = Rotation.from_rotvec(axis*angle).as_quat()
        b = np.r_[a[:3]+[.001, -.002, .003], q[3], q[:3]]
        for sign in (1., -1.):
            b[3:] *= sign
            for guide in (0., 1.):
                for progress in (.37, np.linspace(0., 1., 64)[None, :]):
                    args = (progress, a, b, arm0, arm1, mount, tip, guide)
                    for name, projection in zip(('task_curve_geometry','task_curve_reference','source_task_curve'), prepared):
                        source = (assets.task_curve if name == 'source_task_curve' else
                                  assets.task_curve.get_function(name))
                        expected = source(*args)
                        actual = projection(*args)
                        for value, reference in zip(actual, expected):
                            assert np.isfinite(np.asarray(value)).all()
                            np.testing.assert_allclose(value, reference, rtol=2e-12, atol=2e-12)


def test_prepared_projections_reject_stale_signatures(assets):
    import casadi as ca
    from simlab.motion_planning.trajectory_generators.task_curve import _curve_functions
    class StaleExport:
        def get_function(self, name):
            x = ca.MX.sym('x')
            return ca.Function(name, [x], [x])
    with pytest.raises(ValueError, match='projection signature'):
        _curve_functions(StaleExport())
    with pytest.raises(ValueError, match='guide'):
        _curve_functions(assets.task_curve)[0](0., *([np.zeros(7)]*2),
            *([np.zeros(4)]*2), *([np.zeros(6)]*2), .5)
