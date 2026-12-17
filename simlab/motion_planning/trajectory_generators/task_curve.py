"""Source-decoded Cartesian task curves with one deterministic evaluator.

The tool-position ball is preserved geometrically, not by sampled waypoint IK.
All consumers evaluate the same serialized task nodes and source kernel.
"""
from functools import lru_cache
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation

from simlab.motion_planning.trajectory_generators.base import WholeBodyTrajectorySamplerTemplate
from simlab.motion_planning.whole_body import WholeBodyReference, finite_array


def _geometry(assets):
    return np.asarray(assets.geometry['base_pose'], float), np.asarray(assets.geometry['tip_offset'], float)


@dataclass(frozen=True)
class TaskCurveAssets:
    task_curve: object
    geometry: object


@lru_cache(maxsize=8)
def load_task_curve_assets(resource_directory):
    from simlab.controller_profiles import arm_model_configuration
    from simlab.motion_planning.kinematics.forward import load_forward_kinematics
    root = Path(resource_directory).resolve()
    kernel = ca.Function.load(str(root/'whole_body/task_curve.casadi'))
    if kernel.name() != 'source_task_curve' or kernel.n_in() != 8 or kernel.n_out() != 5:
        raise ValueError('Unsupported source task-curve export; regenerate the canonical model')
    prepare_task_curve_evaluators(kernel)
    _kernel_signature(kernel)
    validate_task_curve_source(kernel, load_forward_kinematics(root))
    geometry=arm_model_configuration(root)
    frozen=MappingProxyType(dict(
        base_pose=tuple(geometry['base_pose']),tip_offset=tuple(geometry['tip_offset']),
        joint_limits=tuple(tuple(pair) for pair in geometry['joint_limits'])))
    return TaskCurveAssets(kernel,frozen)


def validate_task_curve_source(kernel, forward):
    """Reject mixed generated exports before planning or issuing references."""
    dependencies = [function for function in kernel.find_functions()
                    if function.name() == forward.name()]
    if not dependencies or any(_kernel_signature(function) != _kernel_signature(forward)
                               for function in dependencies):
        raise ValueError('Task curve and forward kinematics exports differ; regenerate them together')


@lru_cache(maxsize=16)
def _kernel_signature(kernel):
    return sha256(kernel.serialize().encode('utf-8')).hexdigest()


@lru_cache(maxsize=16)
def _curve_functions(kernel):
    """Prepare all canonical guide projections once, when source assets load.

    Fixing the discrete guide before SX expansion removes the source graph's
    dynamic Switch interpreter from geometry, reference and timing queries. This is an
    algebraic representation of the same graph; the original export remains
    the source identity and the owner of all kinematic formulas.
    """
    try:
        functions = []
        for name in ('task_curve_geometry', 'task_curve_reference', 'source_task_curve'):
            source = kernel if name == 'source_task_curve' else kernel.get_function(name)
            input_sizes = (1, 7, 7, 4, 4, 6, 6, 1)
            output_sizes = ((11, 10, 10, 10, 1) if name == 'source_task_curve' else
                            (11, 10, 1 if name == 'task_curve_geometry' else 10))
            if (source.n_in() != 8 or source.n_out() != len(output_sizes)
                    or any(source.size_in(i) != (size, 1) for i, size in enumerate(input_sizes))
                    or any(source.size_out(i) != (size, 1) for i, size in enumerate(output_sizes))):
                raise ValueError('Unsupported source task-curve projection signature')
            arguments = [ca.MX.sym(source.name_in(i), source.sparsity_in(i)) for i in range(7)]
            guides = tuple(ca.Function(name+'_'+str(guide), arguments,
                source(*arguments, guide)).expand() for guide in (0, 1))
            functions.append(_GuideProjection(guides))
        return tuple(functions)
    except RuntimeError as error:
        raise ValueError('Source task-curve export is stale; regenerate the canonical model') from error


@dataclass(frozen=True)
class _GuideProjection:
    functions: tuple

    def __call__(self, *arguments):
        guide = float(arguments[-1])
        if guide not in (0., 1.):
            raise ValueError('Task curve guide must be tool or vehicle')
        return self.functions[int(guide)](*arguments[:-1])


def prepare_task_curve_evaluators(kernel):
    """Prepare every execution, geometry and timing guide at model loading."""
    _curve_functions(kernel)


def source_configuration(task_state, assets):
    """Decode tool XYZ/WXYZ + arm coordinates without constructing a timeline."""
    state = np.asarray(task_state, float)
    if state.shape != (11,) or not np.isfinite(state).all():
        raise ValueError('Task coordinates require finite tool XYZ/WXYZ and four arm positions')
    if not np.isclose(np.linalg.norm(state[3:7]),1.,atol=1e-8,rtol=0.):
        raise ValueError('Task orientation must be a unit WXYZ quaternion')
    mount, tip = _geometry(assets)
    result = np.asarray(_curve_functions(assets.task_curve)[0](0.,state[:7],state[:7],
        state[7:],state[7:],mount,tip,0.)[0]).ravel()
    if not np.isfinite(result).all():
        raise ValueError('Source task lift produced a nonfinite configuration')
    return result


def _progress(u):
    return u**3*(10.+u*(-15.+6.*u))


def _inverse_progress(s):
    low, high = np.zeros_like(s), np.ones_like(s)
    for _ in range(48):
        middle = .5*(low+high)
        below = _progress(middle) < s
        low, high = np.where(below,middle,low), np.where(below,high,middle)
    return .5*(low+high)


def _progress_derivative_bounds(edges):
    low, high = _inverse_progress(edges[:-1]), _inverse_progress(edges[1:])
    functions = (lambda u:30*u*u*(1-u)**2,
                 lambda u:60*u*(1-u)*(1-2*u),
                 lambda u:60*(1-6*u+6*u*u))
    critical = ((.5,), ((3-np.sqrt(3))/6,(3+np.sqrt(3))/6), (.5,))
    result = []
    for function, points in zip(functions,critical):
        bound = np.maximum(np.abs(function(low)),np.abs(function(high)))
        for point in points:
            bound = np.where((low<=point)&(point<=high),np.maximum(bound,abs(function(point))),bound)
        result.append(bound)
    return result


def _padded(values):
    return np.nextafter(np.asarray(values)*(1.+1e-11)+1e-12,np.inf)


class TaskCurveTrajectory(WholeBodyTrajectorySamplerTemplate):
    representation_type = 'simlab.source_task_curve.v2'

    def __init__(self, task_nodes, durations, assets, *, position_constraint=None, orientation_modes=None):
        nodes = np.asarray(task_nodes,float)
        if nodes.ndim != 2 or nodes.shape[1] != 11 or len(nodes)<2 or not np.isfinite(nodes).all():
            raise ValueError('Task curve requires at least two finite tool-pose/arm rows')
        if not np.allclose(np.linalg.norm(nodes[:,3:7],axis=1),1.,atol=1e-8,rtol=0.):
            raise ValueError('Task orientations must be unit WXYZ quaternions')
        nodes = nodes.copy()
        for index in range(1,len(nodes)):
            if np.dot(nodes[index-1,3:7],nodes[index,3:7])<0:
                nodes[index,3:7] *= -1
        self.task_nodes = finite_array(nodes,nodes.shape,'task nodes')
        self.orientation_modes=tuple(['tool']*(len(nodes)-1) if orientation_modes is None else orientation_modes)
        if len(self.orientation_modes)!=len(nodes)-1 or any(mode not in ('tool','vehicle') for mode in self.orientation_modes):
            raise ValueError('Task curve orientation guides must be tool or vehicle, one per segment')
        self.durations = finite_array(durations,(len(nodes)-1,),'task durations')
        if np.any(self.durations<=0):
            raise ValueError('Task segment durations must be positive')
        self.times = finite_array(np.r_[0.,np.cumsum(self.durations)],(len(nodes),),'task times')
        self.assets = assets
        mount,tip = _geometry(assets)
        self._mount = finite_array(mount,(6,),'source mounting')
        self._tip = finite_array(tip,(6,),'source tool offset')
        self.source_signature = sha256((_kernel_signature(assets.task_curve)
            + np.r_[self._mount,self._tip].astype('<f8').tobytes().hex()).encode('ascii')).hexdigest()
        self.position_constraint = None
        if position_constraint is not None:
            value = position_constraint.as_payload() if hasattr(position_constraint,'as_payload') else dict(position_constraint)
            if set(value) != {'center','radius'}:
                raise ValueError('Tool-position constraint requires center and radius')
            center, radius = np.asarray(value['center'],float), float(value['radius'])
            if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius<=0:
                raise ValueError('Invalid tool-position constraint')
            if np.any(np.linalg.norm(nodes[:,:3]-center,axis=1)>radius+1e-12):
                raise ValueError('Task curve starts or leaves the declared tool-position region')
            self.position_constraint = MappingProxyType(dict(center=tuple(center),radius=radius))
        configurations = np.array([source_configuration(row,assets) for row in nodes])
        self.configurations = finite_array(configurations,configurations.shape,'decoded configurations')
        self._coarse = tuple(self._coarse_bounds(index) for index in range(len(nodes)-1))

    @property
    def duration(self):
        return float(self.times[-1])

    @classmethod
    def from_states(cls, start_tool, start_arm, end_tool, end_arm, assets, limits=None, **kwargs):
        return cls.from_task_path([np.r_[start_tool,start_arm],np.r_[end_tool,end_arm]],assets,limits,**kwargs)

    @classmethod
    def from_task_path(cls, task_nodes, assets, limits=None, *, durations=None, position_constraint=None,
                       orientation_mode='tool', orientation_modes=None):
        trial = cls(task_nodes,np.ones(len(task_nodes)-1) if durations is None else durations,
                    assets,position_constraint=position_constraint,
                    orientation_modes=([orientation_mode]*(len(task_nodes)-1) if orientation_modes is None else orientation_modes))
        return trial.timed(limits) if durations is None and limits is not None else trial

    def _evaluate(self, index, progress):
        a,b = self.task_nodes[index:index+2]
        values=_curve_functions(self.assets.task_curve)[2](progress,a[:7],b[:7],a[7:],b[7:],self._mount,self._tip,
            float(self.orientation_modes[index]=='vehicle'))
        if any(not np.isfinite(np.asarray(value)).all() for value in values):
            raise ValueError('Source task curve produced nonfinite configuration or derivatives')
        return values

    def _reference_outputs(self, index, progress):
        a,b=self.task_nodes[index:index+2]
        values=_curve_functions(self.assets.task_curve)[1](progress,a[:7],b[:7],a[7:],b[7:],self._mount,self._tip,
            float(self.orientation_modes[index]=='vehicle'))
        if any(not np.isfinite(np.asarray(value)).all() for value in values):
            raise ValueError('Source task curve produced nonfinite reference derivatives')
        return values

    def configuration_at(self, segment_index, progress):
        if not 0<=segment_index<len(self.durations) or not np.isfinite(progress) or not 0<=progress<=1:
            raise ValueError('Task curve progress is outside its domain')
        return self.path_tangent_at(segment_index,progress)[0]

    def path_tangent_at(self, segment_index, progress):
        """Lightweight source geometry/tangent query without jerk evaluation."""
        values=np.asarray(progress,float)
        if (not 0<=segment_index<len(self.durations) or values.ndim>2
                or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1)):
            raise ValueError('Task curve progress is outside its domain')
        a,b=self.task_nodes[segment_index:segment_index+2]
        result=_curve_functions(self.assets.task_curve)[0](values,a[:7],b[:7],a[7:],b[7:],self._mount,self._tip,
            float(self.orientation_modes[segment_index]=='vehicle'))
        if any(not np.isfinite(np.asarray(value)).all() for value in result):
            raise ValueError('Source task curve produced nonfinite geometry or tangent')
        return tuple(np.asarray(value).ravel() if values.ndim==0 else np.asarray(value)
                     for value in result[:2])

    def path_jet_at(self, segment_index, progress):
        """Read source configuration and FRD/arm jets at scalar or batched progress."""
        values = np.asarray(progress,float)
        if (not 0<=segment_index<len(self.durations) or values.ndim>2
                or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1)):
            raise ValueError('Task curve progress is outside its domain')
        result = self._evaluate(segment_index,values)
        return tuple(np.asarray(value).ravel() if values.ndim==0 else np.asarray(value)
                     for value in result[:4])

    def _coarse_bounds(self, index):
        a,b = self.task_nodes[index:index+2]
        orientations=(self.configurations[index:index+2,3:7] if self.orientation_modes[index]=='vehicle'
                      else np.array([a[3:7],b[3:7]]))
        angle = (Rotation.from_quat(orientations[0,[1,2,3,0]]).inv()
                 *Rotation.from_quat(orientations[1,[1,2,3,0]])).magnitude()
        gamma = float(angle+np.sum(np.abs(b[7:]-a[7:])))
        rotation_budget=float(angle) if self.orientation_modes[index]=='vehicle' else gamma
        radius=getattr(self.assets,'task_curve_radius',None)
        if radius is None:
            a,b=self.task_nodes[index:index+2]
            radius=_curve_functions(self.assets.task_curve)[0](0.,a[:7],b[:7],a[7:],b[7:],self._mount,self._tip,
                float(self.orientation_modes[index]=='vehicle'))[2]
        radius = float(radius)
        if not np.isfinite(radius) or radius<=0:
            raise ValueError('Source task curve has no finite positive chain bound')
        # Product differentiation of constant-axis rotations gives ||R^(k)||
        # <= gamma**k. Each inverse-chain translation term is bounded by its
        # source fixed-link length. Leibniz bounds then cover body derivatives.
        p = [None,np.linalg.norm(b[:3]-a[:3])+radius*gamma]
        p.extend(radius*gamma**k for k in (2,3,4))
        linear = [p[1],rotation_budget*p[1]+p[2],
                  rotation_budget**2*p[1]+2*rotation_budget*p[2]+p[3],
                  rotation_budget**3*p[1]+3*rotation_budget**2*p[2]+3*rotation_budget*p[3]+p[4]]
        angular = [2**k*gamma**(k+1) for k in range(4)]
        if self.orientation_modes[index]=='vehicle':
            _,tangent=self.path_tangent_at(index,0.)
            # A body-orientation geodesic has constant body angular tangent,
            # independent of the simultaneous arm motion. Charging the entire
            # arm angle budget as vehicle angular curvature is unnecessarily
            # conservative and can dominate otherwise feasible timing.
            angular=[np.abs(tangent[3:6]),np.zeros(3),np.zeros(3),np.zeros(3)]
        bounds=tuple(_padded(np.r_[[linear[k]]*3,np.broadcast_to(angular[k],(3,)),
            np.abs(b[7:]-a[7:]) if k==0 else np.zeros(4)]) for k in range(4))
        if any(not np.isfinite(value).all() for value in bounds):
            raise ValueError('Task curve derivative bounds are nonfinite')
        return bounds

    def path_derivative_bounds(self, segment_index):
        return tuple(value.copy() for value in self._coarse[segment_index][:3])

    def vehicle_rotation_is_geodesic(self, segment_index):
        return (self.orientation_modes[segment_index]=='vehicle'
                or np.array_equal(self.task_nodes[segment_index,7:],self.task_nodes[segment_index+1,7:]))

    def with_orientation_mode(self, mode):
        return type(self)(self.task_nodes,self.durations,self.assets,position_constraint=self.position_constraint,
            orientation_modes=[mode]*len(self.durations))

    def constant_arm_position_bounds(self, segment_index):
        """Exact per-axis swept bounds for a fixed-arm tool geodesic, or None.

        The tool-to-vehicle lever arm rotates about one fixed world axis.
        Its coordinate extrema are roots of a scalar sinusoid plus the tool's
        constant position derivative. This certifies boundary-parallel curves
        without an always-positive norm envelope around their midpoint.
        """
        a,b=self.task_nodes[segment_index:segment_index+2]
        if not np.array_equal(a[7:],b[7:]):
            return None
        start=self.configurations[segment_index,:3]
        finish=self.configurations[segment_index+1,:3]
        # Read the selected source geodesic's axis, including its deterministic
        # 180-degree tie choice, rather than independently choosing an SO(3) arc.
        state,b1=self.path_tangent_at(segment_index,0.)
        rotation=Rotation.from_quat(state[[4,5,6,3]])
        phi=rotation.apply(b1[3:6]*[1.,-1.,-1.])
        angle=float(np.linalg.norm(phi))
        if angle<=1e-14:
            return np.column_stack((np.minimum(start,finish),np.maximum(start,finish)))
        axis=phi/angle
        lever=a[:3]-start
        constant=axis*np.dot(axis,lever)
        cosine=lever-constant
        sine=np.cross(axis,lever)
        delta=b[:3]-a[:3]
        points=[start,finish]
        for dimension in range(3):
            f,g=angle*cosine[dimension],-angle*sine[dimension]
            amplitude=float(np.hypot(f,g))
            if amplitude==0 or abs(delta[dimension])>amplitude:
                continue
            phase=np.arctan2(g,f)
            root=np.arcsin(np.clip(-delta[dimension]/amplitude,-1.,1.))
            for candidate in (root,np.pi-root):
                for winding in range(-2,3):
                    x=candidate-phase+2*np.pi*winding
                    if 0<x<angle:
                        s=x/angle
                        points.append(a[:3]+s*delta-constant-cosine*np.cos(x)-sine*np.sin(x))
        values=np.asarray(points)
        return np.column_stack((np.nextafter(values.min(axis=0),-np.inf),
                                np.nextafter(values.max(axis=0),np.inf)))

    def _unit_time_bounds(self, index, intervals, check_budget=None, *, refine_jerk=True):
        edges = np.linspace(0.,1.,intervals+1)
        centers = .5*(edges[:-1]+edges[1:])
        blocks=[]
        for first in range(0,len(centers),32):
            if check_budget is not None:
                check_budget()
            query=centers[None,first:first+32]
            blocks.append(self._evaluate(index,query) if refine_jerk else self._reference_outputs(index,query))
            if check_budget is not None:
                check_budget()
        output=[np.hstack([np.asarray(block[k]) for block in blocks]) for k in range(4 if refine_jerk else 3)]
        coarse = self._coarse[index]
        # Mean-value theorem with source-chain higher derivative bounds makes
        # these interval bounds; a dense sampled maximum is not used as proof.
        jets = [_padded(np.abs(np.asarray(output[k+1]))+coarse[k+1][:,None]/(2*intervals))
                for k in range(3 if refine_jerk else 2)]
        if not refine_jerk:
            # A global source-chain bound is already a valid jerk certificate.
            # Evaluate the expensive third-derivative graph only if tightening
            # that certificate can actually shorten the selected duration.
            jets.append(np.broadcast_to(coarse[2][:,None],(10,intervals)))
        d1,d2,d3 = _progress_derivative_bounds(edges)
        velocity = np.max(jets[0]*d1,axis=1)
        acceleration = np.max(jets[1]*d1*d1+jets[0]*d2,axis=1)
        jerk = np.max(jets[2]*d1**3+3*jets[1]*d1*d2+jets[0]*d3,axis=1)
        if not np.isfinite(np.r_[velocity,acceleration,jerk]).all():
            raise ValueError('Task curve timing bounds are nonfinite')
        return velocity,acceleration,jerk

    def timing_lower_bound(self, limits, *, check_budget=None):
        """Necessary duration for ordering work, never an executable timing.

        Exact derivatives at a few unit-time samples give lower bounds on the
        duration required by the fixed quintic curve. Missing a peak can only
        make this bound smaller. Admission must still call ``timed`` and its
        conservative whole-interval bounds before using the trajectory.
        """
        limits=limits.validate(4)
        u=np.array([0.,(3-np.sqrt(3))/6,.5,(3+np.sqrt(3))/6,1.])
        s=_progress(u)
        ds=30*u*u*(1-u)**2
        dds=60*u*(1-u)*(1-2*u)
        ddds=60*(1-6*u+6*u*u)
        lower=0.
        for index in range(len(self.durations)):
            if check_budget is not None:
                check_budget()
            values=self._evaluate(index,s[None,:])
            b1,b2,b3=(np.asarray(value) for value in values[1:4])
            v=np.max(np.abs(b1*ds),axis=1)
            a=np.max(np.abs(b2*ds*ds+b1*dds),axis=1)
            j=np.max(np.abs(b3*ds**3+3*b2*ds*dds+b1*ddds),axis=1)
            if not np.isfinite(np.r_[v,a,j]).all():
                raise ValueError('Task timing lower bound is nonfinite')
            duration=max(.01,float(np.max(v/limits.velocity_limits)),
                float(np.sqrt(np.max(a/limits.acceleration_limits))))
            if limits.jerk_limits is not None:
                duration=max(duration,float(np.cbrt(np.max(j/limits.jerk_limits))))
            lower+=duration
        return float(lower)

    def timed(self, limits, *, max_intervals=256, check_budget=None):
        if isinstance(max_intervals,bool) or not isinstance(max_intervals,int) or max_intervals<8:
            raise ValueError('Task timing refinement needs at least eight intervals')
        limits = limits.validate(4)
        durations = []
        for index in range(len(self.durations)):
            if check_budget is not None:
                check_budget()
            previous = np.inf
            for intervals in (8,16,32,64,128,256):
                if intervals>max_intervals:
                    break
                v,a,j = self._unit_time_bounds(index,intervals,check_budget=check_budget,refine_jerk=False)
                duration = max(.01,float(np.max(v/limits.velocity_limits)),
                    float(np.sqrt(np.max(a/limits.acceleration_limits))))
                if limits.jerk_limits is not None:
                    jerk_duration=float(np.cbrt(np.max(j/limits.jerk_limits)))
                    if jerk_duration>duration:
                        v,a,j=self._unit_time_bounds(index,intervals,check_budget=check_budget)
                        duration=max(duration,float(np.cbrt(np.max(j/limits.jerk_limits))))
                # Every iterate is conservative. Refinement changes tightness,
                # never the safety contract; finishing early keeps valid bounds.
                if previous<np.inf and previous-duration <= .005*duration:
                    break
                previous = duration
            durations.append(duration*(1.+1e-9))
        return self.retimed(durations)

    def retimed(self, durations):
        return type(self)(self.task_nodes,durations,self.assets,position_constraint=self.position_constraint,
            orientation_modes=self.orientation_modes)

    def scaled(self, factor):
        if not np.isfinite(factor) or factor<=0:
            raise ValueError('Task timing scale must be positive')
        return self.retimed(self.durations*factor)

    @classmethod
    def concatenate(cls, segments):
        segments = list(segments)
        if not segments:
            raise ValueError('Cannot concatenate an empty task path')
        for a,b in zip(segments[:-1],segments[1:]):
            left,right = a.task_nodes[-1],b.task_nodes[0]
            same = (np.array_equal(left[:3],right[:3])
                    and np.array_equal(left[7:],right[7:])
                    and (np.array_equal(left[3:7],right[3:7])
                         or np.array_equal(left[3:7],-right[3:7])))
            if a.source_signature != b.source_signature or not same:
                raise ValueError('Task path segments do not share an exact boundary/source')
            if a.position_constraint != b.position_constraint:
                raise ValueError('Task path segments disagree about their position constraint')
        rows = np.vstack([segments[0].task_nodes]+[segment.task_nodes[1:] for segment in segments[1:]])
        return cls(rows,np.concatenate([segment.durations for segment in segments]),segments[0].assets,
                   position_constraint=segments[0].position_constraint,
                   orientation_modes=sum((segment.orientation_modes for segment in segments),()))

    def _sample_arrays(self, index, u):
        """One source evaluator/time law for scalar and native batch queries."""
        duration = self.durations[index]
        s = _progress(u)
        ds,dds = 30*u*u*(1-u)**2/duration,60*u*(1-u)*(1-2*u)/duration**2
        values=self._reference_outputs(index,s if np.ndim(s)==0 else s[None,:])
        state,b1,b2 = [np.asarray(value) for value in values]
        velocity,acceleration = b1*ds,b2*ds*ds+b1*dds
        return state,velocity,acceleration

    def sample(self, time_from_start):
        t = float(time_from_start)
        if not np.isfinite(t) or t<0 or t>self.duration:
            raise ValueError('Sample time is outside trajectory domain')
        index = min(max(0,int(np.searchsorted(self.times,t,side='right'))-1),len(self.durations)-1)
        u = float(np.clip((t-self.times[index])/self.durations[index],0.,1.))
        state,velocity,acceleration=(value.ravel() for value in self._sample_arrays(index,u))
        return WholeBodyReference(state[:7],velocity[:6],acceleration[:6],state[7:],velocity[6:],acceleration[6:])

    def sample_many(self, times_from_start):
        """Evaluate the same reference in native per-segment batches.

        Callers retain ownership of their sample grid and deadline. Order and
        repeated timestamps are preserved, including exact segment boundaries.
        """
        times=np.asarray(times_from_start,float)
        if (times.ndim!=1 or not np.isfinite(times).all()
                or np.any(times<0) or np.any(times>self.duration)):
            raise ValueError('Sample times are outside trajectory domain')
        indices=np.clip(np.searchsorted(self.times,times,side='right')-1,0,len(self.durations)-1)
        references=[None]*len(times)
        for index in np.unique(indices):
            positions=np.flatnonzero(indices==index)
            u=np.clip((times[positions]-self.times[index])/self.durations[index],0.,1.)
            state,velocity,acceleration=self._sample_arrays(index,u)
            for column,position in enumerate(positions):
                references[position]=WholeBodyReference(state[:7,column],velocity[:6,column],
                    acceleration[:6,column],state[7:,column],velocity[6:,column],acceleration[6:,column])
        return references

    def as_payload(self):
        return dict(type=self.representation_type,task_nodes=self.task_nodes.tolist(),durations=self.durations.tolist(),
            source_signature=self.source_signature,
            orientation_modes=list(self.orientation_modes),
            position_constraint=None if self.position_constraint is None else
                dict(center=list(self.position_constraint['center']),radius=self.position_constraint['radius']))

    @classmethod
    def from_payload(cls, payload, assets=None, *, resource_directory=None):
        if not isinstance(payload,dict) or set(payload)!={'type','task_nodes','durations','source_signature','position_constraint','orientation_modes'} or payload['type']!=cls.representation_type:
            raise ValueError('Unsupported source task-curve representation')
        if assets is None:
            if resource_directory is None:
                raise ValueError('Source task-curve decoding requires model assets')
            assets = load_task_curve_assets(str(Path(resource_directory).resolve()))
        result = cls(payload['task_nodes'],payload['durations'],assets,position_constraint=payload['position_constraint'],
                     orientation_modes=payload['orientation_modes'])
        if payload['source_signature'] != result.source_signature:
            raise ValueError('Task curve source export or mounting differs from the admitted model')
        return result
