"""Planner-owned attitude steering for holonomic configuration paths.

Heading is an explicit travel policy, not a nonholonomic vehicle model. Every
connection reaches its exact endpoint and returns all intermediate poses; these
same knots must be collision checked, timed and executed. No executor yaw
override is part of this contract.
"""
import numpy as np
from dataclasses import dataclass
from scipy.spatial.transform import Rotation


HEADING_MODES = ('path_heading', 'hold', 'goal', 'free')


def validate_heading_mode(mode):
    if mode not in HEADING_MODES:
        raise ValueError(f'Heading mode must be one of {HEADING_MODES}')
    return mode


def validate_horizontal_resolution(horizontal_resolution_m):
    if (isinstance(horizontal_resolution_m, (bool, np.bool_))
            or not isinstance(horizontal_resolution_m, (int, float, np.integer, np.floating))
            or not np.isfinite(horizontal_resolution_m) or horizontal_resolution_m <= 0):
        raise ValueError('Horizontal heading resolution must be finite and positive')
    return float(horizontal_resolution_m)


def horizontal_bearing(displacement_xy, *, horizontal_resolution_m):
    """Return a bearing only when horizontal travel exceeds spatial resolution.

    ``atan2`` has no observable travel direction at zero horizontal displacement.
    Position residuals at or below the requested pose precision must not invent
    a travel heading. This does not round positions or relax endpoint constraints.
    """
    resolution = validate_horizontal_resolution(horizontal_resolution_m)
    displacement = np.asarray(displacement_xy, float)
    if displacement.shape != (2,) or not np.isfinite(displacement).all():
        raise ValueError('Horizontal bearing requires two finite displacement components')
    if np.linalg.norm(displacement) <= resolution:
        return None
    return float(np.arctan2(displacement[1], displacement[0]))


def _same_configuration(a, b):
    return (np.allclose(a[:3], b[:3], atol=1e-12, rtol=0.)
            and np.allclose(a[7:], b[7:], atol=1e-12, rtol=0.)
            and abs(np.dot(a[3:7], b[3:7])) > 1.-1e-12)


def heading_connection(start, goal, mode='path_heading', *, horizontal_resolution_m):
    """Return an exact bounded turn/transit/turn local connection.

    ``path_heading`` travels upright along the horizontal displacement. With no
    horizontal displacement above ``horizontal_resolution_m`` there is no
    resolved bearing, so departure attitude is kept during transit. The caller
    supplies its configured position tolerance as the shared spatial resolution.
    ``hold`` keeps departure attitude during transit, ``goal`` uses goal attitude,
    and ``free`` retains holonomic simultaneous translation/rotation. All modes
    reach the supplied terminal attitude: task endpoint constraints are separate
    from the travel preference. Turns hold translation and joints, while transit
    interpolates translation and joints with one fixed attitude. Corners stop in
    the common rest-to-rest sampler before changing heading.
    """
    validate_heading_mode(mode)
    validate_horizontal_resolution(horizontal_resolution_m)
    a, b = np.asarray(start, float), np.asarray(goal, float)
    if (a.ndim != 1 or a.size < 7 or a.shape != b.shape
            or not np.isfinite(np.r_[a, b]).all()
            or not np.allclose([np.linalg.norm(a[3:7]), np.linalg.norm(b[3:7])],
                               1., atol=1e-8, rtol=0.)):
        raise ValueError('Heading connections require matching finite XYZ/WXYZ/joint configurations')
    if mode == 'free':
        return np.array([a, b])
    rotation = a[3:7]
    horizontal = b[:2]-a[:2]
    if mode == 'goal':
        rotation = b[3:7]
    elif mode == 'path_heading':
        yaw = horizontal_bearing(horizontal, horizontal_resolution_m=horizontal_resolution_m)
        if yaw is not None:
            rotation = Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
    departure, arrival = a.copy(), b.copy()
    departure[3:7] = arrival[3:7] = rotation
    result = [a.copy()]
    for q in (departure, arrival, b):
        if not _same_configuration(result[-1], q):
            result.append(q.copy())
    # Preserve terminal quaternion representation and exact endpoint arrays.
    result[-1] = b.copy()
    if len(result) == 1:
        result.insert(0, a.copy())
    return np.array(result)


def compile_heading_path(configurations, mode='path_heading', *, horizontal_resolution_m):
    """Expand each directed geometric edge using the same local connection.

    The result includes all turn poses, including those at reversals/corners.
    It must be fully validated after reconstruction because a bidirectional
    planner may test some graph edges in the reverse direction while growing.
    """
    q = np.asarray(configurations, float)
    if q.ndim != 2 or len(q) < 2:
        raise ValueError('Heading path requires at least two configuration rows')
    result = [q[0].copy()]
    for a, b in zip(q[:-1], q[1:]):
        result.extend(heading_connection(a, b, mode,
            horizontal_resolution_m=horizontal_resolution_m)[1:])
    return np.array(result)


@dataclass(frozen=True)
class HeadingConnection:
    """One explicit candidate; validation/reconstruction retain this exact path."""
    kind: str
    path: object
    trajectory: object
    cost: object


def rank_heading_connections(start, goal, mode='path_heading', **kwargs):
    """Select the same shared steering family for a single directed edge."""
    return rank_heading_paths(np.array([start,goal]),mode,**kwargs)


def rank_heading_paths(configurations, mode='path_heading', *,
                       horizontal_resolution_m, evaluate, score,
                       check_budget=None, max_evaluations=12):
    """Compare bounded local steering alternatives using their actual timelines.

    Path-facing is a finite preference of the supplied common cost, not a
    mandatory nonholonomic constraint. Direct motion remains eligible alongside
    explicit turn/transit/turn alternatives and intermediate transit headings.
    The finite periodic refinement is practical steering, not a global optimum.
    Arrival precision validates the request but does not decide whether a turn
    is worthwhile. The caller admits these exact candidates against its scene.
    """
    validate_heading_mode(mode)
    validate_horizontal_resolution(horizontal_resolution_m)
    if isinstance(max_evaluations,bool) or not isinstance(max_evaluations,int) or max_evaluations<1:
        raise ValueError('Heading selection requires a positive evaluation budget')
    original = np.asarray(configurations,float)
    if (original.ndim!=2 or len(original)<2 or original.shape[1]<7
            or not np.isfinite(original).all()
            or not np.allclose(np.linalg.norm(original[:,3:7],axis=1),1.,atol=1e-8,rtol=0.)):
        raise ValueError('Heading paths require finite unit-quaternion configuration rows')
    a,b = original[[0,-1]]
    direct = original.copy()
    candidates,seen,yaws = [],set(),{}

    def add(kind,path, yaw=None):
        if check_budget is not None:
            check_budget()
        if len(candidates)>=max_evaluations:
            return None
        frozen = np.array(path,float,copy=True)
        key = (frozen.shape,np.round(frozen,12).tobytes())
        if key in seen:
            return None
        seen.add(key)
        frozen.setflags(write=False)
        timed = evaluate(frozen)
        cost = score(timed)
        if not np.isfinite(cost.total):
            raise ValueError('Heading candidate has a nonfinite cost')
        item = HeadingConnection(kind,frozen,timed,cost)
        candidates.append(item)
        if yaw is not None:
            yaws[yaw]=item
        return item

    def explicit(alternative):
        rows=original.copy()
        if alternative=='free':
            return rows
        if alternative in ('hold','goal'):
            rows[1:-1,3:7]=a[3:7] if alternative=='hold' else b[3:7]
        else:
            for i in range(1,len(rows)-1):
                delta=rows[i,:2]-rows[i-1,:2]
                bearing=(np.arctan2(delta[1],delta[0]) if np.linalg.norm(delta)>0 else None)
                rows[i,3:7]=(rows[i-1,3:7] if bearing is None else
                    Rotation.from_euler('z',bearing).as_quat()[[3,0,1,2]])
        return compile_heading_path(rows,alternative,horizontal_resolution_m=horizontal_resolution_m)

    if mode != 'path_heading':
        add(mode,explicit(mode))
        return candidates
    add('direct',direct)
    for alternative in ('hold','goal'):
        add(alternative,explicit(alternative))
    if len(original)>2:
        add('route_facing',explicit('path_heading'))

    def transit(yaw):
        yaw = float((yaw+np.pi)%(2*np.pi)-np.pi)
        if any(abs(np.angle(np.exp(1j*(yaw-old))))<1e-12 for old in yaws):
            return None
        rotation = Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]]
        travel=original.copy()
        travel[:,3:7]=rotation
        path=[a.copy()]
        for q in (*travel,b):
            if not _same_configuration(path[-1],q):
                path.append(q.copy())
        if len(path)==1:
            path.append(b.copy())
        path[-1]=b.copy()
        return add(f'transit_yaw:{yaw:.12g}',path,yaw)

    horizontal=b[:2]-a[:2]
    bearing=(float(np.arctan2(horizontal[1],horizontal[0]))
             if np.linalg.norm(horizontal)>0 else
             float(Rotation.from_quat(a[[4,5,6,3]]).as_euler('xyz')[2]))
    # Coarse periodic coverage plus exact endpoint-yaw seeds. Reserve the last
    # evaluations for local interval refinement when the caller's budget allows.
    seeds=[bearing,bearing+np.pi,bearing+np.pi/2,bearing-np.pi/2]
    seeds.extend(Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2] for q in (a,b))
    for yaw in seeds:
        if len(candidates)>=max_evaluations:
            break
        transit(yaw)
    while yaws and len(candidates)<max_evaluations:
        best=min(yaws,key=lambda yaw:yaws[yaw].cost.total)
        ordered=sorted(yaws)
        index=ordered.index(best)
        left=ordered[index-1] if index else ordered[-1]-2*np.pi
        right=ordered[index+1] if index+1<len(ordered) else ordered[0]+2*np.pi
        previous=len(candidates)
        for yaw in ((left+best)/2,(right+best)/2):
            if len(candidates)>=max_evaluations:
                break
            transit(yaw)
        if len(candidates)==previous:
            break
    return sorted(candidates,key=lambda item:(item.cost.total,
        getattr(item.cost,'angular_length',0.),getattr(item.cost,'translation_length',0.),item.kind))
