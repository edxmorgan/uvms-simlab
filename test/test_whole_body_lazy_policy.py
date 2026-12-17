"""Native lazy search preserves goals after geometric/physical route rejection."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simlab.motion_planning.planners.whole_body import (
    WholeBodyRrtConnectPlanner, WHOLE_BODY_PLANNERS)
from simlab.motion_planning.whole_body import (
    WholeBodyPlanningRequest, WholeBodyReference, WholeBodyLimits)
from simlab.motion_planning.trajectory_generators.whole_body import trajectory_from_payload


class BenchmarkLazyPlanner(WholeBodyRrtConnectPlanner):
    """Offline comparison only; no production registry/menu entry."""
    native_search_algorithm = 'LazyRRT'


def problem(*, force_barrier=False, goal_count=1):
    start=WholeBodyReference([-.5,0.,-2.,1.,0.,0.,0.],[0.]*6,[0.]*6,[.5],[0.],[0.])
    limits=WholeBodyLimits([[-2.,2.],[-2.,2.],[-3.,-1.],[0.,1.]],
        [1.]*7,[2.]*7,('actuator',),[[-10.,10.]],[3.]*7,max_vehicle_tilt=.1)
    request=WholeBodyPlanningRequest('robot_1_','world',1,start,[.5,0.,-2.,1.,0.,0.,0.],
        ('joint',),limits,json.dumps({'vehicle':{'mass':10},'manipulator':{'payload':0}}),
        'synthetic',heading_mode='free',time_limit=4.)
    a=np.r_[start.vehicle_pose,start.arm_position]
    goal=a.copy();goal[0]=.5
    goals=[]
    for joint in np.linspace(.5,.9,goal_count):
        item=goal.copy();item[7]=joint;goals.append(item)
    effort_states=[]
    def effort(references,_):
        effort_states.extend(r.vehicle_pose.copy() for r in references)
        return np.array([not force_barrier or r.vehicle_pose[1]<=.25
                         for r in references],dtype=bool)
    model=SimpleNamespace(validate_request=lambda _:None,
        goal_configurations=lambda _:iter(goals),tool_pose=lambda q:q[:7],
        effort_batch_size=64,effort_feasible_many=effort,
        effort_feasible=lambda r,_:not force_barrier or r.vehicle_pose[1]<=.25,
        collision_motion_bounds=lambda envelope,h,radii:
            ({'point':float(h*np.linalg.norm(envelope[:3]))},{}))
    def clearance(q):
        # Exact distance from a point to an extruded XY rectangle. The point is
        # the analytic collision geometry of this policy fixture, not a mesh proxy.
        return float(np.linalg.norm(np.maximum(np.abs(q[:2])-[.1,.2],0.)))
    scene=SimpleNamespace(validate_request=lambda _:None,time_dependent=False,
        link_radii={'point':0.},is_valid=lambda q,t=0.:clearance(q)>.01,
        clearance_exceeds_interval=lambda q,environment_displacements,self_displacements=None:
            clearance(q)>.01+environment_displacements['point'])
    return model,scene,request,a,goal,effort_states


def native_with_routes(planner,monkeypatch,a,goal):
    # Native search rejects executable edges in its own tree. Deterministic sampling
    # exposes an upper force-invalid route before a feasible lower route.
    samples=[]
    for x,y in [(-.4,.8),(.4,.8),(.5,0.),(-.4,-.8),(.4,-.8),(.5,0.)]:
        q=a.copy();q[:2]=[x,y];samples.append(q)
    calls=[]
    cursor=[0]
    def sample(*_):
        item=samples[cursor[0]%len(samples)];cursor[0]+=1;return item.copy()
    def search(*args,**kwargs):
        calls.append(kwargs['algorithm'])
        kwargs['state_sampler']=sample
        return WholeBodyRrtConnectPlanner._search(*args,**kwargs)
    monkeypatch.setattr(planner,'_search',search)
    return calls


@pytest.mark.parametrize('planner_type',[WholeBodyRrtConnectPlanner,BenchmarkLazyPlanner])
def test_native_search_keeps_goal_after_first_route_fails_effort(monkeypatch,planner_type):
    model,scene,request,a,goal,effort_states=problem(force_barrier=True)
    planner=planner_type(model,scene)
    calls=native_with_routes(planner,monkeypatch,a,goal)
    result=planner.plan_whole_body(request)
    assert result.is_success,result.message
    assert calls==[planner.native_search_algorithm]
    assert any(item['status']=='infeasible' for item in result.metadata['timing_attempts'])
    assert any(q[1]>.25 for q in effort_states)
    sampler=trajectory_from_payload(result.trajectory_representation)
    np.testing.assert_allclose(sampler.configurations[-1],goal,atol=1e-12)
    for time in np.linspace(0.,sampler.duration,501):
        reference=sampler.sample(float(time))
        assert reference.vehicle_pose[1]<=.25
        assert scene.is_valid(np.r_[reference.vehicle_pose,reference.arm_position])
    assert result.metadata['search_algorithm']==planner.native_search_algorithm


@pytest.mark.parametrize('planner_type',[WholeBodyRrtConnectPlanner,BenchmarkLazyPlanner])
def test_direct_obstruction_starts_one_graph_with_all_admitted_goals(monkeypatch,planner_type):
    model,scene,request,a,goal,_=problem(goal_count=24)
    planner=planner_type(model,scene)
    calls=native_with_routes(planner,monkeypatch,a,goal)
    result=planner.plan_whole_body(request)
    assert result.is_success,result.message
    assert calls==[planner.native_search_algorithm]
    assert 1 <= result.metadata['preparation']['endpoint_expansions'] <= 24
    np.testing.assert_allclose(model.tool_pose(np.r_[result.xyz[-1],result.quat_wxyz[-1],
        result.arm_position[-1]]),request.goal_tool_pose,atol=1e-12)


@pytest.mark.parametrize('planner_type',[WholeBodyRrtConnectPlanner,BenchmarkLazyPlanner])
def test_clear_direct_connection_does_not_create_native_search(monkeypatch,planner_type):
    model,scene,request,a,goal,_=problem()
    scene.is_valid=lambda q,t=0.:True
    scene.clearance_exceeds_interval=lambda *args,**kwargs:True
    planner=planner_type(model,scene)
    search=Mock(side_effect=AssertionError('clear direct reference should be issued'))
    monkeypatch.setattr(planner,'_search',search)
    result=planner.plan_whole_body(request)
    assert result.is_success,result.message
    assert result.metadata['preparation']['admitted_directed_connections']==1


def test_new_strategy_is_explicit_and_rejects_time_dependent_edge_reuse():
    model,scene,request,*_=problem()
    assert set(WHOLE_BODY_PLANNERS)=={'WholeBodyRRTConnect'}
    assert WHOLE_BODY_PLANNERS['WholeBodyRRTConnect'] is WholeBodyRrtConnectPlanner
    scene.time_dependent=True
    result=BenchmarkLazyPlanner(model,scene).plan_whole_body(request)
    assert not result.is_success
    assert 'stationary collision scene' in result.message


def test_sampled_mode_uses_point_collisions_and_retains_actuator_admission(monkeypatch):
    from dataclasses import replace
    model, scene, request, *_ = problem()
    request = replace(request, collision_validation='sampled')
    scene.is_valid = Mock(return_value=True)
    scene.clearance_exceeds_interval = Mock(side_effect=AssertionError('swept proof disabled'))
    model.collision_motion_bounds = Mock(side_effect=AssertionError('swept bounds disabled'))
    model.effort_feasible_many = Mock(wraps=model.effort_feasible_many)
    planner = WholeBodyRrtConnectPlanner(model, scene)
    monkeypatch.setattr(planner, '_search', Mock(side_effect=AssertionError('direct curve feasible')))
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    assert scene.is_valid.call_count > 2
    scene.clearance_exceeds_interval.assert_not_called()
    model.collision_motion_bounds.assert_not_called()
    model.effort_feasible_many.assert_called()
    assert result.metadata['collision_validation'] == 'sampled'
    assert 'swept-bound' not in result.metadata['validation']
    assert result.metadata['timing_attempts'][result.metadata['issued_timing_attempts'][0]]['status'] == 'feasible'


def subdivided_detour(planner,monkeypatch,a,goal):
    """Provide a valid graph with redundant subdivisions on its lower corridor."""
    path=[a.copy()]
    for x in (-.4,-.1,.2,.4):
        q=a.copy();q[:2]=[x,-.8];path.append(q)
    path.append(goal.copy())
    path=np.array(path)
    def search(first,goals,bounds,valid,edge_valid,*args,**kwargs):
        for left,right in zip(path[:-1],path[1:]):
            assert edge_valid(left,right)
        return path.copy()
    monkeypatch.setattr(planner,'_search',search)
    return path


def test_graph_subdivisions_are_removed_only_by_admitted_shortcuts(monkeypatch):
    model,scene,request,a,goal,_=problem()
    planner=WholeBodyRrtConnectPlanner(model,scene)
    original=subdivided_detour(planner,monkeypatch,a,goal)
    result=planner.plan_whole_body(request)
    assert result.is_success,result.message
    curve=trajectory_from_payload(result.trajectory_representation)
    assert result.metadata['graph_search_used']
    assert result.metadata['preparation']['shortcuts_accepted']>0
    assert len(curve.configurations)<len(original)
    # A real turn remains around the obstruction, while search subdivisions
    # no longer force independent rest-to-rest execution segments.
    assert len(curve.configurations)>=3
    assert result.metadata['preparation']['graph_edges_after_shortcut']==len(curve.times)-1
    assert all(result.metadata['timing_attempts'][index]['status']=='feasible'
               for index in result.metadata['issued_timing_attempts'])
    for instant in np.linspace(0.,curve.duration,501):
        reference=curve.sample(float(instant))
        assert scene.is_valid(np.r_[reference.vehicle_pose,reference.arm_position])
    for left,right in zip(curve.times[:-1],curve.times[1:]):
        assert np.linalg.norm(curve.sample(float((left+right)/2)).body_velocity)>0.


@pytest.mark.parametrize('interruption',['deadline','cancel'])
def test_shortcut_interruption_preserves_only_an_admitted_incumbent(monkeypatch,interruption):
    import simlab.motion_planning.planners.whole_body as module
    model,scene,request,a,goal,_=problem()
    planner=WholeBodyRrtConnectPlanner(model,scene)
    original=subdivided_detour(planner,monkeypatch,a,goal)
    clock=[0.];cancelled=[False]
    monkeypatch.setattr(module,'monotonic',lambda:clock[0])
    def progress(status):
        if status['stage']=='graph shortcut validation':
            if interruption=='deadline':clock[0]=request.time_limit+.001
            else:cancelled[0]=True
    result=planner.plan_whole_body(request,progress=progress,
                                  termination_requested=lambda:cancelled[0])
    if interruption=='cancel':
        assert not result.is_success
        assert 'cancelled' in result.message
        return
    assert result.is_success,result.message
    curve=trajectory_from_payload(result.trajectory_representation)
    assert result.metadata['shortcut_deadline_reached']
    np.testing.assert_allclose(curve.configurations,original)
    assert all(result.metadata['timing_attempts'][index]['status']=='feasible'
               for index in result.metadata['issued_timing_attempts'])


def test_direct_retiming_competes_with_other_goal_without_graph_stops(monkeypatch):
    """A slow damping-limited branch must not hide a cheaper executable branch."""
    model,scene,request,_,_,_=problem(goal_count=2)
    scene.is_valid=lambda q,t=0.:True
    scene.clearance_exceeds_interval=lambda *args,**kwargs:True
    # The first arm posture needs slow translation; the other IK branch allows
    # faster motion. Both have the same exact tool goal and static hold is valid.
    model.effort_feasible_many=lambda references,_:np.array([
        abs(r.body_velocity[0]) <= .15 or r.arm_position[0] > .5
        for r in references],dtype=bool)
    planner=WholeBodyRrtConnectPlanner(model,scene)
    result=planner.plan_whole_body(request)
    assert result.is_success,result.message
    assert result.metadata['preparation']['endpoint_expansions']==2
    attempts=result.metadata['timing_attempts']
    assert any(item['candidate']==0 and item['status']=='infeasible' for item in attempts)
    issued=attempts[result.metadata['issued_timing_attempts'][0]]
    assert issued['candidate']==1 and issued['status']=='feasible'
    np.testing.assert_allclose(result.arm_position[-1],[.9])
    sampler=trajectory_from_payload(result.trajectory_representation)
    assert len(sampler.times)==2
    for fraction in (.2,.4,.6,.8):
        assert np.linalg.norm(sampler.sample(fraction*sampler.duration).body_velocity[:3])>0.
