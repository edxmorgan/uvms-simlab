import numpy as np
from simlab.motion_planning.planners.candidate_roadmap import CandidateRoadmap


def test_geometry_survives_route_failure_and_growth_preserves_issued_identity():
    graph = CandidateRoadmap(lambda q: tuple(q))
    a, b, c, d = [np.array([i]) for i in range(4)]
    graph.add(a, b, 'ab', 1)
    graph.add(b, d, 'bd', 1)
    route = None
    while route is None:
        route = graph.advance(a, [d])
    assert [int(q[0]) for q in route] == [0, 1, 3]
    # Rejecting the timed route leaves geometric evidence available.
    graph.add(a, c, 'ac', 2)
    graph.add(c, d, 'cd', 1)
    routes = []
    while not graph.exhausted:
        route = graph.advance(a, [d])
        if route is not None:
            routes.append([int(q[0]) for q in route])
    assert routes == [[0, 2, 3]]
    assert graph.edges[((0,), (1,), None)][0] == 'ab'


def test_parallel_primitives_are_distinct_routes():
    graph = CandidateRoadmap(lambda q: tuple(q))
    a, b = np.array([0]), np.array([1])
    graph.add(a, b, 'clockwise', 1, identity='cw')
    graph.add(a, b, 'counterclockwise', 1, identity='ccw')
    selected = []
    for _ in range(10):
        if graph.advance(a, [b]) is not None:
            selected.append(graph.selected_primitives)
        if graph.exhausted:
            break
    assert selected == [('clockwise',), ('counterclockwise',)]


def test_direct_effort_failure_receives_geometric_multispan_alternative(monkeypatch):
    from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
    from test_whole_body_lazy_policy import problem
    model, scene, request, start, goal, _ = problem()
    scene.is_valid = lambda *args: True
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    calls = []
    def effort(references, limits):
        calls.extend(references)
        return np.array([not (abs(ref.vehicle_pose[0]) < .15 and
                             abs(ref.vehicle_pose[1]) < .2) for ref in references])
    model.effort_feasible_many = effort
    planner = WholeBodyRrtConnectPlanner(model, scene)
    middle = start.copy()
    middle[:2] = [0., -.6]
    def search(a, goals, bounds, state_valid, edge_valid, *args, **kwargs):
        before = len(calls)
        assert edge_valid(a, middle)
        assert edge_valid(middle, goals[0])
        assert len(calls) == before
        return np.array([a, middle, goals[0]])
    monkeypatch.setattr(planner, '_search', search)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    assert result.metadata['graph_search_used']
    assert len(result.time_from_start) == 3
    assert any(row['status'] == 'infeasible' for row in result.metadata['timing_attempts'])
    assert all(result.metadata['timing_attempts'][i]['status'] == 'feasible'
               for i in result.metadata['issued_timing_attempts'])


def test_new_direct_route_receives_service_despite_dense_old_frontier():
    graph = CandidateRoadmap(lambda q: tuple(q))
    nodes = [np.array([i]) for i in range(12)]
    for a in nodes[:-1]:
        for b in nodes[1:-1]:
            if a[0] != b[0]:
                graph.add(a, b, (a[0], b[0]), .01)
    for _ in range(25):
        graph.advance(nodes[0], [nodes[-1]])
    graph.add(nodes[0], nodes[-1], 'new direct', 1000.)
    found = None
    for _ in range(100):
        found = graph.advance(nodes[0], [nodes[-1]])
        if found is not None:
            break
    assert found is not None
    assert graph.selected_primitives == ('new direct',)


def test_unfinished_direct_admission_yields_to_topology_before_completion(monkeypatch):
    from dataclasses import replace
    from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
    from test_whole_body_lazy_policy import problem
    model, scene, request, start, goal, _ = problem()
    scene.is_valid = lambda *args: True
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    request = replace(request, limits=replace(request.limits, velocity_limits=np.full(7, .05)))
    checked = []
    model.effort_feasible_many = lambda refs, _: checked.extend(refs) or np.ones(len(refs), dtype=bool)
    services = []
    planner = WholeBodyRrtConnectPlanner(model, scene)
    def search(a, goals, bounds, state_valid, edge_valid, *args, **kwargs):
        services.append(len(checked))
        assert edge_valid(a, goals[0])
        return np.array([a, goals[0]])
    monkeypatch.setattr(planner, '_search', search)
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    assert services and services[0] < len(checked)
    assert all(row['status'] == 'feasible' for row in result.metadata['timing_attempts'])


def test_ready_admission_precedes_more_heading_geometry(monkeypatch):
    from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
    from test_whole_body_lazy_policy import problem
    model, scene, request, start, goal, _ = problem()
    scene.is_valid = lambda *args: True
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    planner = WholeBodyRrtConnectPlanner(model, scene)
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    from simlab.motion_planning.motion_cost import trajectory_cost
    from types import SimpleNamespace
    variants = []
    for offset in (0., .01, .02, .03, .04, .05):
        middle = (start+goal)/2
        middle[3:7] = start[3:7]
        middle[1] += offset
        path = np.array([start, middle, goal])
        trajectory = WholeBodyTrajectory.from_path(path, request.limits)
        cost = trajectory_cost(trajectory, request.limits, request.motion_weights)
        variants.append(SimpleNamespace(path=path, trajectory=trajectory, cost=cost))
    monkeypatch.setattr('simlab.motion_planning.planners.whole_body.rank_heading_connections',
                        lambda *args, **kwargs: variants)
    counts = []
    def effort(references, limits):
        counts.append(len(references))
        return np.ones(len(references), dtype=bool)
    model.effort_feasible_many = effort
    result = planner.plan_whole_body(request)
    assert result.is_success, result.message
    assert counts
    assert result.metadata['collision_checks'] < 100
    assert result.metadata['timing_attempts'][result.metadata['issued_timing_attempts'][0]]['status'] == 'feasible'


def test_completed_admission_survives_work_cutoff_during_result_construction(monkeypatch):
    from simlab.motion_planning.planners.whole_body import WholeBodyRrtConnectPlanner
    from test_whole_body_lazy_policy import problem
    model, scene, request, *_ = problem()
    scene.is_valid = lambda *args: True
    scene.clearance_exceeds_interval = lambda *args, **kwargs: True
    clock = [0.]
    monkeypatch.setattr('simlab.motion_planning.planners.whole_body.monotonic', lambda: clock[0])
    def progress(status):
        if status['stage'] == 'result construction':
            clock[0] = request.time_limit+1.
    result = WholeBodyRrtConnectPlanner(model, scene).plan_whole_body(request, progress=progress)
    assert result.is_success, result.message
    assert all(result.metadata['timing_attempts'][i]['status'] == 'feasible'
               for i in result.metadata['issued_timing_attempts'])
