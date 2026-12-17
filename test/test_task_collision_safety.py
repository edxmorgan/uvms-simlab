"""Vehicle task admission and execution use the same sphere as navigation."""
import fcl
import pytest
from simlab.fcl_checker import FCLWorld
from simlab.planner_world import PlannerWorld


def world():
    w = FCLWorld.__new__(FCLWorld)
    w.robot_prefixes = {'robot_1_'}
    w.bodies_robot = []
    box = fcl.Box(.02, 2., 2.)
    w.bodies_env = [dict(name='wall', fcl_obj=fcl.CollisionObject(box), geom=box)]
    w.bodies_dynamic = []
    w.manager_env = fcl.DynamicAABBTreeCollisionManager()
    w.manager_env.registerObjects([w.bodies_env[0]['fcl_obj']]); w.manager_env.setup()
    w.env_xyz_bounds = (-5., 5., -5., 5., -5., 5.)
    w.set_robot_collision_radius(.574)
    return w



def test_task_translation_cannot_cross_wall_with_clear_endpoints():
    p = PlannerWorld(fcl_world=world())
    with pytest.raises(ValueError, match='translation'):
        p.require_clear_segment([-2., 0., 0.], [2., 0., 0.])
    p.require_clear_segment([-2., -2., 0.], [2., -2., 0.])
    with pytest.raises(ValueError, match='target.*bounds'):
        p.require_clear_segment([-2., -2., 0.], [20., -2., 0.])



def test_zero_margin_timed_curve_still_rejects_real_static_overlap():
    w = world()
    assert w.min_distance_xyz([0., 0., 0.]) == 0.
    assert w.planner_in_collision_at_xyz([0., 0., 0.])
    with pytest.raises(ValueError, match='intersects static geometry'):
        PlannerWorld(fcl_world=w).require_clear_timed_trajectory(
            [(0., [0., 0., 0.])], max_speed=0., safety_margin=0.)
    PlannerWorld(fcl_world=w).require_clear_timed_trajectory(
        [(0., [2., 0., 0.])], max_speed=0., safety_margin=0.)
