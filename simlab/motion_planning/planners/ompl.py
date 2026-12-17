# Copyright (C) 2025 Edward Morgan
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

from time import monotonic
from functools import partial
import numpy as np
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R

from simlab.fcl_checker import FCLWorld
from simlab.planner_world import PlannerWorld, DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M
from simlab.motion_planning.planners.base import PlannerTemplate
from simlab.motion_planning.result import MotionPlanResult, MotionPlanKind

try:
    from ompl import base as ob
    from ompl import geometric as og
except Exception as exc:
    raise RuntimeError(
        "OMPL Python bindings not found. Install ompl or ompl-python."
    ) from exc


class OmplPlanner:
    def __init__(self, 
                 rclpy_node: Node,
                 safety_margin=0.0,
                 env_bounds=None,
                 max_abs_roll=np.deg2rad(11.0),   # 11 degrees
                 max_abs_pitch=np.deg2rad(11.0),  # 11 degrees
                 start_bounds_tolerance=DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M,
                 ):
        self.rclpy_node = rclpy_node
        self.safety_margin = float(safety_margin)
        self.start_bounds_tolerance = float(start_bounds_tolerance)
        if not np.isfinite(self.start_bounds_tolerance) or self.start_bounds_tolerance < 0:
            raise ValueError('start_bounds_tolerance must be finite and nonnegative')
        self.max_abs_roll = float(max_abs_roll)
        self.max_abs_pitch = float(max_abs_pitch)
        self.env_bounds = tuple(float(v) for v in env_bounds)
        planner_world = self._resolve_planner_world(self.rclpy_node)
        self.space = ob.SE3StateSpace()

        # Bounds from FCL world AABB plus padding
        x_min, x_max, y_min, y_max, z_min, z_max = self.env_bounds

        self.rclpy_node.get_logger().info(
            f"Planner bounds x[{x_min:.2f}, {x_max:.2f}], "
            f"y[{y_min:.2f}, {y_max:.2f}], z[{z_min:.2f}, {z_max:.2f}]"
        )

        bounds = ob.RealVectorBounds(3)
        bounds.setLow(0, x_min); bounds.setHigh(0, x_max)
        bounds.setLow(1, y_min); bounds.setHigh(1, y_max)
        bounds.setLow(2, z_min); bounds.setHigh(2, z_max)
        self.space.setBounds(bounds)

        self.ss = og.SimpleSetup(self.space)

        checker = ob.StateValidityCheckerFn(
            partial(
                self._valid_with_fcl,
                planner_world,
                self.safety_margin,
                x_min,
                x_max,
                y_min,
                y_max,
                z_min,
                z_max,
                self.max_abs_roll,
                self.max_abs_pitch,
                np.zeros(3, dtype=float),
                0.0,
            )
        )
        self.ss.setStateValidityChecker(checker)
        self.start = ob.State(self.space)
        self.goal = ob.State(self.space)


    def _set_search_bounds(self, limits):
        bounds = ob.RealVectorBounds(3)
        for axis, (low, high) in enumerate(np.asarray(limits).reshape(3, 2)):
            bounds.setLow(axis, float(low))
            bounds.setHigh(axis, float(high))
        self.space.setBounds(bounds)
        # Physical collision resolution must survive both local and global search.
        resolution = min(0.01, 0.05 / self.space.getMaximumExtent())
        self.ss.getSpaceInformation().setStateValidityCheckingResolution(resolution)

    def _local_search_bounds(self, start, goal):
        start, goal = np.asarray(start), np.asarray(goal)
        # One start-to-goal distance of detour room on every side; the full
        # workspace remains available if this first search cannot connect them.
        padding = max(1.0, float(np.linalg.norm(goal - start)))
        full = np.asarray(self.env_bounds).reshape(3, 2)
        return np.column_stack((np.maximum(full[:, 0], np.minimum(start, goal) - padding),
                                np.minimum(full[:, 1], np.maximum(start, goal) + padding)))

    def _resample_by_distance(self, xyz_np, quat_wxyz_np, spacing_m=0.20, max_points=2000):
        if xyz_np.shape[0] <= 2 or spacing_m <= 0:
            return xyz_np, quat_wxyz_np

        diffs = np.linalg.norm(np.diff(xyz_np, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(diffs)])
        total = float(cum[-1])
        if total == 0.0:
            return xyz_np[:1], quat_wxyz_np[:1]

        targets = np.arange(0.0, total, spacing_m)
        if targets.size == 0 or targets[-1] < total:
            targets = np.concatenate([targets, [total]])

        if targets.size > max_points:
            stride = int(np.ceil(targets.size / max_points))
            targets = targets[::stride]
            if targets[-1] != total:
                targets = np.concatenate([targets, [total]])

        # segment index for each target
        j = np.searchsorted(cum, targets, side="right") - 1
        j = np.clip(j, 0, len(cum) - 2)

        # interpolation factor within segment
        seg_len = (cum[j + 1] - cum[j])
        w = np.zeros_like(targets)
        good = seg_len > 1e-12
        w[good] = (targets[good] - cum[j[good]]) / seg_len[good]
        w = w[:, None]

        # linear interpolate xyz
        xyz_rs = (1.0 - w) * xyz_np[j] + w * xyz_np[j + 1]

        # SLERP quats along normalized distance
        s = targets / total
        q0 = quat_wxyz_np[0]
        q1 = quat_wxyz_np[-1]
        q0_xyzw = np.array([q0[1], q0[2], q0[3], q0[0]], dtype=float)
        q1_xyzw = np.array([q1[1], q1[2], q1[3], q1[0]], dtype=float)

        from scipy.spatial.transform import Rotation as R, Slerp
        key_rots = R.from_quat(np.vstack([q0_xyzw, q1_xyzw]))
        slerp = Slerp([0.0, 1.0], key_rots)
        quat_xyzw = slerp(s).as_quat()
        quat_rs = np.column_stack([quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]])

        return xyz_rs, quat_rs


    def _valid_with_fcl(
        self,
        planner_world: PlannerWorld,
        safety_margin: float,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        z_min: float,
        z_max: float,
        max_abs_roll: float,
        max_abs_pitch: float,
        prediction_start_xyz: np.ndarray,
        dynamic_obstacle_prediction_speed: float,
        state,
    ):
        x, y, z = state.getX(), state.getY(), state.getZ()
        if not (x_min <= x <= x_max and y_min <= y <= y_max and z_min <= z <= z_max):
            return False

        # Orientation constraint, keep roll and pitch near zero
        q = state.rotation()
        # OMPL uses w x y z, scipy uses x y z w
        quat = [q.x, q.y, q.z, q.w]
        roll, pitch, yaw = R.from_quat(quat).as_euler("xyz", degrees=False)
        if abs(roll) > max_abs_roll or abs(pitch) > max_abs_pitch:
            return False
        pw = np.array([x, y, z], float)
        t_offset = self._dynamic_obstacle_time_offset(
            pw,
            prediction_start_xyz,
            dynamic_obstacle_prediction_speed,
        )

        is_start_state = np.linalg.norm(pw - prediction_start_xyz) <= 1e-6
        if is_start_state:
            # Permit escape from an inflated safety shell, but never bypass the
            # physical collision check for the measured start pose itself.
            return planner_world.is_state_valid_xyz(
                pw,
                safety_margin=0.0,
                t_offset=0.0,
            )

        if safety_margin is not None and safety_margin > 0.0:
            return planner_world.is_state_valid_xyz(pw, safety_margin=safety_margin, t_offset=t_offset)

        return planner_world.is_state_valid_xyz(pw, t_offset=t_offset)


    def _resolve_fcl_world(self, rclpy_node: Node) -> FCLWorld:
        if hasattr(rclpy_node, "fcl_world") and getattr(rclpy_node, "fcl_world") is not None:
            return rclpy_node.fcl_world

        # backend = getattr(rclpy_node, "uvms_backend", None)
        # if backend is not None and hasattr(backend, "fcl_world") and backend.fcl_world is not None:
        #     return backend.fcl_world

        raise RuntimeError(
            "FCL world is unavailable. Expected rclpy_node.fcl_world "
            "or rclpy_node.uvms_backend.fcl_world."
        )

    def _resolve_planner_world(self, rclpy_node: Node) -> PlannerWorld:
        if hasattr(rclpy_node, "planner_world") and getattr(rclpy_node, "planner_world") is not None:
            return rclpy_node.planner_world
        return PlannerWorld(fcl_world=self._resolve_fcl_world(rclpy_node))

    @staticmethod
    def _dynamic_obstacle_time_offset(
        xyz: np.ndarray,
        prediction_start_xyz: np.ndarray,
        dynamic_obstacle_prediction_speed: float,
    ) -> float:
        speed = max(0.0, float(dynamic_obstacle_prediction_speed))
        if speed <= 1e-9:
            return 0.0
        start = np.asarray(prediction_start_xyz, dtype=float).reshape(3)
        point = np.asarray(xyz, dtype=float).reshape(3)
        return float(np.linalg.norm(point - start) / speed)

    def _get_path_length_objective(self, si: ob.SpaceInformation, threshold: float | None = None):
        obj = ob.PathLengthOptimizationObjective(si)
        if threshold is not None:
            obj.setCostThreshold(ob.Cost(float(threshold)))
        return obj


    def plan_se3_path(
        self,
        start_xyz,
        start_quat_wxyz,
        goal_xyz,
        goal_quat_wxyz,
        time_limit=0.75,
        spacing_m=0.20,
        dense_interpolation=400,
        max_points=2000,
        planner_type: str = "Bitstar",   # "Bitstar" or "RRTstar"
        path_length_threshold: float | None = None,  # optional optimality threshold
        dynamic_obstacle_prediction_speed: float = 0.0,
        termination_requested=None,
    ):
        if not np.isfinite(time_limit) or time_limit <= 0:
            raise ValueError('time_limit must be finite and positive')
        deadline = monotonic() + float(time_limit)
        def interrupted():
            return bool(termination_requested is not None and termination_requested())
        def condition(phase_deadline):
            return ob.PlannerTerminationCondition(ob.PlannerTerminationConditionFn(
                lambda: interrupted() or monotonic() >= phase_deadline))
        if interrupted():
            return MotionPlanResult(is_success=False, kind=MotionPlanKind.PATH, message='Planning cancelled')
        # Reset planning data for a clean solve invocation.
        self.ss.clear()
        self._set_search_bounds(self.env_bounds)

        measured_start = np.asarray(start_xyz, dtype=float).reshape(3)
        world = self._resolve_planner_world(self.rclpy_node)
        try:
            start_xyz = world.planning_start(measured_start, self.env_bounds, self.start_bounds_tolerance)
        except ValueError as exc:
            return MotionPlanResult(is_success=False, kind=MotionPlanKind.PATH,
                                    message=f'Start rejected: {exc}. Recover to a clear pose before replanning.')
        connector_length = float(np.linalg.norm(start_xyz-measured_start))
        if connector_length:
            self.rclpy_node.get_logger().info(
                f'Planning boundary connector: measured={measured_start.tolist()}, '
                f'in_bounds={start_xyz.tolist()}, length={connector_length:g} m')
        prediction_start_xyz = np.asarray(start_xyz, dtype=float).reshape(3)
        dynamic_obstacle_prediction_speed = max(0.0, float(dynamic_obstacle_prediction_speed))
        x_min, x_max, y_min, y_max, z_min, z_max = self.env_bounds
        checker = ob.StateValidityCheckerFn(
            partial(
                self._valid_with_fcl,
                self._resolve_planner_world(self.rclpy_node),
                self.safety_margin,
                x_min,
                x_max,
                y_min,
                y_max,
                z_min,
                z_max,
                self.max_abs_roll,
                self.max_abs_pitch,
                prediction_start_xyz,
                dynamic_obstacle_prediction_speed,
            )
        )
        self.ss.setStateValidityChecker(checker)

        # fill poses
        s = self.start()
        s.setX(float(start_xyz[0])); s.setY(float(start_xyz[1])); s.setZ(float(start_xyz[2]))
        sr = s.rotation()
        sr.w = float(start_quat_wxyz[0]); sr.x = float(start_quat_wxyz[1])
        sr.y = float(start_quat_wxyz[2]); sr.z = float(start_quat_wxyz[3])

        g = self.goal()
        g.setX(float(goal_xyz[0])); g.setY(float(goal_xyz[1])); g.setZ(float(goal_xyz[2]))
        gr = g.rotation()
        gr.w = float(goal_quat_wxyz[0]); gr.x = float(goal_quat_wxyz[1])
        gr.y = float(goal_quat_wxyz[2]); gr.z = float(goal_quat_wxyz[3])

        # The measured start's checked connector is retained below; goals stay strict.
        world = self._resolve_planner_world(self.rclpy_node)
        for label, state in (('Start', s), ('Goal', g)):
            xyz = [state.getX(), state.getY(), state.getZ()]
            reason = world.invalid_position_reason(xyz, safety_margin=0. if label == 'Start' else self.safety_margin, bounds=self.env_bounds)
            if not reason and not self.ss.getSpaceInformation().isValid(state):
                reason = 'orientation violates planner roll/pitch limits'
            if reason:
                recovery = (' Reset the simulation to a clear pose before replanning.'
                            if label == 'Start' else ' Select a clear target.')
                return MotionPlanResult(is_success=False, kind=MotionPlanKind.PATH,
                                        message=f'{label} rejected: {reason}.{recovery}')
        self.space.enforceBounds(s)  # quaternion normalization only; XYZ checked above
        self.space.enforceBounds(g)
        si = self.ss.getSpaceInformation()
        self.ss.setStartAndGoalStates(self.start, self.goal)

        # Optimality objective, minimize path length, optional threshold
        objective = self._get_path_length_objective(si, path_length_threshold)
        self.ss.setOptimizationObjective(objective)

        planner = None
        # planner and resolution
        if planner_type == "RRTstar":
            planner = og.RRTstar(si)
        elif planner_type == "Bitstar":
            planner = og.BITstar(si)
        elif planner_type == "RRTConnect":
            planner = og.RRTConnect(si)

        if planner is None:
            return MotionPlanResult(
                is_success=False,
                kind=MotionPlanKind.PATH,
                message="Planner missing. Select planner",
            )
        
        # planner and resolution
        self.ss.setPlanner(planner)

        local_bounds = self._local_search_bounds(start_xyz, goal_xyz)
        full_bounds = np.asarray(self.env_bounds).reshape(3, 2)
        local_search = not np.array_equal(local_bounds, full_bounds)
        self._set_search_bounds(local_bounds)
        first_deadline = min(deadline, monotonic() + float(time_limit) * (0.5 if local_search else 1.0))
        solved = self.ss.solve(condition(first_deadline))
        if local_search and not interrupted() and monotonic() < deadline and not self.ss.haveExactSolutionPath():
            # Rebuild planner search data after changing the sampling domain.
            # Preserve start, goal, objective and the shared collision checker.
            self.ss.clear()
            self._set_search_bounds(full_bounds)
            solved = self.ss.solve(condition(deadline))
        if interrupted():
            return MotionPlanResult(is_success=False, kind=MotionPlanKind.PATH, message="Planning cancelled")
        if not solved:
            return MotionPlanResult(
                is_success=False,
                kind=MotionPlanKind.PATH,
                message="Planner did not find a solution",
            )

        if not self.ss.haveExactSolutionPath():
            return MotionPlanResult(
                is_success=False, kind=MotionPlanKind.PATH,
                message='Planner found only an approximate path; requested goal was not reached',
            )

        if not interrupted() and monotonic() < deadline:
            try:
                self.ss.simplifySolution(condition(min(deadline, monotonic() + 0.15 * float(time_limit))))
            except Exception as exc:
                self.rclpy_node.get_logger().warn(f"OMPL path simplification skipped: {exc}")
        if interrupted():
            return MotionPlanResult(is_success=False, kind=MotionPlanKind.PATH, message='Planning cancelled')

        path = self.ss.getSolutionPath()
        # Densify first for a smoother arc length estimate
        path.interpolate(int(dense_interpolation))

        # Collect the dense path
        xyz_dense, quat_dense = [], []
        for k in range(path.getStateCount()):
            st = path.getState(k)
            q = st.rotation()
            xyz_dense.append([st.getX(), st.getY(), st.getZ()])
            quat_dense.append([q.w, q.x, q.y, q.z])

        xyz_dense = np.asarray(xyz_dense, float)
        quat_dense = np.asarray(quat_dense, float)

        # Resample at fixed spatial spacing to keep PID errors modest
        xyz_rs, quat_rs = self._resample_by_distance(
            xyz_dense, quat_dense,
            spacing_m=float(spacing_m),
            max_points=int(max_points)
        )
        if connector_length:
            xyz_rs = np.vstack((measured_start, xyz_rs))
            quat_rs = np.vstack((quat_rs[0], quat_rs))

        # Compute final cost and raw geometric length of the solution path
        try:
            cost_obj = path.cost(objective)          # OMPL computes path cost here
            cost_val = float(cost_obj.value()) + connector_length
        except Exception:
            cost_val = None

        try:
            geom_length = float(path.length()) + connector_length
        except Exception:
            geom_length = None


        return MotionPlanResult(
            is_success=True,
            kind=MotionPlanKind.PATH,
            xyz=xyz_rs,
            quat_wxyz=quat_rs,
            path_length_cost=float(cost_val) if cost_val is not None else float("nan"),
            geom_length=float(geom_length) if geom_length is not None else float("nan"),
            message=(
                f"Planner found solution with {xyz_rs.shape[0]} waypoints at ~{spacing_m} m spacing"
                + (f", cost {cost_val:.3f}" if cost_val is not None else "")
                + (f", geom length {geom_length:.3f}" if geom_length is not None else "")
                + (f", checked boundary connector {connector_length:.6f} m" if connector_length else "")
            ),
        )


class Se3OmplPlannerBase(PlannerTemplate):
    ompl_planner_type: str = ""

    def __init__(self, node: Node):
        super().__init__(node)
        self._planner = OmplPlanner(
            node,
            safety_margin=float(node.safety_margin),
            env_bounds=tuple(float(v) for v in node.env_bounds),
            start_bounds_tolerance=getattr(node, 'start_bounds_tolerance', DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M),
        )

    def plan_vehicle(
        self,
        *,
        start_xyz,
        start_quat_wxyz,
        goal_xyz,
        goal_quat_wxyz,
        time_limit: float,
        robot_collision_radius: float,
        dynamic_obstacle_prediction_speed: float = 0.0,
        termination_requested=None,
    ) -> MotionPlanResult:
        return self._planner.plan_se3_path(
            start_xyz=start_xyz,
            start_quat_wxyz=start_quat_wxyz,
            goal_xyz=goal_xyz,
            goal_quat_wxyz=goal_quat_wxyz,
            time_limit=float(time_limit),
            planner_type=str(self.ompl_planner_type),
            dynamic_obstacle_prediction_speed=float(dynamic_obstacle_prediction_speed),
            termination_requested=termination_requested,
        )


class RrtStarPlanner(Se3OmplPlannerBase):
    registry_name = "RRTstar"
    ompl_planner_type = "RRTstar"


class BitStarPlanner(Se3OmplPlannerBase):
    registry_name = "Bitstar"
    ompl_planner_type = "Bitstar"


class RrtConnectPlanner(Se3OmplPlannerBase):
    registry_name = "RRTConnect"
    ompl_planner_type = "RRTConnect"
