import csv

import numpy as np

from simlab.controllers.cmd_replay import CmdReplayController



class _Logger:
    def __init__(self):
        self.messages = []

    def warn(self, *_args, **_kwargs):
        self.messages.append(("warn", _args))

    def error(self, *_args, **_kwargs):
        self.messages.append(("error", _args))

    def info(self, *_args, **_kwargs):
        self.messages.append(("info", _args))


class _Node:
    def __init__(self):
        self.logger = _Logger()

    def get_logger(self):
        return self.logger


def _controller(vehicle_mode="replay_command", manipulator_mode="replay_command"):
    controller = object.__new__(CmdReplayController)
    controller.node = _Node()
    controller.arm_dof = 4
    controller.time_column = CmdReplayController.DEFAULT_TIME_COLUMN
    controller.subsystem_mode = {
        "vehicle": vehicle_mode,
        "manipulator": manipulator_mode,
        "feedback_controller": "PID",
    }
    controller.repeats = 1
    controller.enabled = False
    controller.vehicle_columns = controller._parse_columns(
        ["ref_x", "ref_y", "ref_z", "ref_roll", "ref_pitch", "ref_yaw"],
        expected_size=6,
    )
    controller.arm_columns = controller._parse_columns(
        ["arm_ref_e", "arm_ref_d", "arm_ref_c", "arm_ref_b", "arm_ref_a"],
        expected_size=5,
    )
    controller.vehicle_reference_velocity_columns = controller._parse_columns(
        CmdReplayController.DEFAULT_VEHICLE_REFERENCE_VEL_COLUMNS,
        expected_size=6,
    )
    controller.vehicle_reference_acceleration_columns = controller._parse_columns(
        CmdReplayController.DEFAULT_VEHICLE_REFERENCE_ACC_COLUMNS,
        expected_size=6,
    )
    controller.arm_reference_velocity_columns = controller._parse_columns(
        CmdReplayController.DEFAULT_ARM_REFERENCE_VELOCITY_COLUMNS,
        expected_size=5,
    )
    controller.arm_reference_acceleration_columns = controller._parse_columns(
        CmdReplayController.DEFAULT_ARM_REFERENCE_ACCELERATION_COLUMNS,
        expected_size=5,
    )
    controller.times_sec = np.array([], dtype=float)
    controller.profile_name = ""
    controller.enabled = False
    controller._auto_start_pending = False
    controller._repeat_reset_requested = False
    controller._current_pass = 0
    controller._run_start_sim_time = None
    controller._last_sim_time = None
    controller._sample_time_sec = 0.0
    controller._reported_done = False
    controller._warned_time_jump = False
    controller.lifecycle_state = None
    return controller


def _write_csv(path, row):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def test_vehicle_columns_are_reference_pose_in_track_reference_mode(tmp_path):
    path = tmp_path / "commands.csv"
    _write_csv(
        path,
        {
            "time_sec": 0.0,
            "vehicle_fx": 10.0,
            "vehicle_fy": 11.0,
            "vehicle_fz": 12.0,
            "vehicle_tx": 13.0,
            "vehicle_ty": 14.0,
            "vehicle_tz": 15.0,
            "ref_x": 1.0,
            "ref_y": 2.0,
            "ref_z": 3.0,
            "ref_roll": 4.0,
            "ref_pitch": 5.0,
            "ref_yaw": 6.0,
        },
    )

    controller = _controller(vehicle_mode="track_reference")
    controller._load_csv(str(path))

    np.testing.assert_allclose(controller.vehicle_reference_pose[0], [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(controller.vehicle_command_at(0), [0, 0, 0, 0, 0, 0])


def test_vehicle_columns_are_direct_commands_in_replay_command_mode(tmp_path):
    path = tmp_path / "commands.csv"
    _write_csv(
        path,
        {
            "time_sec": 0.0,
            "ref_x": 10.0,
            "ref_y": 11.0,
            "ref_z": 12.0,
            "ref_roll": 13.0,
            "ref_pitch": 14.0,
            "ref_yaw": 15.0,
            "target_ned_x": 1.0,
            "target_ned_y": 2.0,
            "target_ned_z": 3.0,
            "target_ned_roll": 4.0,
            "target_ned_pitch": 5.0,
            "target_ned_yaw": 6.0,
        },
    )

    controller = _controller(vehicle_mode="replay_command")
    controller._load_csv(str(path))

    np.testing.assert_allclose(controller.vehicle_command_at(0), [10, 11, 12, 13, 14, 15])
    np.testing.assert_allclose(controller.vehicle_reference_pose[0], [0, 0, 0, 0, 0, 0])
