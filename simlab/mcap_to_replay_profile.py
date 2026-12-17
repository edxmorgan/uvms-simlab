from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
from bisect import bisect_right
from pathlib import Path

import rosbag2_py
from control_msgs.msg import DynamicJointState
from simlab.msg import ReferenceTargets
from rclpy.serialization import deserialize_message
from std_msgs.msg import String


ARM_AXES = ("e", "d", "c", "b", "a")
VEHICLE_INTERFACES = (
    "force.x",
    "force.y",
    "force.z",
    "torque.x",
    "torque.y",
    "torque.z",
)
VEHICLE_COLUMNS = (
    "vehicle_fx",
    "vehicle_fy",
    "vehicle_fz",
    "vehicle_tx",
    "vehicle_ty",
    "vehicle_tz",
)
ARM_COLUMNS = (
    "tau_axis_e",
    "tau_axis_d",
    "tau_axis_c",
    "tau_axis_b",
    "tau_axis_a",
)
TARGET_COLUMNS = (
    "target_ned_x",
    "target_ned_y",
    "target_ned_z",
    "target_ned_roll",
    "target_ned_pitch",
    "target_ned_yaw",
    "target_body_u",
    "target_body_v",
    "target_body_w",
    "target_body_p",
    "target_body_q",
    "target_body_r",
    "target_body_du",
    "target_body_dv",
    "target_body_dw",
    "target_body_dp",
    "target_body_dq",
    "target_body_dr",
    "arm_ref_axis_e",
    "arm_ref_axis_d",
    "arm_ref_axis_c",
    "arm_ref_axis_b",
    "arm_ref_axis_a",
    "arm_dref_axis_e",
    "arm_dref_axis_d",
    "arm_dref_axis_c",
    "arm_dref_axis_b",
    "arm_dref_axis_a",
    "arm_ddref_axis_e",
    "arm_ddref_axis_d",
    "arm_ddref_axis_c",
    "arm_ddref_axis_b",
    "arm_ddref_axis_a",
)
VEHICLE_REFERENCE_POSE_COLUMNS = TARGET_COLUMNS[0:6]
VEHICLE_REFERENCE_VELOCITY_COLUMNS = TARGET_COLUMNS[6:12]
VEHICLE_REFERENCE_ACCELERATION_COLUMNS = TARGET_COLUMNS[12:18]
ARM_REFERENCE_POSITION_COLUMNS = TARGET_COLUMNS[18:23]
ARM_REFERENCE_VELOCITY_COLUMNS = TARGET_COLUMNS[23:28]
ARM_REFERENCE_ACCELERATION_COLUMNS = TARGET_COLUMNS[28:33]
TOOL_POSE_COLUMNS = tuple('tool_ref_'+axis for axis in ('x','y','z','roll','pitch','yaw'))
TOOL_VELOCITY_COLUMNS = tuple('tool_ref_v'+axis for axis in ('x','y','z'))


def _recorded_tool_references(bag_path, storage_id, robot_prefix, start_time, end_time):
    reader = _open_reader(bag_path, storage_id)
    topic = f'/{robot_prefix}/performance/kinematics'
    if _topic_type_map(reader).get(topic) != 'std_msgs/msg/String':
        return {}
    values = {}
    for name, data, _ in _window_messages(reader, start_time, end_time):
        if name != topic:
            continue
        payload = json.loads(deserialize_message(data, String).data)
        reference = payload.get('reference', {})
        if 'tool_pose' not in reference or 'tool_velocity' not in reference:
            continue
        stamp = payload.get('reference_stamp_ns')
        if not isinstance(stamp, int):
            raise ValueError('recorded tool reference requires a reference timestamp')
        frames = payload.get('frames', {})
        if not frames.get('tool_pose', '').startswith('map NWU:'):
            raise ValueError('unsupported recorded tool reference frame')
        value = (_fixed_vector(reference['tool_pose'], 6), _fixed_vector(reference['tool_velocity'], 3))
        if stamp in values and values[stamp] != value:
            raise ValueError('conflicting tool references share a reference timestamp')
        values[stamp] = value
    return values


REFERENCE_TOPIC_TYPE = "simlab/msg/ReferenceTargets"


def _interface_value(msg: DynamicJointState, name: str, interface: str, default: float = 0.0) -> float:
    try:
        joint_index = msg.joint_names.index(name)
        values = msg.interface_values[joint_index]
        interface_index = values.interface_names.index(interface)
        return float(values.values[interface_index])
    except (ValueError, IndexError):
        return float(default)


def _has_name(msg: DynamicJointState, name: str) -> bool:
    return name in msg.joint_names


def _finite(values: list[float]) -> bool:
    return all(math.isfinite(v) for v in values)


def _open_reader(bag_path: Path, storage_id: str) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions("", "")
    reader.open(storage_options, converter_options)
    return reader


def _window_messages(reader, start_time=0.0, end_time=None):
    """Crop by bag receive time, independently of a robot's resettable clock."""
    origin = (reader.get_metadata().starting_time.nanoseconds
              if start_time or end_time is not None else None)
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if origin is not None:
            elapsed = (stamp - origin) * 1e-9
            if elapsed < start_time or (end_time is not None and elapsed >= end_time):
                continue
        yield topic, data, stamp


def _topic_type_map(reader: rosbag2_py.SequentialReader) -> dict[str, str]:
    return {topic.name: topic.type for topic in reader.get_all_topics_and_types()}


def _message_time_sec(msg, fallback_stamp_ns: int) -> float:
    stamp = getattr(msg, "header", None)
    if stamp is not None:
        return float(stamp.stamp.sec) + float(stamp.stamp.nanosec) * 1e-9
    return float(fallback_stamp_ns) * 1e-9


def _reference_topic(prefix: str) -> str:
    return f"/{prefix}/reference/targets"


def _fixed_vector(values, size: int) -> list[float]:
    out = [float(value) for value in values]
    if len(out) != size or not _finite(out):
        raise ValueError(f'reference must contain exactly {size} finite values')
    return out


def _reference_samples(
    bag_path: Path,
    *,
    storage_id: str,
    robot_prefix: str,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> list[tuple[float, dict[str, list[float]]]]:
    reader = _open_reader(bag_path, storage_id)
    topic_types = _topic_type_map(reader)
    reference_topic = _reference_topic(robot_prefix)
    if topic_types.get(reference_topic) != REFERENCE_TOPIC_TYPE:
        return []

    samples = []
    tools = _recorded_tool_references(bag_path, storage_id, robot_prefix, start_time, end_time)

    for topic, data, stamp in _window_messages(reader, start_time, end_time):
        if topic != reference_topic:
            continue
        msg = deserialize_message(data, ReferenceTargets)
        tool = None
        if tools:
            ns = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            if ns not in tools:
                raise ValueError('no recorded tool reference matches a reference sample')
            tool = tools[ns]
        samples.append(
            (
                _message_time_sec(msg, stamp),
                {
                    "target_ned_pose": _fixed_vector(msg.ned_pose, 6),
                    "target_body_vel": _fixed_vector(msg.body_velocity, 6),
                    "target_body_acc": _fixed_vector(msg.body_acceleration, 6),
                    "arm_ref": _fixed_vector(msg.arm_position, 5),
                    "arm_dref": _fixed_vector(msg.arm_velocity, 5),
                    "arm_ddref": _fixed_vector(msg.arm_acceleration, 5),
                    **({'tool_pose': tool[0], 'tool_velocity': tool[1]} if tool is not None else {}),
                },
            )
        )

    unique = []
    for sample in samples:
        if unique and sample[0] < unique[-1][0]:
            raise ValueError('reference timestamps must increase; select one uninterrupted recording')
        if unique and sample[0] == unique[-1][0]:
            if sample[1] != unique[-1][1]:
                raise ValueError('conflicting references have the same timestamp')
            continue  # Identical retransmission does not change the reference.
        unique.append(sample)
    return unique


def _reference_at_or_before(
    samples: list[tuple[float, dict[str, list[float]]]],
    stamp_sec: float,
    max_age_sec: float,
) -> dict[str, list[float]] | None:
    if not samples:
        return None
    index = bisect_right(samples, stamp_sec, key=lambda item: item[0]) - 1
    if index < 0:
        return None
    best_time, best_value = samples[index]
    if max_age_sec >= 0.0 and stamp_sec - best_time > max_age_sec:
        return None
    return best_value


def _extract_reference_rows(
    bag_path: Path, *, storage_id: str, topic: str, robot_prefix: str, max_gap_sec: float,
    start_time: float = 0.0, end_time: float | None = None,
) -> tuple[list[dict[str, float]], dict[str, list[float]]]:
    """Preserve the recorded reference clock; state is used only for reset.

    Reference replay never replays recorded effort or substitutes measured
    motion for a missing target. The initial state must precede the reference.
    """
    samples = _reference_samples(bag_path, storage_id=storage_id, robot_prefix=robot_prefix,
                                 start_time=start_time, end_time=end_time)
    if len(samples) < 2:
        raise ValueError('reference replay requires at least two recorded ReferenceTargets messages')
    if not math.isfinite(max_gap_sec) or max_gap_sec <= 0:
        raise ValueError('reference maximum gap must be finite and positive')
    if any(b[0] - a[0] > max_gap_sec for a, b in zip(samples, samples[1:])):
        raise ValueError('recorded reference gap exceeds the allowed interval; replay would hide missing data')
    first = samples[0][0]
    reader = _open_reader(bag_path, storage_id)
    if _topic_type_map(reader).get(topic) != 'control_msgs/msg/DynamicJointState':
        raise ValueError('recorded dynamic states are required to initialize reference replay')
    vehicle = f'{robot_prefix}IOs'
    joints = [f'{robot_prefix}_axis_{axis}' for axis in ARM_AXES]
    reset = None
    reset_time = -math.inf
    for name, data, stamp in _window_messages(reader, max(0., start_time-max_gap_sec), end_time):
        if name != topic:
            continue
        msg = deserialize_message(data, DynamicJointState)
        time = _message_time_sec(msg, stamp)
        if time > first or time < reset_time or first - time > max_gap_sec:
            continue
        fields = {
            joint: dict(zip(group.interface_names, group.values))
            for joint, group in zip(msg.joint_names, msg.interface_values)
        }
        try:
            value = {
                'manipulator_position': [fields[j]['position'] for j in joints],
                'manipulator_velocity': [fields[j]['velocity'] for j in joints],
                'vehicle_pose': [fields[vehicle][k] for k in (
                    'position.x', 'position.y', 'position.z', 'roll', 'pitch', 'yaw')],
                'vehicle_twist': [fields[vehicle][k] for k in (
                    'velocity.x', 'velocity.y', 'velocity.z',
                    'angular_velocity.x', 'angular_velocity.y', 'angular_velocity.z')],
                'vehicle_wrench': [0.0] * 6,
            }
        except KeyError:
            continue
        if not all(_finite(v) for v in value.values()):
            continue
        reset, reset_time = value, time
    if reset is None:
        raise ValueError('no complete, finite state precedes the first reference within the allowed interval')
    rows = []
    for stamp, reference in samples:
        values = [value for key in ('target_ned_pose', 'target_body_vel', 'target_body_acc',
                                    'arm_ref', 'arm_dref', 'arm_ddref')
                  for value in reference[key]]
        row = dict(time_sec=stamp - first, **dict(zip(TARGET_COLUMNS, values)))
        if 'tool_pose' in reference:
            row.update(zip(TOOL_POSE_COLUMNS, reference['tool_pose']))
            row.update(zip(TOOL_VELOCITY_COLUMNS, reference['tool_velocity']))
        rows.append(row)
    return rows, reset


def _target_row(
    reference_samples: list[tuple[float, dict[str, list[float]]]],
    *,
    time_sec: float,
    stamp_sec: float,
    max_age_sec: float,
) -> dict[str, float]:
    reference = _reference_at_or_before(reference_samples, stamp_sec, max_age_sec)
    if reference is None:
        return {"time_sec": time_sec}
    target_ned_pose = reference["target_ned_pose"]
    target_body_vel = reference["target_body_vel"]
    target_body_acc = reference["target_body_acc"]
    arm_ref = reference["arm_ref"]
    arm_dref = reference["arm_dref"]
    arm_ddref = reference["arm_ddref"]
    values = [*target_ned_pose, *target_body_vel, *target_body_acc, *arm_ref, *arm_dref, *arm_ddref]
    row = {"time_sec": time_sec}
    row.update(dict(zip(TARGET_COLUMNS, values)))
    if 'tool_pose' in reference:
        row.update(zip(TOOL_POSE_COLUMNS, reference['tool_pose']))
        row.update(zip(TOOL_VELOCITY_COLUMNS, reference['tool_velocity']))
    return row


def _required_interface(msg, name, interface):
    value = _interface_value(msg, name, interface, default=math.nan)
    if not math.isfinite(value):
        raise ValueError(f'missing or non-finite recorded interface: {name}/{interface}')
    return value


def _reset_values(msg, vehicle_name, arm_names):
    return {
        'manipulator_position': [_required_interface(msg, name, 'position') for name in arm_names],
        'manipulator_velocity': [_required_interface(msg, name, 'velocity') for name in arm_names],
        'vehicle_pose': [_required_interface(msg, vehicle_name, key) for key in (
            'position.x', 'position.y', 'position.z', 'roll', 'pitch', 'yaw')],
        'vehicle_twist': [_required_interface(msg, vehicle_name, key) for key in (
            'velocity.x', 'velocity.y', 'velocity.z',
            'angular_velocity.x', 'angular_velocity.y', 'angular_velocity.z')],
        'vehicle_wrench': [0.0] * 6,
    }


def _extract_rows(
    bag_path: Path,
    *,
    storage_id: str,
    topic: str,
    robot_prefix: str,
    arm_interface: str,
    sample_period: float,
    target_max_age_sec: float,
    vehicle_mode: str = 'replay_command',
    manipulator_mode: str = 'replay_command',
    start_time: float = 0.0,
    end_time: float | None = None,
) -> tuple[list[dict[str, float]], dict[str, list[float]]]:
    reader = _open_reader(bag_path, storage_id)
    topic_types = _topic_type_map(reader)
    if topic not in topic_types:
        raise RuntimeError(f"topic '{topic}' not found in bag")
    if topic_types[topic] != "control_msgs/msg/DynamicJointState":
        raise RuntimeError(f"topic '{topic}' has type '{topic_types[topic]}', expected control_msgs/msg/DynamicJointState")

    vehicle_name = f"{robot_prefix}IOs"
    arm_names = [f"{robot_prefix}_axis_{axis}" for axis in ARM_AXES]
    rows = []
    reset = None
    first_sim_time = None
    previous_time, previous_values = None, None
    last_written_time = -math.inf
    needs_references = 'track_reference' in (vehicle_mode, manipulator_mode)
    target_samples = (_reference_samples(bag_path, storage_id=storage_id, robot_prefix=robot_prefix,
                        start_time=max(0., start_time-target_max_age_sec), end_time=end_time)
                      if needs_references else [])

    for bag_topic, data, stamp in _window_messages(reader, start_time, end_time):
        if bag_topic != topic:
            continue
        msg = deserialize_message(data, DynamicJointState)
        if not _has_name(msg, vehicle_name) and not any(_has_name(msg, name) for name in arm_names):
            continue
        initial_state = _reset_values(msg, vehicle_name, arm_names)
        vehicle = ([_required_interface(msg, vehicle_name, key) for key in VEHICLE_INTERFACES]
                   if vehicle_mode == 'replay_command' else [0.] * 6)
        arm = ([_required_interface(msg, name, arm_interface) for name in arm_names]
               if manipulator_mode == 'replay_command' else [0.] * len(arm_names))
        sim_time = _interface_value(msg, vehicle_name, 'sim_time', default=math.nan)
        if not math.isfinite(sim_time):
            sim_time = _message_time_sec(msg, stamp)
        if not math.isfinite(sim_time):
            raise ValueError('recorded state timestamp must be finite')
        values = (vehicle, arm, initial_state)
        if previous_time is not None:
            if sim_time < previous_time:
                raise ValueError('state clock moved backwards; select one uninterrupted recording with --start-time/--end-time')
            if sim_time == previous_time:
                if values != previous_values:
                    raise ValueError('conflicting states have the same timestamp')
                continue
        previous_time, previous_values = sim_time, values
        if first_sim_time is None:
            first_sim_time, reset = sim_time, initial_state
        time_sec = sim_time - first_sim_time
        if sample_period > 0.0 and rows and (time_sec - last_written_time) < sample_period:
            continue
        row = dict(time_sec=time_sec, **dict(zip(VEHICLE_COLUMNS, vehicle)), **dict(zip(ARM_COLUMNS, arm)))
        if needs_references:
            row.update(_target_row(target_samples, time_sec=time_sec,
                stamp_sec=_message_time_sec(msg, stamp), max_age_sec=target_max_age_sec))
        rows.append(row)
        last_written_time = time_sec

    if not rows:
        raise RuntimeError(f"no samples found for robot prefix '{robot_prefix}' on topic '{topic}'")
    if len(rows) < 2:
        raise ValueError('replay requires at least two distinct recorded samples; reduce --sample-period')
    return rows, reset


def _write_commands_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fieldnames = tuple(key for key in ("time_sec", *VEHICLE_COLUMNS, *ARM_COLUMNS, *TARGET_COLUMNS, *TOOL_POSE_COLUMNS, *TOOL_VELOCITY_COLUMNS)
                      if key in rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format(float(row[key]), '.17g') for key in fieldnames})


def _replay_manifest(args, reset: dict[str, list[float]]) -> dict:
    columns = {}
    if args.vehicle_mode == "replay_command":
        columns["vehicle"] = list(VEHICLE_COLUMNS)
    if args.vehicle_mode == "track_reference":
        columns["vehicle"] = list(VEHICLE_REFERENCE_POSE_COLUMNS)
        columns["vehicle_velocity"] = list(VEHICLE_REFERENCE_VELOCITY_COLUMNS)
        columns["vehicle_acceleration"] = list(VEHICLE_REFERENCE_ACCELERATION_COLUMNS)
    if args.manipulator_mode == "replay_command":
        columns["manipulator"] = list(ARM_COLUMNS)
    if args.manipulator_mode == "track_reference":
        columns["manipulator"] = list(ARM_REFERENCE_POSITION_COLUMNS)
        columns["manipulator_velocity"] = list(ARM_REFERENCE_VELOCITY_COLUMNS)
        columns["manipulator_acceleration"] = list(ARM_REFERENCE_ACCELERATION_COLUMNS)

    return {
        "csv": "commands.csv",
        "time_column": "time_sec",
        "columns": columns,
        "playback": {
            "repeats": int(args.repeats),
        },
        "subsystem_mode": {
            "vehicle": str(args.vehicle_mode),
            "manipulator": str(args.manipulator_mode),
            "feedback_controller": str(args.feedback_controller),
        },
        "reset": {
            "hardware_settle": {
                "controller": "PID",
                "position_tolerance": 0.18,
                "velocity_tolerance": 0.03,
                "vehicle_position_tolerance": 0.08,
                "vehicle_velocity_tolerance": 0.05,
                "timeout_sec": 30.0,
            },
            "reset_manipulator": True,
            "reset_vehicle": True,
            "require_release_after_reset": False,
            "manipulator": {
                "enabled": True,
                "position": reset["manipulator_position"],
                "velocity": reset["manipulator_velocity"],
            },
            "vehicle": {
                "enabled": True,
                "pose": reset["vehicle_pose"],
                "twist": reset["vehicle_twist"],
                "wrench": reset["vehicle_wrench"],
            },
            "robot_dynamics_profile": str(args.dynamics_profile),
        },
        "recording": {
            "enabled": False,
        },
    }


def _publish_profile(profile_dir, rows, manifest, *, force):
    """Prepare both files before replacing a profile; restore it if commit fails."""
    profile_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.replay-', dir=profile_dir.parent) as workspace:
        workspace = Path(workspace)
        staged, previous = workspace / 'next', workspace / 'previous'
        staged.mkdir()
        if profile_dir.exists():
            if not force:
                raise FileExistsError(f'profile already exists: {profile_dir}; pass --force to overwrite')
            if profile_dir.is_symlink() or not profile_dir.is_dir():
                raise ValueError('existing profile must be a directory, not a symlink or file')
            shutil.copytree(profile_dir, staged, dirs_exist_ok=True, symlinks=True)
        # Generated files must be local to the staged profile, even when the
        # previous profile linked them to another data set.
        for name in ('commands.csv', 'replay.json'):
            (staged / name).unlink(missing_ok=True)
        _write_commands_csv(staged / 'commands.csv', rows)
        (staged / 'replay.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n',
                                          encoding='utf-8')
        if profile_dir.exists():
            profile_dir.rename(previous)
        try:
            staged.rename(profile_dir)
        except Exception:
            if previous.exists():
                previous.rename(profile_dir)
            raise


def _default_output_root() -> Path:
    cwd_source_root = Path.cwd() / "src" / "uvms-simlab" / "resource" / "playback_profile"
    if cwd_source_root.exists():
        return cwd_source_root

    local_source_root = Path(__file__).resolve().parents[1] / "resource" / "playback_profile"
    if local_source_root.exists():
        return local_source_root

    return Path.cwd() / "playback_profile"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert one robot stream from a rosbag2 MCAP recording into a CmdReplay profile."
    )
    parser.add_argument("bag", help="rosbag2 bag directory, not the .mcap file inside it")
    parser.add_argument("profile", help="new replay profile name")
    parser.add_argument("--robot-prefix", required=True, help="robot prefix to extract, for example robot_1_")
    parser.add_argument("--output-root", default=str(_default_output_root()), help="directory that contains replay profiles")
    parser.add_argument("--topic", default="dynamic_joint_states", help="DynamicJointState topic recorded in the bag")
    parser.add_argument("--storage-id", default="mcap", help="rosbag2 storage id")
    parser.add_argument("--dynamics-profile", default="dory_alpha", help="robot dynamics profile referenced by replay.json")
    parser.add_argument("--arm-interface", default="effort", help="joint interface used as replay arm effort")
    parser.add_argument("--sample-period", type=float, default=0.0, help="minimum output sample period in seconds; 0 keeps every sample")
    parser.add_argument("--target-max-age", type=float, default=0.25, help="maximum allowed time offset when aligning desired target topics")
    parser.add_argument("--repeats", type=int, default=1, help="number of replay passes")
    parser.add_argument("--start-time", type=float, default=0.0,
                        help="start offset in seconds from the beginning of the bag")
    parser.add_argument("--end-time", type=float, default=None,
                        help="exclusive end offset in seconds from the beginning of the bag")
    subsystem_modes = ("replay_command", "track_reference", "hold_initial", "zero_command")
    parser.add_argument("--vehicle-mode", choices=subsystem_modes, default="replay_command")
    parser.add_argument("--manipulator-mode", choices=subsystem_modes, default="replay_command")
    parser.add_argument("--feedback-controller", default="PID")
    parser.add_argument("--force", action="store_true", help="overwrite an existing profile directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if (not args.profile.strip() or args.profile in ('.', '..')
            or Path(args.profile).name != args.profile or '/' in args.profile or '\\' in args.profile):
        raise ValueError('profile must be a single nonempty directory name')
    if not args.robot_prefix.strip():
        raise ValueError('robot prefix is required')
    if not math.isfinite(args.sample_period) or args.sample_period < 0:
        raise ValueError('sample period must be finite and nonnegative')
    if not math.isfinite(args.target_max_age) or args.target_max_age <= 0:
        raise ValueError('target maximum age must be finite and positive')
    if args.repeats < 1:
        raise ValueError('repeats must be positive')
    if not math.isfinite(args.start_time) or args.start_time < 0:
        raise ValueError('start time must be finite and nonnegative')
    if args.end_time is not None and (not math.isfinite(args.end_time) or args.end_time <= args.start_time):
        raise ValueError('end time must be finite and greater than start time')
    bag_path = Path(args.bag).expanduser().resolve()
    if not bag_path.exists():
        raise SystemExit(f"bag path does not exist: {bag_path}")
    if bag_path.is_file():
        raise SystemExit("bag path must be the rosbag2 directory, not the .mcap file")

    output_root = Path(args.output_root).expanduser().resolve()
    profile_dir = output_root / args.profile
    if profile_dir.exists() and not args.force:
        raise SystemExit(f"profile already exists: {profile_dir}; pass --force to overwrite")
    if args.vehicle_mode == args.manipulator_mode == 'track_reference':
        if args.sample_period != 0:
            raise ValueError('reference replay preserves every recorded sample; use --sample-period 0')
        rows, reset = _extract_reference_rows(
            bag_path, storage_id=args.storage_id, topic=args.topic,
            robot_prefix=args.robot_prefix, max_gap_sec=args.target_max_age,
            start_time=args.start_time, end_time=args.end_time)
    else:
        rows, reset = _extract_rows(
            bag_path,
            storage_id=args.storage_id,
            topic=args.topic,
            robot_prefix=args.robot_prefix,
            arm_interface=args.arm_interface,
            sample_period=float(args.sample_period),
            target_max_age_sec=float(args.target_max_age),
            vehicle_mode=args.vehicle_mode,
            manipulator_mode=args.manipulator_mode,
            start_time=args.start_time,
            end_time=args.end_time,
        )
        if 'track_reference' in (args.vehicle_mode, args.manipulator_mode):
            if any(not all(key in row for key in TARGET_COLUMNS) for row in rows):
                raise ValueError('mixed reference replay requires fresh causal references for every state sample')
        else:
            # Direct command playback does not need reference fields. Never
            # manufacture zero targets for an unavailable reference topic.
            rows = [{key: value for key, value in row.items() if key not in TARGET_COLUMNS}
                    for row in rows]
    manifest = _replay_manifest(args, reset)
    if all(key in rows[0] for key in TOOL_POSE_COLUMNS+TOOL_VELOCITY_COLUMNS):
        manifest['tool_reference'] = dict(frame='map_nwu', pose_columns=TOOL_POSE_COLUMNS,
                                         velocity_columns=TOOL_VELOCITY_COLUMNS)
    manifest['source'] = dict(bag=str(bag_path), robot_prefix=args.robot_prefix, topic=args.topic,
        start_time_sec=args.start_time, end_time_sec=args.end_time,
        arm_interface=args.arm_interface,
        time_window_clock='bag receive time',
        playback_clock=('reference message stamp' if args.vehicle_mode == args.manipulator_mode == 'track_reference'
                        else 'recorded sim_time, falling back to message stamp'))
    _publish_profile(profile_dir, rows, manifest, force=args.force)

    duration = rows[-1]["time_sec"] - rows[0]["time_sec"]
    print(f"wrote replay profile: {profile_dir}")
    print(f"samples: {len(rows)}, duration: {duration:.3f}s, robot_prefix: {args.robot_prefix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
