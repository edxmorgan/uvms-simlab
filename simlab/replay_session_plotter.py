#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ARM_AXES = ("e", "d", "c", "b", "a")
ARM_ALIAS = {
    "axis_e": "e",
    "axis_d": "d",
    "axis_c": "c",
    "axis_b": "b",
    "e": "e",
    "d": "d",
    "c": "c",
    "b": "b",
    "axis_a": "a",
    "a": "a",
}
VEHICLE_POSE = (
    ("x", "x [m]"),
    ("y", "y [m]"),
    ("z", "z [m]"),
    ("yaw", "yaw [rad]"),
)
VEHICLE_WRENCH = (
    ("fx", "Fx [N]"),
    ("fy", "Fy [N]"),
    ("fz", "Fz [N]"),
    ("tx", "Tx [Nm]"),
    ("ty", "Ty [Nm]"),
    ("tz", "Tz [Nm]"),
)
VEHICLE_POSE_NAMES = tuple(name for name, _ in VEHICLE_POSE)
VEHICLE_WRENCH_NAMES = tuple(name for name, _ in VEHICLE_WRENCH)


def has_columns(frame: pd.DataFrame, columns: list[str]) -> bool:
    return all(column in frame.columns for column in columns)


def any_nonzero(frame: pd.DataFrame, columns: list[str]) -> bool:
    present = [column for column in columns if column in frame.columns]
    if not present:
        return False
    return bool((frame[present].abs().sum(axis=1) > 1.0e-12).any())


def plot_columns(ax, frame: pd.DataFrame, time_col: str, items: list[tuple[str, str, str]], ylabel: str) -> bool:
    plotted = False
    for column, label, line_format in items:
        if column in frame.columns:
            ax.plot(frame[time_col], frame[column], line_format, label=label)
            plotted = True
    if plotted:
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", ncols=2)
    return plotted


def parse_csv_filter(value: str | None, allowed: tuple[str, ...], aliases: dict[str, str] | None = None) -> tuple[str, ...]:
    if value is None or value.strip().lower() in {"", "all"}:
        return allowed
    aliases = aliases or {}
    selected = []
    for raw_item in value.split(","):
        item = raw_item.strip().lower()
        if not item:
            continue
        item = aliases.get(item, item)
        if item not in allowed:
            raise ValueError(f"Invalid selection '{raw_item}'. Allowed: {', '.join(allowed)}")
        if item not in selected:
            selected.append(item)
    return tuple(selected)


def arm_items(
    measured_prefix: str,
    ref_prefix: str | None = None,
    axes: tuple[str, ...] = ARM_AXES,
) -> list[tuple[str, str, str]]:
    items = []
    for axis in axes:
        items.append((f"{measured_prefix}_{axis}", f"{axis} measured", "-"))
        if ref_prefix is not None:
            items.append((f"{ref_prefix}_{axis}", f"{axis} reference", "--"))
    return items


def vehicle_pose_items(dofs: tuple[str, ...] = VEHICLE_POSE_NAMES) -> list[tuple[str, str, str]]:
    items = []
    for name, _ in VEHICLE_POSE:
        if name not in dofs:
            continue
        items.append((f"vehicle_{name}", f"{name} measured", "-"))
        items.append((f"target_vehicle_{name}", f"{name} reference", "--"))
    return items


def vehicle_wrench_items(dofs: tuple[str, ...] = VEHICLE_WRENCH_NAMES) -> list[tuple[str, str, str]]:
    items = []
    for name, _ in VEHICLE_WRENCH:
        if name not in dofs:
            continue
        items.append((f"wrench_vehicle_{name}", f"{name} reported", "-"))
        items.append((f"cmd_vehicle_{name}", f"{name} command", "--"))
    return items


def replay_kind(frame: pd.DataFrame) -> str:
    arm_ref_cols = [f"ref_alpha_axis_{axis}" for axis in ARM_AXES]
    vehicle_ref_cols = [f"target_vehicle_{name}" for name, _ in VEHICLE_POSE]
    if any_nonzero(frame, arm_ref_cols + vehicle_ref_cols):
        return "reference replay"

    raw_arm_cols = [f"cmd_tau_axis_{axis}" for axis in ARM_AXES]
    raw_vehicle_cols = [f"cmd_vehicle_{name}" for name, _ in VEHICLE_WRENCH]
    if any_nonzero(frame, raw_arm_cols + raw_vehicle_cols):
        return "raw command replay"
    return "replay"


def resolve_session_path(session=None):
    if session:
        path = Path(session).expanduser().resolve()
        return path / 'mcap' if (path / 'mcap').is_dir() else path
    root = Path('~/ros_ws/recordings').expanduser()
    bags = list(root.glob('*/mcap/metadata.yaml'))
    if not bags:
        raise FileNotFoundError(f'No MCAP sessions found in {root}')
    return max(bags, key=lambda path: path.stat().st_mtime).parent


def load_session_frame(path, robot_prefix=None, pass_index=None, replay_id=None):
    """Read authoritative replay samples; explicit CSVs support historical data."""
    path = Path(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path)
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from std_msgs.msg import String
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    rows = []
    groups = set()
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if not topic.endswith('/replay/session'):
            continue
        event = json.loads(deserialize_message(data, String).data)
        if event.get('schema') != 'simlab.replay_session.v1' or event.get('event') != 'sample':
            continue
        if robot_prefix is not None and event.get('robot_prefix') != robot_prefix:
            continue
        if pass_index is not None and event.get('pass_index') != pass_index:
            continue
        if replay_id is not None and event.get('replay_id') != replay_id:
            continue
        groups.add((event.get('robot_prefix'), event.get('profile'), event.get('pass_index'), event.get('replay_id')))
        rows.append(event['row'])
    if len(groups) > 1:
        raise ValueError(f'Multiple replay passes found: {sorted(groups, key=str)}. '
                         'Select --robot-prefix, --pass-index, or --replay-id.')
    if not rows:
        raise ValueError(f'No matching replay samples found in {path}')
    return pd.DataFrame(rows)


def build_plot(
    csv_path: Path,
    time_col: str = "replay_time_sec",
    arm: str = "all",
    vehicle_pose: str = "all",
    vehicle_wrench: str = "all",
    only: str = "all",
    robot_prefix=None,
    pass_index=None,
    replay_id=None,
):
    frame = load_session_frame(csv_path, robot_prefix, pass_index, replay_id)
    if time_col not in frame.columns:
        raise KeyError(f"Missing time column: {time_col}")

    kind = replay_kind(frame)
    arm_axes = parse_csv_filter(arm, ARM_AXES, ARM_ALIAS)
    vehicle_pose_dofs = parse_csv_filter(vehicle_pose, VEHICLE_POSE_NAMES)
    vehicle_wrench_dofs = parse_csv_filter(vehicle_wrench, VEHICLE_WRENCH_NAMES)

    rows = []
    include_q = only in {"all", "arm", "q"}
    include_dq = only in {"all", "arm", "dq"}
    include_ddq = only in {"all", "arm", "ddq"}
    include_effort = only in {"all", "arm", "effort"}
    include_pose = only in {"all", "vehicle", "pose"}
    include_wrench = only in {"all", "vehicle", "wrench"}

    if include_q and has_columns(frame, [f"q_alpha_axis_{axis}" for axis in arm_axes]):
        rows.append(("Arm position", arm_items("q_alpha_axis", "ref_alpha_axis", arm_axes), "q [rad]"))
    if include_dq and has_columns(frame, [f"dq_alpha_axis_{axis}" for axis in arm_axes]):
        rows.append(("Arm velocity", arm_items("dq_alpha_axis", "dref_alpha_axis", arm_axes), "dq [rad/s]"))
    if include_ddq and has_columns(frame, [f"ddq_alpha_axis_{axis}" for axis in arm_axes]):
        rows.append(("Arm acceleration", arm_items("ddq_alpha_axis", "ddref_alpha_axis", arm_axes), "ddq [rad/s^2]"))
    if include_effort and has_columns(frame, [f"effort_alpha_axis_{axis}" for axis in arm_axes]):
        rows.append(("Arm effort", arm_items("effort_alpha_axis", "cmd_tau_axis", arm_axes), "effort / command [Nm]"))

    pose_items = vehicle_pose_items(vehicle_pose_dofs)
    wrench_items = vehicle_wrench_items(vehicle_wrench_dofs)
    if include_pose and any(column in frame.columns for column, _, _ in pose_items):
        rows.append(("Vehicle pose", pose_items, "pose"))
    if include_wrench and any(column in frame.columns for column, _, _ in wrench_items):
        rows.append(("Vehicle wrench", wrench_items, "wrench"))

    if not rows:
        raise KeyError("No known replay-session columns found to plot.")

    fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(14, max(8, 2.6 * len(rows))))
    if len(rows) == 1:
        axes = [axes]

    fig.suptitle(f"{csv_path.name} ({kind})")

    for ax, (title, items, ylabel) in zip(axes, rows):
        ax.set_title(title)
        plot_columns(ax, frame, time_col, items, ylabel)

    axes[-1].set_xlabel(time_col)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CmdReplay samples from an MCAP session.")
    parser.add_argument(
        "session",
        nargs="?",
        type=Path,
        help="Session folder, MCAP bag, or historical CSV. Defaults to newest MCAP session.",
    )
    parser.add_argument(
        "--time",
        choices=("replay_time_sec", "sim_time_sec", "wall_time_sec"),
        default="replay_time_sec",
        help="Time column for the x-axis.",
    )
    parser.add_argument(
        "--arm",
        default="all",
        help="Comma-separated arm axes to plot: e,d,c,b or all.",
    )
    parser.add_argument(
        "--vehicle-pose",
        default="all",
        help="Comma-separated vehicle pose DOFs to plot: x,y,z,yaw or all.",
    )
    parser.add_argument(
        "--vehicle-wrench",
        default="all",
        help="Comma-separated vehicle wrench DOFs to plot: fx,fy,fz,tx,ty,tz or all.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "arm", "vehicle", "q", "dq", "ddq", "effort", "wrench", "pose"),
        default="all",
        help="Limit plot groups.",
    )
    parser.add_argument('--robot-prefix', default=None)
    parser.add_argument('--pass-index', type=int, default=None)
    parser.add_argument('--replay-id', default=None)
    args = parser.parse_args()

    csv_path = resolve_session_path(args.session)
    build_plot(
        csv_path=csv_path,
        time_col=args.time,
        arm=args.arm,
        vehicle_pose=args.vehicle_pose,
        vehicle_wrench=args.vehicle_wrench,
        only=args.only,
        robot_prefix=args.robot_prefix,
        pass_index=args.pass_index,
        replay_id=args.replay_id,
    )
    plt.show()


if __name__ == "__main__":
    main()
