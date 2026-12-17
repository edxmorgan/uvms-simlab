import matplotlib.pyplot as plt
import rclpy
from rclpy.node import Node

from simlab.replay_session_plotter import build_plot, resolve_session_path


class ReplayPlotNode(Node):
    def __init__(self):
        super().__init__("replay_plot_node")
        self.declare_parameter("session", "")
        self.declare_parameter("robot_prefix", "")
        self.declare_parameter("pass_index", -1)
        self.declare_parameter("replay_id", "")
        self.declare_parameter("time", "replay_time_sec")
        self.declare_parameter("arm", "all")
        self.declare_parameter("vehicle_pose", "all")
        self.declare_parameter("vehicle_wrench", "all")
        self.declare_parameter("only", "all")
        self._timer = self.create_timer(0.1, self._plot_once)

    def _plot_once(self) -> None:
        self._timer.cancel()
        try:
            session = str(self.get_parameter("session").value).strip()
            csv_path = resolve_session_path(session or None)
            self.get_logger().info(f"Plotting replay session: {csv_path}")
            build_plot(
                csv_path=csv_path,
                time_col=str(self.get_parameter("time").value),
                arm=str(self.get_parameter("arm").value),
                vehicle_pose=str(self.get_parameter("vehicle_pose").value),
                vehicle_wrench=str(self.get_parameter("vehicle_wrench").value),
                only=str(self.get_parameter("only").value),
                robot_prefix=str(self.get_parameter("robot_prefix").value) or None,
                pass_index=(int(self.get_parameter("pass_index").value)
                            if int(self.get_parameter("pass_index").value) >= 0 else None),
                replay_id=str(self.get_parameter("replay_id").value) or None,
            )
            plt.show()
        except Exception as exc:
            self.get_logger().error(f"Failed to plot replay session: {exc}")
        finally:
            rclpy.shutdown()


def main() -> None:
    rclpy.init()
    node = ReplayPlotNode()
    rclpy.spin(node)


if __name__ == "__main__":
    main()
