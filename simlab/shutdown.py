"""Use rclpy's deferred SIGINT/SIGTERM handling, never shutdown inside a signal callback."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.impl.implementation_singleton import rclpy_implementation


def run_node(node_factory, *, args=None, executor_factory=None):
    """Own the ROS context throughout construction, execution and teardown.

    A node constructor owns its partial resources until it returns. This owner
    then takes responsibility for the returned node and always closes ROS,
    including when construction fails or a signal arrives during startup.
    """
    node = None
    executor = None
    initialized = False
    try:
        rclpy.init(args=args)
        initialized = True
        if not rclpy.ok():
            return
        node = node_factory()
        if node.context.ok():
            if executor_factory is None:
                spin_until_shutdown(node)
            else:
                executor = executor_factory(context=node.context)
                spin_until_shutdown(node, executor)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (rclpy_implementation.RCLError, rclpy_implementation.InvalidHandle):
        if not initialized or rclpy.ok():
            raise
    finally:
        shutdown_node(node, executor)


def spin_until_shutdown(node, executor=None):
    try:
        rclpy.spin(node, executor=executor)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (rclpy_implementation.RCLError, rclpy_implementation.InvalidHandle):
        # A signal can invalidate the context between spin's ok() check and
        # wait-set construction. Do not hide middleware errors while running.
        if node.context.ok():
            raise
    except RuntimeError as error:
        # Jazzy can invalidate a subscription during take_message after SIGINT.
        # Its pybind conversion error is distinct from an RCLError.
        if node.context.ok() or not str(error).startswith('Unable to convert call argument'):
            raise


def shutdown_node(node=None, executor=None):
    """Prepare application resources before stopping their ROS execution.

    An optional ``node.prepare_shutdown(executor=executor)`` hook owns its
    bounded application cleanup and may use the still-running executor to
    complete asynchronous work. It must tolerate an already-invalid ROS
    context: signal handling can invalidate the context before this point.
    Every subsequent cleanup stage runs even if the hook raises.
    """
    # Complete every cleanup stage even if an earlier stage raises (including
    # KeyboardInterrupt), without hiding the cleanup failure from the caller.
    try:
        if node is not None:
            prepare = getattr(node, 'prepare_shutdown', None)
            if prepare is not None:
                prepare(executor=executor)
    finally:
        try:
            if executor is not None:
                executor.shutdown()
        finally:
            try:
                if node is not None:
                    node.destroy_node()
            finally:
                rclpy.try_shutdown()
