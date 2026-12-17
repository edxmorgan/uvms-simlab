"""Wire format consumed by the existing command controllers."""
import numpy as np
import pytest
from builtin_interfaces.msg import Time
from simlab.controller_msg import arm_effort_message, vehicle_pwm_message, vehicle_wrench_message


def test_command_wire_format():
    stamp = Time(sec=12, nanosec=34)
    msg = vehicle_wrench_message('robot_2_', np.arange(6).reshape(6, 1), stamp)
    assert msg.header.stamp == stamp
    assert msg.header.frame_id == 'robot_2_map'
    assert msg.interface_groups == ['robot_2_IOs']
    assert list(msg.interface_values[0].interface_names) == [
        'force.x', 'force.y', 'force.z', 'torque.x', 'torque.y', 'torque.z']
    assert list(msg.interface_values[0].values) == list(range(6))
    assert list(arm_effort_message([1, 2, 3, 4, 5]).data) == [1, 2, 3, 4, 5]
    assert list(vehicle_pwm_message(range(8)).data) == list(range(8))


@pytest.mark.parametrize('builder,size', [(arm_effort_message, 5), (vehicle_pwm_message, 8)])
def test_wrong_command_size_rejected(builder, size):
    with pytest.raises(ValueError):
        builder([0.] * (size - 1))
