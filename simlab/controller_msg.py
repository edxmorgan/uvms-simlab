# Copyright (C) 2025 Edward Morgan
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Serialize controller outputs without retaining a second copy of robot state."""
import numpy as np
from std_msgs.msg import Float64MultiArray
from control_msgs.msg import DynamicInterfaceGroupValues, InterfaceValue


def vehicle_wrench_message(prefix, wrench, stamp):
    msg = DynamicInterfaceGroupValues()
    msg.header.stamp = stamp
    msg.header.frame_id = f'{prefix}map'
    msg.interface_groups = [f'{prefix}IOs']
    msg.interface_values = [InterfaceValue(
        interface_names=['force.x', 'force.y', 'force.z', 'torque.x', 'torque.y', 'torque.z'],
        values=np.asarray(wrench, dtype=float).reshape(6).tolist())]
    return msg


def arm_effort_message(effort):
    """Joint order: axis_e, axis_d, axis_c, axis_b, axis_a (grasper)."""
    return Float64MultiArray(data=np.asarray(effort, dtype=float).reshape(5).tolist())


def vehicle_pwm_message(pwm):
    return Float64MultiArray(data=np.asarray(pwm, dtype=float).reshape(8).tolist())
