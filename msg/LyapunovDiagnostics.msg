# One paired vehicle/arm evaluation. Arrays use vehicle then revolute joints
# e,d,c,b. Native state/reference additionally include grasper as documented.
std_msgs/Header header
uint32 schema_version
string stream_id
string robot_prefix
string controller
string solver_backend
uint64 sequence
uint64 configuration_revision
int64 control_stamp_ns
int64 feedback_stamp_ns
int64 command_stamp_ns
float64 control_interval_sec
float64 evaluation_duration_sec
bool valid
string status
# Two entries, vehicle then arm. Failure records use empty result arrays.
float64[] lyapunov
float64[] requested_decrease
float64[] minimum_relaxation
float64[] predicted_derivative
float64[] derivative_drift
float64[] uncertainty_margin
float64[] decrease_residual
# Row-major 2 x (6 + arm_dof), maps body/joint acceleration to Vdot.
uint32 arm_dof
float64[] acceleration_rows
# Exact solve inputs. State = xyz, quaternion wxyz, body twist, q incl
# grasper, dq incl grasper. Reference = xyz, quaternion wxyz, q incl grasper.
float64[] state
float64[] reference
float64[] reference_velocity
float64[] reference_acceleration
float64[] lower_effort
float64[] upper_effort
float64[] disturbance_mean
float64[] solver_command
# Actual published command after execution gate, includes grasper.
float64[] published_command
