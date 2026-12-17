"""Installed simulation-only startup/telemetry smoke test; use isolated ROS_DOMAIN_ID."""
import os,time,json,signal,subprocess,tempfile
from pathlib import Path
import numpy as np
import yaml,xacro,rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from controller_manager_msgs.srv import ListHardwareComponents
from control_msgs.msg import DynamicJointState
from simlab.disturbance_feedback import disturbance_state
assert os.environ.get('ROS_DOMAIN_ID')=='77','Must use isolated domain77'
share=Path(get_package_share_directory('ros2_control_blue_reach_5'))
xml=xacro.process_file(str(share/'xacro/robot_system_multi_interface.urdf.xacro'),mappings={
 'sim_robot_count':'1','use_vehicle_hardware':'false','use_manipulator_hardware':'false',
 'use_pwm':'false','sim_startup_pause':'true','arm_joint_locks':'false'}).toxml()
assert '/ReachSystemMultiInterfaceHardware' not in xml.replace('/SimReachSystemMultiInterfaceHardware','')
log=Path('/tmp/disturbance-installed-launch-manager.log').open('w')
rclpy.init();node=Node('installed_disturbance_contract_check');processes=[];snapshots={};counts={}
def spin_until(predicate,seconds=15):
 stop=time.monotonic()+seconds
 while not predicate() and time.monotonic()<stop:
  if processes and processes[0].poll() is not None:raise RuntimeError('controller manager exited; inspect startup log')
  rclpy.spin_once(node,timeout_sec=.05)
 assert predicate(),'timeout waiting for installed simulation startup/telemetry'
def call(client,request):
 spin_until(lambda:client.service_is_ready(),20)
 future=client.call_async(request);spin_until(future.done,20)
 return future.result()
def receive(msg):
 for group,values in zip(msg.joint_names,msg.interface_values):
  fields=dict(zip(values.interface_names,values.values))
  if 'estimated_disturbance.posterior_time.sec' not in fields:continue
  arm=group.endswith('_arm_IOs');key='arm' if arm else 'vehicle'
  snapshots[key]=disturbance_state(fields,msg.header.stamp,arm=arm)
  counts[key]=counts.get(key,0)+1
qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
pub=node.create_publisher(String,'/robot_description',qos)
timer=node.create_timer(.3,lambda:pub.publish(String(data=xml)))
sub=node.create_subscription(DynamicJointState,'/dynamic_joint_states',receive,QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT))
try:
 with tempfile.TemporaryDirectory(prefix='disturbance-installed-check-') as directory:
  params=Path(directory)/'controllers.yaml'
  params.write_text(yaml.safe_dump({'controller_manager':{'ros__parameters':{'update_rate':100,
    'joint_state_broadcaster':{'type':'joint_state_broadcaster/JointStateBroadcaster'}}}}))
  processes.append(subprocess.Popen(['/opt/ros/jazzy/lib/controller_manager/ros2_control_node','--ros-args','--params-file',str(params),'--log-level','controller_manager:=WARN'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
  client=node.create_client(ListHardwareComponents,'/controller_manager/list_hardware_components')
  response=call(client,ListHardwareComponents.Request())
  assert len(response.component)==2 and all(c.state.label=='active' for c in response.component),str(response)
  print('Hardware active:',[c.name for c in response.component],flush=True)
  spawner=subprocess.Popen(['/opt/ros/jazzy/lib/controller_manager/spawner','joint_state_broadcaster','--controller-manager','/controller_manager'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  processes.append(spawner);spin_until(lambda:spawner.poll() is not None,20);assert spawner.returncode==0
  spin_until(lambda:len(snapshots)==2)
  for part in ('manipulator','vehicle'):
   result=call(node.create_client(Trigger,'/robot_1_release_sim_'+part),Trigger.Request());assert result.success,result.message
  def complete():
   return len(snapshots)==2 and all(s['valid'] and s['posterior_stamp_ns'] is not None and s['process_covariance_rate'] is not None for s in snapshots.values())
  spin_until(complete,15)
  for key,s in snapshots.items():
   n=4 if key=='arm' else 6
   assert np.asarray(s['covariance']).shape==(n,n)
   assert np.asarray(s['process_covariance_rate']).shape==(n,n)
   assert s['frame']==('arm_joint_edcb' if key=='arm' else 'vehicle_body_frd')
   age=(node.get_clock().now().nanoseconds-s['posterior_stamp_ns'])*1e-9
   assert 0<=age<.5, f'{key}: posterior is not in control ROS clock: age={age}s'
  print('Complete installed EKF snapshots:',{key:dict(valid=s['valid'],frame=s['frame'],covariance_shape=list(np.asarray(s['covariance']).shape),epoch=s['posterior_stamp_ns']) for key,s in snapshots.items()},flush=True)
  for part in ('manipulator','vehicle'):
   result=call(node.create_client(Trigger,'/robot_1_pause_sim_'+part),Trigger.Request());assert result.success,result.message
  settle=time.monotonic()+.2
  while time.monotonic()<settle:rclpy.spin_once(node,timeout_sec=.01)
  epochs={k:s['posterior_stamp_ns'] for k,s in snapshots.items()};before=counts.copy()
  spin_until(lambda:all(counts[k]>=before[k]+15 for k in before),5)
  assert epochs=={k:s['posterior_stamp_ns'] for k,s in snapshots.items()}
  print('Paused publishing preserves posterior epochs: PASS',flush=True)
finally:
 for process in reversed(processes):
  if process.poll() is None:
   os.killpg(process.pid,signal.SIGINT)
   try:process.wait(timeout=8)
   except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=5)
 node.destroy_node();rclpy.shutdown();log.close()
