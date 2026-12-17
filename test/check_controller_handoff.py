"""Simulation-only interactive handoff check in an isolated ROS domain."""
import os,subprocess,signal,time,json
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from geometry_msgs.msg import Pose
from tf2_ros import Buffer,TransformListener
from simlab.srv import BackendRobotCommand,BackendPoseCommand
assert os.environ.get('ROS_DOMAIN_ID')=='78'
locks=os.environ.get('ARM_JOINT_LOCKS','true')
assert locks in ('true','false')
logpath=Path('/tmp/controller-handoff-interactive.log');log=logpath.open('w')
args=['ros2','launch','ros2_control_blue_reach_5','robot_system_multi_interface.launch.py',
 'use_vehicle_hardware:=false','use_manipulator_hardware:=false','sim_robot_count:=1',
 'task:=interactive',f'arm_joint_locks:={locks}','gui:=false','launch_camera:=false',
 'launch_voxelviz:=false','launch_plotjuggler:=false','vehicle_identifier_config:=off','arm_identifier_config:=off']
p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
rclpy.init();node=Node('controller_handoff_probe');status=[''];events=[];latencies={}
def receive(msg):status[0]=msg.data;events.append(msg.data)
sub=node.create_subscription(String,'/robot_1_/control_status',receive,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
buffer=Buffer();listener=TransformListener(buffer,node)
client=node.create_client(BackendRobotCommand,'/backend/robot_command')
pose_client=node.create_client(BackendPoseCommand,'/backend/pose_command')
def spin_until(predicate,seconds=20):
 end=time.monotonic()+seconds
 while not predicate() and time.monotonic()<end:
  assert p.poll() is None,'launch exited'
  rclpy.spin_once(node,timeout_sec=.05)
 assert predicate(),f'timeout: status={status[0]}; inspect {logpath}'
def spin_for(seconds):
 end=time.monotonic()+seconds
 while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.03)
def call(command,name=''):
 req=BackendRobotCommand.Request(robot_index=0,command=command,name=name)
 before=time.monotonic();future=client.call_async(req);spin_until(future.done,10)
 result=future.result();assert result.success,result.message
 elapsed=time.monotonic()-before
 print(command,name,'accepted',round(elapsed,4),'s',flush=True)
 return elapsed
def plan_nearby(goal=None):
 spin_until(lambda:buffer.can_transform('world','robot_1_base_link',Time()),10)
 t=buffer.lookup_transform('world','robot_1_base_link',Time()).transform
 pose=Pose();pose.position.x=t.translation.x+.05;pose.position.y=t.translation.y;pose.position.z=t.translation.z-.05;pose.orientation=t.rotation
 if goal is not None:
  pose.position.x,pose.position.y,pose.position.z=goal
 future=pose_client.call_async(BackendPoseCommand.Request(robot_index=0,command='set_vehicle_target',pose=pose))
 spin_until(future.done);assert future.result().success,future.result().message
 call('plan_execute');spin_until(lambda:status[0]=='Control active',20)
 return [t.translation.x,t.translation.y,t.translation.z]
try:
 spin_until(lambda:client.service_is_ready() and pose_client.service_is_ready() and status[0]=='Ready — simulation paused',60)
 reproduce_cloud=os.environ.get('REPRODUCE_CLOUD_PATH')=='true'
 start=plan_nearby([5.960464477539063e-8,0.,-.9738054275512695] if reproduce_cloud else None)
 spin_for(5. if reproduce_cloud else 1.)
 if reproduce_cloud:
  assert 'Planner action produced 15 waypoints' in logpath.read_text()
  pose=buffer.lookup_transform('world','robot_1_base_link',Time()).transform.translation
  displacement=sum((a-b)**2 for a,b in zip([pose.x,pose.y,pose.z],start))**.5
  assert displacement>.02,f'No vehicle motion: displacement={displacement}'
  print(f'Reported 15-waypoint route starts execution; vehicle moved {displacement:.3f} m PASS',flush=True)
 for mode in ('OursIPOPT','OursAwareQPOASES',
              'OursQPOASES','OursMeanQPOASES','OursMeanIPOPT','OursAwareIPOPT'):
  latencies[mode]=call('set_controller',mode)
  assert latencies[mode]<.5,'selection occupied the control freshness budget'
  spin_for(1.2)
  assert status[0]=='Control active',f'{mode}: {status[0]}'
 print('Active selections PASS',latencies,flush=True)
 if locks == 'true':
  assert 'estimate unobservable for' not in logpath.read_text()
  print('Locked arm uses nominal law; vehicle compensation remains active PASS',flush=True)
 call('reset_simulation');spin_until(lambda:status[0]=='Ready — simulation paused',15);spin_for(.7)
 call('set_controller','OursMeanQPOASES')
 plan_nearby();spin_for(1.2)
 assert status[0]=='Control active',status[0]
 print('OursMeanQPOASES resume from paused reset PASS',flush=True)
 call('reset_simulation');spin_until(lambda:status[0]=='Ready — simulation paused',15)
 call('set_controller','OursAwareQPOASES');spin_for(.7)
 plan_nearby();spin_for(1.2)
 assert status[0]=='Control active',status[0]
 print('OursAwareQPOASES resume from paused reset PASS',flush=True)
 call('set_control_space','task_space')
 spin_until(lambda:buffer.can_transform('world','robot_1_joint_4',Time()),10)
 for offset in (.03,-.03):
  t=buffer.lookup_transform('world','robot_1_joint_4',Time()).transform
  start=[t.translation.x,t.translation.y,t.translation.z]
  pose=Pose();pose.position.x=start[0]+offset;pose.position.y=start[1];pose.position.z=start[2];pose.orientation=t.rotation
  future=pose_client.call_async(BackendPoseCommand.Request(robot_index=0,command='set_task_target_world',pose=pose))
  spin_until(future.done);assert future.result().success,future.result().message
  call('plan_execute');spin_for(.3)
  for mode in ('OursIPOPT','OursAwareQPOASES','OursQPOASES',
               'OursMeanQPOASES','OursMeanIPOPT','OursAwareIPOPT'):
   latency=call('set_controller',mode)
   assert latency<.5,'task-space selection occupied the freshness budget'
   spin_for(.8)
   assert status[0]=='Control active',f'task-space {mode}: {status[0]}'
  spin_for(1.)
  assert status[0]=='Control active',status[0]
  t=buffer.lookup_transform('world','robot_1_joint_4',Time()).transform
  displacement=sum((a-b)**2 for a,b in zip([t.translation.x,t.translation.y,t.translation.z],start))**.5
  assert displacement>.002,f'Task target did not cause motion: {displacement}'
 print('OursAwareQPOASES task-space target changes PASS',flush=True)
 assert 'Control cycle failed' not in logpath.read_text()
 assert 'cloud API' not in logpath.read_text()
 Path('/tmp/controller-handoff-result.json').write_text(json.dumps({'selection_seconds':latencies,'status_events':events,'paused_resume':['OursMeanQPOASES','OursAwareQPOASES'],'arm_joint_locks':locks},indent=2))
finally:
 if p.poll() is None:
  p.send_signal(signal.SIGINT)
  try:p.wait(timeout=12)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
 node.destroy_node();rclpy.shutdown();log.close()
