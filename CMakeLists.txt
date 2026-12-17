cmake_minimum_required(VERSION 3.20)
project(simlab)

set(UVMS_ENABLE_CUDA_DYNAMICS "AUTO" CACHE STRING "Workspace-level UVMS GPU dynamics option accepted for clean colcon builds")
set_property(CACHE UVMS_ENABLE_CUDA_DYNAMICS PROPERTY STRINGS AUTO ON OFF)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(ros2_control_blue_reach_5 0.1.0 REQUIRED)

set(action_files
  "action/PlanVehicle.action"
  "action/PlanWholeBody.action"
  "action/SolveEndpointIK.action"
  "action/PrepareVehicleTrajectory.action"
  "action/ExecuteMotion.action"
  "action/RunDisturbance.action"
)

set(msg_files
  "msg/ObstacleScene.msg"
  "msg/DisturbanceRunStatus.msg"
  "msg/TaskWrenchEstimate.msg"
  "msg/ControllerPerformance.msg"
  "msg/LyapunovDiagnostics.msg"
  "msg/ReferenceTargets.msg"
)

set(srv_files
  "srv/ControllerConfiguration.srv"
  "srv/EditDynamicObstacles.srv"
  "srv/BackendRobotCommand.srv"
  "srv/BackendWorldCommand.srv"
  "srv/BackendPoseCommand.srv"
  "srv/BackendWaypointCommand.srv"
  "srv/RecordingSession.srv"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${action_files}
  ${msg_files}
  ${srv_files}
  DEPENDENCIES geometry_msgs std_msgs ros2_control_blue_reach_5
)

ament_get_python_install_dir(PYTHON_INSTALL_DIR)
ament_python_install_module(simlab/__init__.py DESTINATION_SUFFIX simlab)
install(
  DIRECTORY simlab/
  DESTINATION ${PYTHON_INSTALL_DIR}/simlab
  PATTERN "*.pyc" EXCLUDE
  PATTERN "__pycache__" EXCLUDE
)

install(
  DIRECTORY uvms_rl/
  DESTINATION ${PYTHON_INSTALL_DIR}/uvms_rl
  PATTERN "*.pyc" EXCLUDE
  PATTERN "__pycache__" EXCLUDE
)

function(simlab_python_entrypoint script_name module_name)
  set(script_path "${CMAKE_CURRENT_BINARY_DIR}/scripts/${script_name}")
  file(GENERATE
    OUTPUT "${script_path}"
    CONTENT "#!/usr/bin/env python3\nfrom ${module_name} import main\n\nif __name__ == '__main__':\n    main()\n"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
  )
  # file(GENERATE) leaves an unchanged pre-existing output untouched, including
  # its old non-executable mode. Upgrade such outputs on incremental builds.
  if(EXISTS "${script_path}")
    file(CHMOD "${script_path}" PERMISSIONS
      OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
  install(PROGRAMS "${script_path}" DESTINATION lib/${PROJECT_NAME})
endfunction()

simlab_python_entrypoint(interactive_controller simlab.interactive_control)
simlab_python_entrypoint(controller_tuning simlab.controller_tuning)
simlab_python_entrypoint(disturbance_injection_node simlab.disturbance_injection_node)
simlab_python_entrypoint(disturbance_run simlab.disturbance_run)
simlab_python_entrypoint(disturbance_plot simlab.disturbance_plot)
simlab_python_entrypoint(effort_visualization simlab.effort_visualization)
simlab_python_entrypoint(dynamic_obstacle_sim_node simlab.obstacle_node)
simlab_python_entrypoint(joystick_controller simlab.joystick_control)
simlab_python_entrypoint(direct_thruster_controller simlab.direct_thruster_control)
simlab_python_entrypoint(mocap_publisher simlab.use_mocap)
simlab_python_entrypoint(motive_publisher simlab.sim_motive)
simlab_python_entrypoint(collision_contact_node simlab.collision_contact)
simlab_python_entrypoint(voxelviz_node simlab.voxel_viz)
simlab_python_entrypoint(bag_recorder_node simlab.bag_recorder)
simlab_python_entrypoint(mcap_to_replay_profile simlab.mcap_to_replay_profile)
simlab_python_entrypoint(planner_action_server_node simlab.planner_action_server)
simlab_python_entrypoint(camera_viewer simlab.opencv_camera_viewer)
simlab_python_entrypoint(plot_replay_session simlab.replay_session_plotter)
simlab_python_entrypoint(replay_plot_node simlab.replay_plot_node)
simlab_python_entrypoint(uvms_rl_train_rsl uvms_rl.scripts.train_rsl)
simlab_python_entrypoint(uvms_rl_tensorboard uvms_rl.scripts.tensorboard)

install(
  DIRECTORY
    resource/calibration_task
    resource/model_functions
    resource/whole_body
    resource/playback_profile
    resource/controller_profiles
    resource/planning_profiles
    resource/dynamics_profiles
    resource/world_profiles
    resource/obstacle_meshes
  DESTINATION share/${PROJECT_NAME}
)

install(FILES package.xml DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_model_registry test/test_model_registry.py)
  ament_add_pytest_test(test_model_calibration test/test_model_calibration.py)
  ament_add_pytest_test(test_calibration_pid test/test_calibration_pid.py)
  ament_add_pytest_test(test_rviz_capture test/test_rviz_capture.py)
  ament_add_pytest_test(test_recording_coordinator test/test_recording_coordinator.py)
  ament_add_pytest_test(test_recording_records test/test_recording_records.py)
  ament_add_pytest_test(test_planning_engine test/test_planning_engine.py)
  ament_add_pytest_test(test_candidate_roadmap test/test_candidate_roadmap.py)
  ament_add_pytest_test(test_nonlinear_timing test/test_nonlinear_timing.py)
  ament_add_pytest_test(test_smooth_task_curve test/test_smooth_task_curve.py)
  ament_add_pytest_test(test_whole_body_smooth_pipeline test/test_whole_body_smooth_pipeline.py)
  ament_add_pytest_test(test_planning_actions test/test_planning_actions.py)
  ament_add_pytest_test(test_controller_tuning test/test_controller_tuning.py)
  ament_add_pytest_test(test_controller_consistency test/test_controller_consistency.py)
  ament_add_pytest_test(test_controller_messages test/test_controller_messages.py)
  ament_add_pytest_test(test_controller_trace test/test_controller_trace.py)
  ament_add_pytest_test(test_lyapunov_recording test/test_lyapunov_recording.py)
  ament_add_pytest_test(test_execution_gate test/test_execution_gate.py)
  ament_add_pytest_test(test_oges_disturbance_modes test/test_oges_disturbance_modes.py)
  ament_add_pytest_test(test_arm_model_configuration test/test_arm_model_configuration.py)
  ament_add_pytest_test(test_tool_wrench test/test_tool_wrench.py)
  ament_add_pytest_test(test_task_wrench_estimation test/test_task_wrench_estimation.py)
  ament_add_pytest_test(test_task_visualization test/test_task_visualization.py)
  ament_add_pytest_test(test_reference_marker_transport test/test_reference_marker_transport.py)
  ament_add_pytest_test(test_reference_runtime test/test_reference_runtime.py)
  ament_add_pytest_test(test_issued_reference_execution test/test_issued_reference_execution.py)
  ament_add_pytest_test(test_vehicle_reference_admission test/test_vehicle_reference_admission.py)
  ament_add_pytest_test(test_whole_body_execution test/test_whole_body_execution.py)
  ament_add_pytest_test(test_whole_body_planning test/test_whole_body_planning.py)
  ament_add_pytest_test(test_heading_policy test/test_heading_policy.py)
  ament_add_pytest_test(test_vehicle_reference_trajectory test/test_vehicle_reference_trajectory.py)
  ament_add_pytest_test(test_whole_body_rrt test/test_whole_body_rrt.py)
  ament_add_pytest_test(test_whole_body_ik_policy test/test_whole_body_ik_policy.py)
  ament_add_pytest_test(test_task_reference_derivatives test/test_task_reference_derivatives.py)
  ament_add_pytest_test(test_sliding_mode_controller test/test_sliding_mode_controller.py)
  ament_add_pytest_test(test_arm_pid_windup test/test_arm_pid_windup.py)
  ament_add_pytest_test(test_replay_reference_targets test/test_replay_reference_targets.py)
  ament_add_pytest_test(test_interactive_menu_integration test/test_interactive_menu_integration.py)
  ament_add_pytest_test(test_gripper_endpoints test/test_gripper_endpoints.py)
  ament_add_pytest_test(test_geometric_vehicle_control test/test_geometric_vehicle_control.py)
  ament_add_pytest_test(test_estimated_state_feedback test/test_estimated_state_feedback.py)
  ament_add_pytest_test(test_endpoint_ik test/test_endpoint_ik.py)
  ament_add_pytest_test(test_arm_hold_ownership test/test_arm_hold_ownership.py)
  ament_add_pytest_test(test_arm_reference_hold test/test_arm_reference_hold.py)
  ament_add_pytest_test(test_disturbance_injection_node test/test_disturbance_injection_node.py)
  ament_add_pytest_test(test_effort_visualization test/test_effort_visualization.py)
  ament_add_pytest_test(test_flake8 test/test_flake8.py)
  ament_add_pytest_test(test_vehicle_yaw_continuity test/test_vehicle_yaw_continuity.py)
  ament_add_pytest_test(test_bag_recorder_topics test/test_bag_recorder_topics.py)
  ament_add_pytest_test(test_uvms_dynamics_contract test/test_uvms_dynamics_contract.py)
  ament_add_pytest_test(test_world_profiles test/test_world_profiles.py)
  ament_add_pytest_test(test_uvms_backend_dynamic_obstacles test/test_uvms_backend_dynamic_obstacles.py)
  ament_add_pytest_test(test_dynamic_collision_geometry test/test_dynamic_collision_geometry.py)
  ament_add_pytest_test(test_voxel_geometry test/test_voxel_geometry.py)
  ament_add_pytest_test(test_planner_world test/test_planner_world.py)
  ament_add_pytest_test(test_motion_plan_result test/test_motion_plan_result.py)
  ament_add_pytest_test(test_dynamic_replanner test/test_dynamic_replanner.py)
  ament_add_pytest_test(test_navigation_safety test/test_navigation_safety.py)
  ament_add_pytest_test(test_task_collision_safety test/test_task_collision_safety.py)
  ament_add_pytest_test(test_obstacle_runtime test/test_obstacle_runtime.py)
  ament_add_pytest_test(test_obstacle_node test/test_obstacle_node.py)
  ament_add_pytest_test(test_obstacle_editor test/test_obstacle_editor.py)
  ament_add_pytest_test(test_marine_assets test/test_marine_assets.py)
  ament_add_pytest_test(test_shutdown test/test_shutdown.py)
  ament_add_pytest_test(test_process_lifecycle test/test_process_lifecycle.py)
  ament_add_pytest_test(test_task_curve test/test_task_curve.py)
  ament_add_pytest_test(test_task_position_intent test/test_task_position_intent.py)
  ament_add_pytest_test(test_motion_cost test/test_motion_cost.py)
  ament_add_pytest_test(test_collision_visualization test/test_collision_visualization.py)
  ament_add_pytest_test(test_trajectory_generators test/test_trajectory_generators.py)
  ament_add_pytest_test(test_cmd_replay_columns test/test_cmd_replay_columns.py)
  ament_add_pytest_test(test_replay_obstacle_recording test/test_replay_obstacle_recording.py)
  ament_add_pytest_test(test_uvms_rl_env test/test_uvms_rl_env.py)
endif()

ament_export_dependencies(rosidl_default_runtime geometry_msgs std_msgs)
ament_package()
