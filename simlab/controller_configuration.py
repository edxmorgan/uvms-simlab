"""Public controller configuration boundary; independent of plant configuration."""
import json

from simlab.dynamics_profiles import NominalModel, load_robot_dynamics_profile


def tuning_block_reason(robot):
    """Allow live tuning; exclude only incomplete lifecycle transitions."""
    gate = getattr(robot, 'execution_gate', None)
    if gate is None:
        return 'Controller tuning requires the interactive execution gate'
    if gate.releasing:
        return 'Wait for the controller release to finish'
    if (getattr(robot, 'scene_switch_hold', False)
            or getattr(robot, '_simulation_pause_pending', False)
            or getattr(robot, '_reset_feedback_pending', None) is not None
            or getattr(robot, '_replay_reset_pending', False)):
        return 'Wait for the current scene/reset transition to finish'
    replay = robot.controller_instance('CmdReplay')
    if replay is not None and replay.playback_status() not in ('stopped', 'complete', 'error', 'no_csv'):
        return 'Stop replay before applying controller parameters'
    return ''


def controller_configuration(robot, request):
    controller = robot.controller_instance(request.controller_name)
    if controller is None or robot._controller_is_replay(controller):
        raise ValueError('requested feedback controller is unavailable')
    if request.operation not in ('get', 'set_model', 'set_gains'):
        raise ValueError('operation must be get, set_model or set_gains')
    if request.operation != 'get':
        gain_update = request.operation == 'set_gains'
        if gain_update:
            reason = tuning_block_reason(robot)
            if reason:
                raise ValueError(reason)
        if 'real' in robot.prefix and not gain_update:
            raise ValueError('runtime model configuration is simulation-only')
        if not gain_update and robot.status != 'inactive' and not robot.sim_reset_hold:
            raise ValueError('controller configuration requires inactive or held robot')
        if getattr(robot, '_replay_reset_pending', False):
            raise ValueError('cannot configure while a replay reset response is pending')
        replay = robot.controller_instance('CmdReplay')
        if replay is not None and replay.playback_status() not in ('stopped', 'complete', 'error', 'no_csv'):
            raise ValueError('cannot configure during replay preparation or execution')
        if request.operation == 'set_model':
            model = NominalModel.from_profile(load_robot_dynamics_profile(request.model_profile))
            controller.set_model_profile(model)
        else:
            controller.apply_gains(json.loads(request.gains_json))
    if request.operation != 'get' and hasattr(robot, '_record_controller_context'):
        robot._record_controller_context()
    # allow_nan=False fails closed on non-finite effective settings.
    snapshot = controller.configuration_snapshot()
    reason = tuning_block_reason(robot)
    snapshot['tuning'] = dict(robot_prefix=robot.prefix, can_apply=not reason, reason=reason)
    snapshot['tuning']['controllers'] = {
        part: getattr(getattr(getattr(robot, part+'_controller_fn', None), '__self__', None),
                      'registry_name', 'none') for part in ('arm', 'vehicle')}
    return json.dumps(snapshot, sort_keys=True, allow_nan=False)
