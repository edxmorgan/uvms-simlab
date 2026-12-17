"""Public controller configuration boundary; independent of plant configuration."""
import json


def tuning_block_reason(robot):
    """Allow live tuning; exclude only incomplete lifecycle transitions."""
    gate = getattr(robot, 'execution_gate', None)
    if gate is None:
        return 'Controller tuning requires the interactive execution gate'
    if gate.releasing:
        return 'Wait for the controller release to finish'
    if (getattr(robot, 'scene_switch_hold', False)
            or getattr(robot, '_simulation_pause_pending', False)
            or getattr(robot, '_state_feedback_pending', None) is not None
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
    if request.operation not in ('get', 'set_model', 'set_gains', 'set_limits'):
        raise ValueError('operation must be get, set_model, set_gains or set_limits')
    if request.operation != 'get':
        gain_update = request.operation in ('set_gains', 'set_limits')
        if gain_update:
            reason = tuning_block_reason(robot)
            if reason:
                raise ValueError(reason)
        if 'real' in robot.prefix and not gain_update:
            raise ValueError('runtime model configuration is simulation-only')
        if not gain_update and robot.status != 'inactive' and not robot.sim_reset_hold:
            gate = getattr(robot, 'execution_gate', None)
            fully_paused = (
                request.operation == 'set_model' and gate is not None
                and {'vehicle', 'manipulator'} <= gate.paused_components
                and not gate.authorized and not gate.releasing
            )
            if not fully_paused:
                raise ValueError('controller configuration requires inactive or held robot')
        if getattr(robot, '_replay_reset_pending', False):
            raise ValueError('cannot configure while a replay reset response is pending')
        replay = robot.controller_instance('CmdReplay')
        if replay is not None and replay.playback_status() not in ('stopped', 'complete', 'error', 'no_csv'):
            raise ValueError('cannot configure during replay preparation or execution')
        if request.operation == 'set_limits':
            if 'real' in robot.prefix:
                raise ValueError('runtime effort-limit experiments are simulation-only')
            setter = getattr(controller, 'set_effort_limits', None)
            if not callable(setter):
                raise ValueError('controller does not support experiment effort limits')
            setter(json.loads(request.gains_json))
        elif request.operation == 'set_model':
            registry=getattr(robot,'model_registry',None)
            if registry is None:raise ValueError('Model changes require the shared active-model registry')
            ok,message=registry.set_profile(robot, request.model_profile)
            if not ok:raise ValueError(message)
            return json.dumps(dict(pending=True,message=message,active_model=registry.status(robot)),allow_nan=False)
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
