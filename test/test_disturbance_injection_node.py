"""Waveform and whole-body routing contract for the disturbance injection node."""
import math

import pytest

from simlab.disturbance_waveforms import load_vector, parse_args


def test_combined_axes_phase_delay_and_full_duration():
    args = parse_args(['--dof', 'surge', 'yaw', '--amplitude', '3', '.1',
                       '--frequency', '.1', '--cycles', '3',
                       '--phase', '0', '-90', '--delay', '0', '2'])
    values = load_vector(args.channels, 2., .1, 30.)
    assert values[0] == pytest.approx(3 * math.sin(.4 * math.pi))
    assert values[5] == pytest.approx(-.1)
    assert all(values[i] == 0. for i in range(10) if i not in (0, 5))
    assert load_vector(args.channels, 1., .1, 30.)[5] == 0.
    assert load_vector(args.channels, 31., .1, 30.)[0] == 0.
    assert load_vector(args.channels, 31., .1, 30.)[5] != 0.
    assert load_vector(args.channels, 32., .1, 30.) == [0.] * 10



def test_gaussian_action_preserves_seed_and_matches_cli():
    from simlab.action import RunDisturbance
    from simlab.disturbance_injection_node import goal_options
    cli = parse_args(['--waveform', 'gaussian', '--amplitude', '3', '--seed', '42',
                      '--frequency', '.1', '--cycles', '3'])
    action = goal_options(RunDisturbance.Goal(
        dofs=['surge'], amplitudes=[3.], waveforms=['gaussian'],
        phases_deg=[0.], delays_s=[0.], frequency_hz=.1, cycles=3, seed=42))
    assert action.seed == cli.seed == 42
    assert action.period * action.cycles == 30.
    assert load_vector(action.channels, .123, action.frequency, 30., seed=action.seed) == \
        load_vector(cli.channels, .123, cli.frequency, 30., seed=cli.seed)
