"""Real process ownership and kernel lease tests, with explicit child reaping."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import pytest


SOURCE = Path(__file__).resolve().parents[1]
BOOTSTRAP = ('import sys; from simlab.process_lifecycle import main; '
             'main(["--exec", sys.executable, "-c", '
             '"import lifecycle_probe_module; lifecycle_probe_module.main()"])')


def environment(tmp_path, *, owner=None):
    env = dict(os.environ)
    env['TMPDIR'] = str(tmp_path)
    env['PYTHONPATH'] = os.pathsep.join((str(tmp_path), str(SOURCE), env.get('PYTHONPATH', '')))
    env.pop('SIMLAB_LAUNCH_PID', None)
    if owner is not None:
        env['SIMLAB_LAUNCH_PID'] = str(owner)
    return env


def finish(process, timeout=5.):
    """Always reap the direct test child, even when an assertion fails."""
    try:
        return process.communicate(timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=timeout)


def wait_file(path, process, timeout=5.):
    deadline = time.monotonic()+timeout
    while not path.exists():
        if process.poll() is not None:
            raise AssertionError(f'Child exited before readiness: {process.returncode}')
        if time.monotonic() >= deadline:
            raise AssertionError(f'Child never became ready: {path}')
        time.sleep(.01)


def test_standalone_bootstrap_imports_and_runs_main(tmp_path):
    marker = tmp_path/'called'
    (tmp_path/'lifecycle_probe_module.py').write_text(
        f'from pathlib import Path\ndef main(): Path({str(marker)!r}).write_text("called")\n')
    child = subprocess.Popen([sys.executable, '-c', BOOTSTRAP], env=environment(tmp_path),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = finish(child)
    assert child.returncode == 0, stderr
    assert marker.read_text() == 'called'


def test_mismatched_launch_owner_exits_before_import(tmp_path):
    marker = tmp_path/'imported'
    (tmp_path/'lifecycle_probe_module.py').write_text(
        f'from pathlib import Path\nPath({str(marker)!r}).write_text("imported")\ndef main(): pass\n')
    child = subprocess.Popen([sys.executable, '-c', BOOTSTRAP],
        env=environment(tmp_path, owner=2147483647), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    finish(child)
    assert child.returncode != 0
    assert not marker.exists()


def test_declared_owner_is_validated_and_token_consumed_before_import(tmp_path):
    marker = tmp_path/'owner-token'
    (tmp_path/'lifecycle_probe_module.py').write_text(
        'import os\nfrom pathlib import Path\n'
        f'Path({str(marker)!r}).write_text(str(os.environ.get("SIMLAB_LAUNCH_PID")))\n'
        'def main(): pass\n')
    child = subprocess.Popen([sys.executable, '-c', BOOTSTRAP],
        env=environment(tmp_path, owner=os.getpid()), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)
    stdout, stderr = finish(child)
    assert child.returncode == 0, stderr
    assert marker.read_text() == 'None'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux parent-death signal contract')
def test_parent_death_during_module_import_terminates_and_reaps_child(tmp_path):
    # The supervisor becomes a subreaper only inside this dedicated subprocess.
    # It reaps the launch child after killing its parent; pytest never changes
    # its own process-wide reaper or signal configuration.
    marker = tmp_path/'importing'
    (tmp_path/'lifecycle_probe_module.py').write_text(
        f'from pathlib import Path\nimport time\nPath({str(marker)!r}).write_text("importing")\n'
        'time.sleep(60)\ndef main(): raise AssertionError("import should have been interrupted")\n')
    supervisor = r'''
import ctypes, json, os, signal, subprocess, sys, time
from pathlib import Path
marker, pidfile = map(Path, sys.argv[1:3])
if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'subreaper setup failed')
parent_code = """
import os, subprocess, sys, time
from pathlib import Path
env = dict(os.environ, SIMLAB_LAUNCH_PID=str(os.getpid()))
child = subprocess.Popen([sys.executable, '-c', sys.argv[2]], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(60)
"""
parent = subprocess.Popen([sys.executable, '-c', parent_code, str(pidfile), sys.argv[3]])
child_pid = None
reaped = False
try:
    deadline = time.monotonic()+5.
    while not marker.exists():
        if pidfile.exists(): child_pid = int(pidfile.read_text())
        if parent.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError('bootstrap never entered import')
        time.sleep(.01)
    child_pid = int(pidfile.read_text())
    parent.kill()
    parent.wait(timeout=3.)
    deadline = time.monotonic()+3.
    while time.monotonic() < deadline:
        pid, status = os.waitpid(child_pid, os.WNOHANG)
        if pid:
            reaped = True
            print(json.dumps(dict(parent=parent.returncode, child_signal=os.WTERMSIG(status), reaped=True)))
            break
        time.sleep(.01)
    if not reaped: raise RuntimeError('child survived launch parent death')
finally:
    if parent.poll() is None:
        parent.kill()
        parent.wait(timeout=3.)
    if child_pid is None and pidfile.exists(): child_pid = int(pidfile.read_text())
    if child_pid is not None and not reaped:
        try: os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError: pass
        try: os.waitpid(child_pid, 0)
        except ChildProcessError: pass
'''
    child = subprocess.Popen([sys.executable, '-c', supervisor, str(marker), str(tmp_path/'pid'),
        BOOTSTRAP], env=environment(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = finish(child, timeout=12.)
    assert child.returncode == 0, stderr
    report = json.loads(stdout)
    assert report == dict(parent=-signal.SIGKILL, child_signal=signal.SIGTERM, reaped=True)


def test_resource_lease_contends_and_releases_on_close_and_abrupt_exit(tmp_path):
    from simlab.process_lifecycle import ResourceLease
    key = 'pytest-lifecycle-'+uuid.uuid4().hex
    with ResourceLease(key):
        with pytest.raises(RuntimeError):
            with ResourceLease(key):
                pytest.fail('second lease acquired while first owner is alive')
    with ResourceLease(key):
        pass
    ready = tmp_path/'leased'
    code = ('from pathlib import Path\nimport time\nfrom simlab.process_lifecycle import ResourceLease\n'
            f'with ResourceLease({key!r}):\n Path({str(ready)!r}).write_text("ready")\n time.sleep(60)\n')
    child_env = environment(tmp_path)
    # Distinct temporary directories must still contend for the same canonical
    # lock inode; ROS frontends launched from different shells can differ here.
    alternate_tmp = tmp_path/'different-process-temp'
    alternate_tmp.mkdir()
    child_env['TMPDIR'] = str(alternate_tmp)
    assert child_env['TMPDIR'] != os.environ.get('TMPDIR')
    child = subprocess.Popen([sys.executable, '-c', code], env=child_env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_file(ready, child)
        with pytest.raises(RuntimeError):
            with ResourceLease(key):
                pytest.fail('lease acquired while subprocess owner is alive')
        child.kill()
        child.wait(timeout=3.)
        with ResourceLease(key):
            pass
    finally:
        if child.poll() is None:
            child.kill()
        finish(child)


def test_launch_admission_rejects_existing_frontend_and_releases_failed_admission():
    from simlab.process_lifecycle import ResourceLease, acquire_launch_lease
    domain = int(uuid.uuid4().hex[:8], 16)
    with ResourceLease(f'interactive-domain-{domain}'):
        with pytest.raises(RuntimeError, match=f'PID {os.getpid()}'):
            acquire_launch_lease(domain)
        # Failed admission must not leave its launch lease held.
        with ResourceLease(f'launch-domain-{domain}'):
            pass
    lease = acquire_launch_lease(domain)
    try:
        with pytest.raises(RuntimeError, match='launch-domain'):
            acquire_launch_lease(domain)
        # The frontend must be able to take its own lifetime lease after admission.
        with ResourceLease(f'interactive-domain-{domain}'):
            pass
    finally:
        lease.close()


def test_launch_admission_owned_until_process_exit(tmp_path):
    from simlab.process_lifecycle import acquire_launch_lease
    domain = int(uuid.uuid4().hex[:8], 16)
    marker = tmp_path / 'launch-admitted'
    code = ('import time\nfrom pathlib import Path\n'
            'from simlab.process_lifecycle import acquire_launch_lease\n'
            f'lease=acquire_launch_lease({domain})\n'
            f'Path({str(marker)!r}).write_text("ready")\ntime.sleep(60)\n')
    child = subprocess.Popen([sys.executable, '-c', code], env=environment(tmp_path),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_file(marker, child)
        with pytest.raises(RuntimeError, match=f'PID {child.pid}'):
            acquire_launch_lease(domain)
        child.kill()
        child.wait(timeout=3.)
        with acquire_launch_lease(domain):
            pass
    finally:
        if child.poll() is None:
            child.kill()
        finish(child)


def test_real_ros_node_duplicate_rejected_before_initialization_without_harming_owner(tmp_path):
    # A dedicated domain and subprocess isolate this real Node/context lifecycle
    # from simulations and the pytest process. No backend or Robot is created.
    code = r'''
import fcntl, json
import rclpy
from simlab.interactive_control import InteractiveControlsNode
from simlab.process_lifecycle import ResourceLease

initialized = []
InteractiveControlsNode._initialize = lambda self: initialized.append(id(self))
first = third = None
rclpy.init(domain_id=97)
try:
    first = InteractiveControlsNode()
    assert initialized == [id(first)]
    lease_fd = first._resource_lease._fd
    try:
        unexpected = InteractiveControlsNode()
    except RuntimeError as error:
        assert 'Another controller owns interactive-domain-97' in str(error)
    else:
        unexpected.destroy_node()
        raise AssertionError('Duplicate frontend was admitted')
    assert initialized == [id(first)], 'duplicate initialized before lease rejection'
    assert first.context.ok() and rclpy.ok(), 'duplicate cleanup shut down owner context'
    assert first._resource_lease._fd == lease_fd
    fcntl.fcntl(lease_fd, fcntl.F_GETFD)
    assert first.get_name() == 'uvms_interactive_controls'
    try:
        with ResourceLease('interactive-domain-97'):
            raise AssertionError('duplicate cleanup released first owner lease')
    except RuntimeError:
        pass
    first.destroy_node()
    assert rclpy.ok(), 'closing one node shut down shared context'
    third = InteractiveControlsNode()
    assert initialized == [id(first), id(third)]
    assert third.context.ok()
    print('LIFECYCLE_RESULT '+json.dumps(dict(initializations=len(initialized),
        duplicate_rejected=True, owner_preserved=True, replacement_admitted=True)))
finally:
    if third is not None: third.destroy_node()
    if first is not None: first.destroy_node()
    if rclpy.ok(): rclpy.shutdown()
'''
    child = subprocess.Popen([sys.executable, '-c', code], env=environment(tmp_path),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = finish(child, timeout=30.)
    assert child.returncode == 0, stdout+'\n'+stderr
    reports = [line.removeprefix('LIFECYCLE_RESULT ') for line in stdout.splitlines()
               if line.startswith('LIFECYCLE_RESULT ')]
    assert len(reports) == 1, stdout
    assert json.loads(reports[0]) == dict(initializations=2, duplicate_rejected=True,
        owner_preserved=True, replacement_admitted=True)
