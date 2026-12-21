"""GPU lane regression tests. Every artifact is retained under project output/."""
from pathlib import Path
import json
import os
import subprocess
import sys
import uuid

import pytest

from starforge.cache import ROOT
from starforge.jobs import gpu
from starforge.jobs.devices import prepare_launch, device_id


@pytest.fixture
def lane_state(monkeypatch):
    path = ROOT / "output/gpu-tests" / uuid.uuid4().hex
    path.mkdir(parents=True)
    monkeypatch.setenv("STARFORGE_STATE_DIR", path.relative_to(ROOT).as_posix())
    monkeypatch.delenv("STARFORGE_GPU_DEVICE", raising=False)
    monkeypatch.setattr(gpu, "running_images", lambda image: [])
    return path


def test_different_lanes_overlap_same_lane_excludes(lane_state):
    with gpu.GpuLock(device="0", timeout=0, wait_external=False) as first:
        with gpu.GpuLock(device="1", timeout=0, wait_external=False) as second:
            assert first.held and second.held
            with pytest.raises(gpu.GpuBusy):
                gpu.GpuLock(device="0", timeout=0, wait_external=False).acquire()
            assert {x['device'] for x in gpu.status()['devices'] if x['locked']} == {'0', '1'}
    assert gpu.read_holder(first.path)['released']
    assert gpu.read_holder(second.path)['released']


def test_legacy_excludes_lanes_in_both_directions(lane_state):
    with gpu.GpuLock(device="", timeout=0, wait_external=False):
        with pytest.raises(gpu.GpuBusy):
            gpu.GpuLock(device="1", timeout=0, wait_external=False).acquire()
    with gpu.GpuLock(device="0", timeout=0, wait_external=False):
        with pytest.raises(gpu.GpuBusy):
            gpu.GpuLock(device="", timeout=0, wait_external=False).acquire()


def test_snapshot_environment_at_construction(lane_state, monkeypatch):
    monkeypatch.setenv('STARFORGE_GPU_DEVICE', '0')
    lock = gpu.GpuLock(timeout=0, wait_external=False)
    monkeypatch.setenv('STARFORGE_GPU_DEVICE', '1')
    with lock:
        assert lock.path.name == 'gpu0.lock'
        assert gpu.read_holder(lock.path)['device'] == '0'


def test_crashed_worker_os_lock_recovered(lane_state):
    # os._exit closes OS handles without running release; the next worker must recover safely.
    source = "from starforge.jobs.gpu import GpuLock; import os; x=GpuLock(device='0',wait_external=False,timeout=0).acquire(); os._exit(0)"
    result = subprocess.run([sys.executable, '-B', '-c', source], cwd=ROOT, env=dict(os.environ),
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    with gpu.GpuLock(device='0', wait_external=False, timeout=0) as lock:
        assert len(lock.recovered) == 1


def test_environment_lanes_overlap_across_engine_processes(lane_state):
    ready, release = lane_state / 'ready.json', lane_state / 'release.flag'
    source = '''
import json, os, time
from pathlib import Path
from starforge.jobs.gpu import GpuLock
with GpuLock(wait_external=False, timeout=2) as lock:
 Path(os.environ['LANE_READY']).write_text(json.dumps({'device':lock.device}))
 end=time.monotonic()+10
 while not Path(os.environ['LANE_RELEASE']).exists() and time.monotonic()<end: time.sleep(.02)
'''
    env = {**os.environ, 'STARFORGE_GPU_DEVICE': '0', 'LANE_READY': str(ready), 'LANE_RELEASE': str(release)}
    child = subprocess.Popen([sys.executable, '-B', '-c', source], cwd=ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    import time
    deadline = time.monotonic() + 5
    try:
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists()
        assert json.loads(ready.read_text())['device'] == '0'
        with gpu.GpuLock(device='1', wait_external=False, timeout=2):
            assert child.poll() is None
            with pytest.raises(gpu.GpuBusy):
                gpu.GpuLock(device='0', wait_external=False, timeout=0).acquire()
    finally:
        release.write_text('finished', encoding='utf-8')
        stdout, stderr = child.communicate(timeout=12)
    assert child.returncode == 0, stderr.decode()


def test_orphan_child_keeps_lane_reserved(lane_state):
    with gpu.GpuLock(device='0', wait_external=False, timeout=0) as lock:
        lock.set_child(os.getpid(), gpu.process_start_time(os.getpid()))
    with pytest.raises(gpu.GpuBusy):
        gpu.GpuLock(device='0', wait_external=False, timeout=0).acquire()
    # Ordinary record update for the test's simulated child; never remove the record.
    record = gpu.read_holder(lock.path)
    record['child_pid'] = None
    lock.path.write_text(json.dumps(record), encoding='utf-8')


def test_cancelled_wait_does_not_take_lock(lane_state):
    def cancel():
        raise RuntimeError('cancelled')
    with gpu.GpuLock(device='0', wait_external=False, timeout=0):
        with pytest.raises(RuntimeError, match='cancelled'):
            gpu.GpuLock(device='0', timeout=0, cancel=cancel).acquire()


def test_launch_isolated_without_global_environment_change(lane_state):
    # Fake executables exercise the launch planner only, never executed.
    a = lane_state / 'blender_gpu0.exe'
    b = lane_state / 'blender.exe'
    a.write_bytes(b'fixture')
    b.write_bytes(b'fixture')
    env = {'STARFORGE_BLENDER_GPU0': str(a), 'STARFORGE_BLENDER_GPU1': str(b), 'KEEP': 'same'}
    cmd = [str(b), '--factory-startup', '--background', '--python', 'renderer.py', '--', '--out', 'x']
    first = prepare_launch(cmd, lane_state / 'a', device=0, environ=env)
    second = prepare_launch(cmd, lane_state / 'b', device=1, environ=env)
    assert env == {'STARFORGE_BLENDER_GPU0': str(a), 'STARFORGE_BLENDER_GPU1': str(b), 'KEEP': 'same'}
    assert first.command[0] == str(a) and second.command[0] == str(b)
    assert first.env['STARFORGE_GPU_DEVICE'] == '0'
    assert second.env['STARFORGE_GPU_DEVICE'] == '1'
    assert first.env['BLENDER_USER_CONFIG'] != second.env['BLENDER_USER_CONFIG']
    assert not (lane_state / 'a').exists()
    assert not (lane_state / 'b').exists()
    assert first.command[1:] == cmd[1:]
    assert cmd[1] == '--factory-startup'


@pytest.mark.parametrize('bad', ['../0', '-1', '0/1', 'AUTO', True, '１２'])
def test_bad_device_fails_closed(bad):
    with pytest.raises(ValueError):
        device_id(bad, {})


def test_bad_lock_device_fails_closed():
    with pytest.raises(ValueError):
        gpu.GpuLock(device='../0')
