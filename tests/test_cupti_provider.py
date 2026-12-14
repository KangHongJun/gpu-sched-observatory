import subprocess
import threading
import time

from gso.buffer import RingBuffer
from gso.providers import _child
from gso.providers.cupti import CuptiProvider
from gso.record import Quality, Scope

HEADER = [
    "# gso-pmsample 1 chip=GA10B device=0 trigger=sysclk\n",
    "# fields gr_active sm_active sm_occupancy tensor_active dram_active\n",
    "# dropped dram_active: needs 2 passes\n",
]
ROW = "GPU 0 99.3 89.7 23.9 56.5 N/A\n"


class FakeStdin:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeProc:
    def __init__(self, lines=(), returncode=0, block=False):
        self._lines = list(lines)
        self._final_rc = returncode
        self._block = block
        self._done = threading.Event()
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.stdin = FakeStdin()
        self.stdout = self._gen()

    def _gen(self):
        yield from self._lines
        if self._block:
            self._done.wait()
        if self.returncode is None:
            self.returncode = -15 if self.terminated else self._final_rc

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if not self._done.wait(timeout) and self.returncode is None and self._block:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.returncode

    def terminate(self):
        self.terminated = True
        self._done.set()

    def kill(self):
        self.killed = True
        self._done.set()


class FakePopen:
    def __init__(self, **proc_kwargs):
        self.kwargs = proc_kwargs
        self.calls = []
        self.times = []
        self.popen_kw = []
        self.procs = []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        self.times.append(time.monotonic())
        self.popen_kw.append(kw)
        proc = FakeProc(**self.kwargs)
        if not self.kwargs.get("block"):
            proc._done.set()
        self.procs.append(proc)
        return proc


def _provider(popen=None, cmd=("gso-pmsample",), **kw):
    kw.setdefault("clock_ns", iter(range(1, 10**9)).__next__)
    kw.setdefault("retry_min_s", 0.01)
    kw.setdefault("retry_max_s", 0.05)
    buf = RingBuffer(1000)
    p = CuptiProvider("GPU-test", buf, list(cmd), popen=popen, **kw)
    p.buf = buf
    return p


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def _run_rows(lines, rc=0):
    fp = FakePopen(lines=lines, returncode=rc)
    p = _provider(fp)
    p.start()
    assert wait_until(lambda: len(fp.calls) >= 1 and not _alive(fp))
    return p, fp


def _alive(fp):
    return fp.procs[-1].returncode is None


def test_argv_device_and_uuid():
    assert _provider(cmd=["sudo", "-n", "/b/gso-pmsample"])._argv() == [
        "sudo",
        "-n",
        "/b/gso-pmsample",
        "--device",
        "0",
        "--interval-ms",
        "1000",
        "--seconds",
        "0",
    ]
    assert "--uuid" in _provider(uuid="GPU-abc", device=None)._argv()
    assert "--device" not in _provider(uuid="GPU-abc", device=None)._argv()


def test_popen_kwargs():
    fp = FakePopen(lines=[], returncode=0, block=True)
    p = _provider(fp)
    p.start()
    kw = fp.popen_kw[0]
    assert kw["stdin"] == subprocess.PIPE and kw["stdout"] == subprocess.PIPE
    assert kw["stderr"] == subprocess.STDOUT and kw["text"] is True
    p.stop()


def test_popen_env_forces_c_locale():
    fp = FakePopen(lines=[], returncode=0, block=True)
    p = _provider(fp, environ={"LANG": "ko_KR"})
    p.start()
    env = fp.popen_kw[0]["env"]
    assert env["LC_ALL"] == "C" and env["LANG"] == "ko_KR"
    p.stop()


def test_rows_become_cupti_records():
    p, _ = _run_rows([*HEADER, ROW], rc=0)
    recs = {r.metric: r for r in p.buf.snapshot()}
    r = recs["cupti.gr_active"]
    assert r.value == 99.3 and r.quality == Quality.MEASURED
    assert r.unit == "%" and r.source == "cupti" and r.scope == Scope.DEVICE
    assert recs["cupti.tensor_active"].value == 56.5
    p.stop()


def test_dropped_kind_is_unsupported():
    p, _ = _run_rows([*HEADER, ROW])
    recs = {r.metric: r for r in p.buf.snapshot()}
    assert recs["cupti.dram_active"].quality == Quality.UNSUPPORTED
    p.stop()


def test_none_value_is_dropped():
    hdr = [HEADER[0], HEADER[1]]
    p, _ = _run_rows([*hdr, ROW])
    recs = {r.metric: r for r in p.buf.snapshot()}
    assert recs["cupti.dram_active"].quality == Quality.DROPPED
    p.stop()


def test_trigger_from_header():
    p, _ = _run_rows([*HEADER, ROW])
    assert p.trigger == "sysclk" and p.header is not None
    p.stop()


def _failure(lines, rc):
    fp = FakePopen(lines=lines, returncode=rc)
    p = _provider(fp, retry_min_s=0.01, retry_max_s=0.3)
    p.start()
    assert wait_until(lambda: p.failures >= 1)
    return p, fp


def test_exit_3_message():
    p, _ = _failure([], 3)
    assert p.error == "no permission for GPU counters (needs root)"
    p.stop()


def test_exit_4_message():
    p, _ = _failure([], 4)
    assert p.error == (
        "PM sampling not available (needs CUDA 12.6+ and a Turing or newer GPU)"
    )
    p.stop()


def test_password_required_message_and_backoff():
    p, fp = _failure(["sudo: a password is required\n"], 1)
    assert p.error.startswith('needs sudo — run "sudo -v" first')
    assert wait_until(lambda: len(fp.calls) >= 2, timeout=3)
    assert fp.times[1] - fp.times[0] >= 0.25  # waited retry_max_s (0.3)
    p.stop()


def test_other_failure_uses_normal_backoff():
    p, fp = _failure(["boom\n"], 2)
    assert p.error == "gso-pmsample exited with code 2: boom"
    assert wait_until(lambda: len(fp.calls) >= 2, timeout=3)
    assert fp.times[1] - fp.times[0] < 0.2
    p.stop()


def test_stop_reaps_child_and_closes_stdin():
    fp = FakePopen(lines=[*HEADER, ROW], returncode=0, block=True)
    p = _provider(fp)
    p.start()
    assert wait_until(lambda: p.trigger == "sysclk")
    proc = fp.procs[0]
    p.stop()
    assert proc.stdin.closed is True
    assert proc.terminated or proc.returncode is not None
    assert not p.running


def test_stop_closes_stdin_before_terminate():
    order = []
    fp = FakePopen(lines=[], returncode=0, block=True)
    p = _provider(fp)
    p.start()
    proc = fp.procs[0]
    orig_close, orig_term = proc.stdin.close, proc.terminate
    proc.stdin.close = lambda: (order.append("close"), orig_close())[1]
    proc.terminate = lambda: (order.append("term"), orig_term())[1]
    p.stop()
    assert order[:2] == ["close", "term"]


def test_child_reap_terminates_and_closes_stdout():
    class Out:
        closed = False

        def close(self):
            self.closed = True

    proc = FakeProc(block=True)
    proc.stdout = Out()
    _child.reap(proc)
    assert proc.terminated and proc.stdout.closed
