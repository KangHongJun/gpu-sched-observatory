from gso import cli
from gso.buffer import RingBuffer
from gso.capability import (
    Capabilities,
    CountersStatus,
    DcgmStatus,
    GpuInfo,
    select_counters,
)
from gso.collector import Collector

UUID = "GPU-test-0001"
CMD = ["docker", "exec", "-i", "gso-cupti", "gso-pmsample"]


def _server_caps(dcgm_ok=True):
    return Capabilities(
        gpus=[GpuInfo(0, UUID, "Test GPU", "535", False)],
        dcgm=DcgmStatus(dcgm_ok, "" if dcgm_ok else "down", {1001: dcgm_ok}),
        nsys_path=None,
        is_root=False,
        mps_active=False,
    )


def _tegra_caps():
    c = _server_caps(False)
    c.platform = "tegra"
    return c


class FakeNvml:
    def open(self):
        pass

    def close(self):
        pass

    def sample(self, now_ns):
        return []


class FakeProv:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.error = None
        self.trigger = None
        self.running = True

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1


def _ok(*a, **k):
    return CMD, "container gso-cupti"


def test_server_default_is_dcgm_and_collector_unchanged():
    caps = _server_caps()
    caps.counters = select_counters(caps, "auto", None)
    assert caps.counters.source == "dcgm" and caps.counters.reason == ""
    dcgm = FakeProv()
    c = Collector(
        RingBuffer(100), caps, 0, nvml_provider=FakeNvml(), dcgm_provider=dcgm
    )
    c.start()
    c.stop()
    assert dcgm.started == 1 and dcgm.stopped == 1
    assert c._cupti is None
    assert c.status.counters_source == "dcgm"


def test_server_cupti_skips_dcgm(monkeypatch):
    caps = _server_caps()
    caps.counters = select_counters(caps, "cupti", None, resolve=_ok)
    assert caps.counters == CountersStatus("cupti", CMD, "container gso-cupti", "")
    built = {}

    class Spy(FakeProv):
        def __init__(self, gpu_uuid, buf, cmd, **kw):
            super().__init__()
            built.update(gpu_uuid=gpu_uuid, cmd=cmd, **kw)

    monkeypatch.setattr("gso.providers.cupti.CuptiProvider", Spy)
    c = Collector(
        RingBuffer(100), caps, 0, nvml_provider=FakeNvml(), dcgm_interval_ms=500
    )
    assert c._dcgm is None
    assert built["gpu_uuid"] == UUID and built["cmd"] == CMD
    assert built["device"] is None and built["interval_ms"] == 500
    c.start()
    c.stop()
    assert c._cupti.started == 1 and c._cupti.stopped == 1


def test_server_none_has_no_dcgm_placeholders():
    caps = _server_caps()
    caps.counters = select_counters(caps, "none", None)
    buf = RingBuffer(100)
    c = Collector(buf, caps, 0, nvml_provider=FakeNvml())
    assert c._dcgm is None
    c._tick()
    assert not [r for r in buf.snapshot() if r.metric.startswith("dcgm.")]
    assert c.status.counters_error == "turned off (--counters none)"
    assert c.status.counters_source == "none"


def test_server_cupti_no_dcgm_placeholders(monkeypatch):
    caps = _server_caps(dcgm_ok=False)
    caps.counters = CountersStatus("cupti", CMD, "x")
    monkeypatch.setattr("gso.providers.cupti.CuptiProvider", lambda *a, **k: FakeProv())
    buf = RingBuffer(100)
    c = Collector(buf, caps, 0, nvml_provider=FakeNvml())
    c._tick()
    assert not [r for r in buf.snapshot() if r.metric.startswith("dcgm.")]


def test_tegra_auto_with_helper_is_cupti(monkeypatch):
    caps = _tegra_caps()
    caps.counters = select_counters(caps, "auto", None, resolve=_ok)
    assert caps.counters.source == "cupti"
    built = {}

    class Spy(FakeProv):
        def __init__(self, gpu_uuid, buf, cmd, **kw):
            super().__init__()
            built.update(kw)

    monkeypatch.setattr("gso.providers.cupti.CuptiProvider", Spy)
    Collector(RingBuffer(100), caps, 0, nvml_provider=FakeNvml())
    assert built["device"] == 0 and built["uuid"] is None


def test_tegra_auto_without_helper_is_none():
    st = select_counters(
        _tegra_caps(),
        "auto",
        None,
        resolve=lambda *a, **k: (
            None,
            'gso-pmsample not built (run "gso cupti build")',
        ),
    )
    assert st.source == "none" and "gso cupti build" in st.reason


def test_tegra_dcgm_request_is_none():
    st = select_counters(_tegra_caps(), "dcgm", None, resolve=_ok)
    assert st.source == "none" and st.reason == "DCGM is not available on Jetson"


def test_bad_quoting_and_empty_command():
    def bad(arg, **k):
        raise ValueError("No closing quotation")

    st = select_counters(_tegra_caps(), "auto", "x '", resolve=bad)
    assert st.source == "none"
    assert st.reason == "bad gso-pmsample command: No closing quotation"
    st = select_counters(_tegra_caps(), "cupti", "", resolve=lambda *a, **k: ([], "x"))
    assert st.source == "none" and st.reason


def test_collector_status_carries_counters_error(monkeypatch):
    caps = _server_caps()
    caps.counters = CountersStatus("cupti", CMD, "x")
    prov = FakeProv()
    prov.error = "needs sudo — run it"
    prov.trigger = "sysclk"
    c = Collector(
        RingBuffer(100), caps, 0, nvml_provider=FakeNvml(), cupti_provider=prov
    )
    st = c.status
    assert st.counters_source == "cupti"
    assert st.counters_error == "needs sudo — run it"
    assert st.counters_trigger == "sysclk"


def test_live_parser_counters_choices():
    args = cli.build_parser().parse_args(
        ["live", "--counters", "cupti", "--pmsample-cmd", "x y"]
    )
    assert args.counters == "cupti" and args.pmsample_cmd == "x y"
    assert cli.build_parser().parse_args(["live"]).counters == "auto"
    d = cli.build_parser().parse_args(["doctor", "--counters", "none"])
    assert d.counters == "none" and d.pmsample_cmd is None
