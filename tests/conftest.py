import pytest

import gso.capability


@pytest.fixture(autouse=True)
def _no_ambient_dcgm(monkeypatch):
    """Tests never pick up the machine's GSO_DCGMI_CMD or a running gso-dcgm container."""
    monkeypatch.delenv(gso.capability.DCGMI_CMD_ENV, raising=False)
    monkeypatch.setattr(gso.capability, "container_running", lambda *a, **k: False)


@pytest.fixture(autouse=True)
def _no_ambient_docker(monkeypatch):
    """No test reaches docker: the default runner behaves as if docker were not installed
    (container_session functions given an explicit ``run`` are unaffected)."""
    from gso.trace import container_session

    def no_docker(argv, *a, **k):
        raise FileNotFoundError(2, "docker is not available in tests", argv[0])

    monkeypatch.setattr(container_session, "_run_in_group", no_docker)
