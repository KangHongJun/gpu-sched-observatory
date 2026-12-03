import pytest

import gso.capability


@pytest.fixture(autouse=True)
def _no_ambient_dcgm(monkeypatch):
    """Tests never pick up the machine's GSO_DCGMI_CMD or a running gso-dcgm container."""
    monkeypatch.delenv(gso.capability.DCGMI_CMD_ENV, raising=False)
    monkeypatch.setattr(gso.capability, "container_running", lambda *a, **k: False)
