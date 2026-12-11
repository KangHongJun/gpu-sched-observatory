"""F3 timeline text and the F4 confirmation screen."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import ClassVar, Literal

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from gso.trace.container_session import WrappedContainer
from gso.tui.capture_job import CaptureReport

NO_CAPTURE = "no capture yet — press F4"
THROUGHPUT_COST = (
    "measured cost: about -7 % throughput averaged over a 30 s run that contained "
    "the capture (one workload); the cost inside the capture window is larger and "
    "was not measured"
)
GLOBAL_SCOPE = (
    "the on-demand global capture records context switches for every GPU and "
    "every user's processes on this machine (the view shows GPU {gpu})"
)

CONTAINER_COST = (
    "none while waiting; about -20 % for the first second and about -3 % "
    "for the rest of the capture"
)
CONTAINER_SCOPE = "this container only, not other users' processes"
NO_CONTAINER = "no gso-wrapped container on this GPU — see gso nsys-wrap"

# what the confirm screen returns: a container to record, the global capture, or nothing
Choice = WrappedContainer | Literal["global"] | None


def clock_text(started_ns: int) -> str:
    return time.strftime("%H:%M:%S", time.localtime(started_ns / 1e9))


def capture_label(report: CaptureReport) -> str:
    if report.summary.get("mode") == "container":
        name = report.summary.get("container", "?")
        return f"kernels: {name} · {clock_text(report.started_ns)}"
    return f"capture {clock_text(report.started_ns)}, {report.duration_s} s"


def timeline_text(report: CaptureReport | None) -> str:
    if report is None:
        return NO_CAPTURE
    if report.summary.get("mode") == "container":
        return f"{capture_label(report)}\n{report.timeline}"
    return f"on-demand capture ({capture_label(report)})\n{report.timeline}"


class ConfirmCaptureScreen(ModalScreen[Choice]):
    DEFAULT_CSS = """
    ConfirmCaptureScreen { align: center middle; }
    #confirm-box { width: 70; height: auto; border: round $primary; padding: 1 2; background: $surface; }
    #confirm-buttons { height: 3; margin-top: 1; }
    """
    BINDINGS: ClassVar = [
        Binding("y", "confirm", show=False),
        Binding("enter", "confirm", show=False),
        Binding("n", "cancel", show=False),
        Binding("escape", "cancel", show=False),
    ]

    def __init__(
        self,
        duration_s: int,
        gpu: int,
        containers: Sequence[WrappedContainer] = (),
        note: str | None = None,
    ) -> None:
        super().__init__()
        self._duration_s = duration_s
        self._gpu = gpu
        self._containers = list(containers)
        self._note = note

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            if self._containers:
                yield from self._compose_container()
            else:
                yield from self._compose_global()

    def _compose_global(self) -> ComposeResult:
        msg = (
            f"on-demand capture, {self._duration_s} s, GLOBAL mode: "
            f"{GLOBAL_SCOPE.format(gpu=self._gpu)}. {THROUGHPUT_COST}."
        )
        yield Static(msg, id="confirm-text", markup=False)
        line = f"nsys containers: {self._note}" if self._note else NO_CONTAINER
        yield Static(line, id="confirm-note", markup=False)
        with Horizontal(id="confirm-buttons"):
            yield Button("Capture", id="capture-ok", variant="primary")
            yield Button("Cancel", id="capture-cancel")

    def _compose_container(self) -> ComposeResult:
        first = self._containers[0]
        title = f'Capture kernels in container "{first.name}" (GPU {self._gpu})'
        rows = [
            ("container", first.name),
            ("duration", f"{self._duration_s} s"),
            ("cost", CONTAINER_COST),
            ("scope", CONTAINER_SCOPE),
        ]
        body = "\n".join(f"{k:<10} {v}" for k, v in rows)
        yield Static(title, id="confirm-title", markup=False)
        yield Static(body, id="confirm-text", markup=False)
        with Horizontal(id="confirm-buttons"):
            for i, c in enumerate(self._containers):
                yield Button(
                    f"Capture {c.name}", id=f"capture-container-{i}", variant="primary"
                )
            yield Button("Global capture", id="capture-ok")
            yield Button("Cancel", id="capture-cancel")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "capture-ok":
            self.dismiss("global")
        elif bid.startswith("capture-container-"):
            self.dismiss(self._containers[int(bid.removeprefix("capture-container-"))])
        else:
            self.dismiss(None)

    def action_confirm(self) -> None:
        self.dismiss(self._containers[0] if self._containers else "global")

    def action_cancel(self) -> None:
        self.dismiss(None)
