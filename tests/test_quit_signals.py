import os
import signal
import threading
from collections.abc import Iterator

import pytest

from main import QUIT_SIGNALS, install_quit_signal_handlers


@pytest.fixture
def restore_signal_handlers() -> Iterator[None]:
    original_handlers = {quit_signal: signal.getsignal(quit_signal) for quit_signal in QUIT_SIGNALS}
    yield
    for quit_signal, original_handler in original_handlers.items():
        signal.signal(quit_signal, original_handler)


@pytest.mark.parametrize("quit_signal", QUIT_SIGNALS)
def test_quit_signal_requests_quit_even_when_previously_ignored(quit_signal: signal.Signals, restore_signal_handlers: None) -> None:
    signal.signal(quit_signal, signal.SIG_IGN)
    quit_requested = threading.Event()
    install_quit_signal_handlers(quit_requested)
    os.kill(os.getpid(), quit_signal)
    assert quit_requested.wait(timeout=1.0)
