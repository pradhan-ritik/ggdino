import pytest

import config
import main


def test_x11_session_is_accepted() -> None:
    main.ensure_supported_session("x11")


@pytest.mark.parametrize("session_type", ["wayland", "tty", ""])
def test_other_sessions_are_rejected(session_type: str) -> None:
    with pytest.raises(main.UnsupportedSessionError, match="README"):
        main.ensure_supported_session(session_type)


def test_session_type_is_read_case_insensitively(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", " X11 ")
    assert main.read_session_type() == "x11"


def test_main_exits_with_error_on_wayland(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert main.main([]) == config.EXIT_CODE_UNSUPPORTED_SESSION
    assert "Xephyr" in capsys.readouterr().err


def test_x11_session_check_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    assert main.is_session_supported_or_report()
