import os
import sys

import config


class UnsupportedSessionError(Exception):
    pass


def read_session_type() -> str:
    return os.environ.get("XDG_SESSION_TYPE", "").strip().lower()


def describe_unsupported_session(session_type: str) -> str:
    shown_session_type = session_type or "unknown"
    return (
        f"This bot needs an X11 session, but this session is '{shown_session_type}'.\n"
        "See 'Running on Wayland' in README.md to run Chrome and the bot inside Xephyr."
    )


def ensure_supported_session(session_type: str) -> None:
    if session_type == config.SUPPORTED_SESSION_TYPE:
        return
    raise UnsupportedSessionError(describe_unsupported_session(session_type))


def main() -> int:
    try:
        ensure_supported_session(read_session_type())
    except UnsupportedSessionError as error:
        print(error, file=sys.stderr)
        return config.EXIT_CODE_UNSUPPORTED_SESSION
    return config.EXIT_CODE_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
