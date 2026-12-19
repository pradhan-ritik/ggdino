# Dino Bot

A Python bot for Linux that plays the Chrome dinosaur game (`chrome://dino`) using screen capture only.

## Requirements

- Linux with an X11 session
- Python 3.10+
- Google Chrome or Chromium

## Install

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Ubuntu, `python3 -m venv` needs the `python3-venv` package. If you cannot install it, `virtualenv .venv` works too.

Run the tests:

```sh
.venv/bin/pytest
```

## Run

```sh
.venv/bin/python main.py
```

The bot checks `XDG_SESSION_TYPE` at startup and exits if the session is not X11, because screen capture and key presses for other windows do not work under Wayland.

## Running on Wayland

Run a nested X11 server with Xephyr, a lightweight window manager inside it, and both Chrome and the bot on that display:

```sh
sudo apt install xserver-xephyr openbox
Xephyr :2 -screen 1280x720 &
DISPLAY=:2 openbox &
env -u WAYLAND_DISPLAY DISPLAY=:2 google-chrome --ozone-platform=x11 --user-data-dir=/tmp/dino-chrome &
env -u WAYLAND_DISPLAY DISPLAY=:2 XDG_SESSION_TYPE=x11 .venv/bin/python main.py
```

Open `chrome://dino` in the Chrome window inside Xephyr, then follow the prompts from the bot.
