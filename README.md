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

## Dino template

Calibration finds the dino by matching `assets/dino_template.png`, a crop of the standing dino taken from a real screen. To capture a new one:

1. Open `chrome://dino` in Chrome at 100% zoom and leave it on the "Press space to play" screen.
2. Run `.venv/bin/python capture_template.py` and choose the Chrome window.
3. Drag a box around the dino with some margin, then press Enter.

The tool trims the box to the dino, ignoring the thin ground line under its feet, and prints the template size. The standing dino is 44 x 47 game units, so at 100% zoom on a display without scaling the template should be 44 x 47 pixels.

Chrome's dark theme draws the dino light gray with a black outline on a dark background. Capture the template in the theme you play in.

## Run

```sh
.venv/bin/python main.py
```

The bot checks `XDG_SESSION_TYPE` at startup and exits if the session is not X11, because screen capture and key presses for other windows do not work under Wayland.

Pick the Chrome window showing `chrome://dino` from the numbered list. A debug window opens beside the game (or below it, or wherever it will not cover the captured strip) showing the captured strip with the dino box in green, the scan area in blue, and the scale, match confidence, and FPS.

Quit with Esc (works from any window), `q` in the debug window, closing the debug window, or Ctrl+C in the terminal.

The bot recalibrates when the window stops moving or resizing, and when the dino has been out of its box for a second. The second case matters because Chrome rescales the game to the window width when a run starts.

Calibration only accepts a dino that matches the template with confidence 0.87 or higher. The standing and running dinos match at 0.90 to 1.0, but the game-over dino (X eyes, often overlapping the cactus it hit) matches at 0.72 to 0.82 and gives a scale a few percent off. So on the game-over screen the bot keeps looking for the dino and calibrates once the next run starts.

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
