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

Pick the Chrome window showing `chrome://dino` from the numbered list. A debug window opens beside the game (or below it, or wherever it will not cover the captured strip) showing the captured strip with the dino box in green, the scan area in blue, and each detected obstacle in yellow, with the nearest one in red. Each obstacle is labeled with its type, its distance from the dino and its width x height, in game units. The panel above shows the scale, match confidence, FPS, obstacle speed in game units per second, and time to collision with the nearest cactus.

Speed comes from a least-squares fit of each cactus's position against real capture times, so it needs a cactus on screen for about 0.3 s before it shows. It stays known through gaps between cacti and clears on the game-over screen, when the cacti stop moving. Time to collision is the nearest cactus's distance divided by the speed. The panel also shows what the bot is doing: waiting, jumping, or in the air.

The bot jumps cacti and low birds, ducks under mid birds until they have passed, and ignores high birds, which pass over the standing dino.

Once the dino has cleared an obstacle, the bot presses down to land sooner, so it is ready for the next one.

Start each run yourself with space, with the game window focused. The bot then plays. It only jumps at obstacles it has seen moving, so it does not restart the game after a crash unless you ask it to:

```sh
.venv/bin/python main.py --games 10
```

This plays 10 games and prints their scores. You still start the first game. The bot restarts after each game over, only while the game window is focused, and quits after the last game. Esc still quits at any time.

Detection runs on every captured strip, but the debug window redraws at most 20 times a second, because drawing it and letting OpenCV process window events can take longer than the detection itself. The FPS in the panel counts detection frames. In a 1200 x 700 window detection ran at about 350 fps on one machine and about 120 fps on a slower one, where redrawing 60 times a second cut it to about 50.

Quit with Esc (works from any window), `q` in the debug window, closing the debug window, or Ctrl+C in the terminal. Every way of quitting releases any key the bot is holding, and so does losing focus: the bot sends keys only while the chosen window is the active one.

The bot recalibrates when the window stops moving or resizing, and when the dino has been out of its box for a second. The second case matters because Chrome rescales the game to the window width when a run starts.

Calibration only accepts a dino that matches the template with confidence 0.87 or higher. The standing and running dinos match at 0.90 to 1.0, but the game-over dino (X eyes, often overlapping the cactus it hit) matches at 0.72 to 0.82 and gives a scale a few percent off. So on the game-over screen the bot keeps looking for the dino and calibrates once the next run starts.

## Game over detection

When no obstacle is moving, the bot looks for the "GAME OVER" text above the dino's track and compares it with `assets/game_over_text_template.png`, a crop of the real text at one pixel per game unit. On real frames the text matches at 0.83 or higher and everything else at 0.16 or lower, so the threshold is 0.6. The restart button is not used, because it is animated. A new game counts as started only when obstacles move and the text is gone, so the animation cannot be reported as a second game over.

The measured scale can be a few percent off, so the text and the score are both looked for at five scales from 4% below to 4% above it.

The final score is read once, from a capture of the whole window. Only the area at the right edge of the game where the current score is drawn is read, so the HI score to its left is never taken for it. Pixels count by how close they are to the sprites' gray. Each digit is compared with `assets/score_digits_template.png`, real digits at two pixels per game unit. If any digit is unclear, for example behind a cloud or while the score blinks at each hundred, the score is reported as unknown.

## Run logs

Each time the bot runs, it saves its games to `runs/<date and time>/`, which git ignores. `games.csv` gets one row per game: how it ended (`died`, or `stopped` if you quit mid-game), score, survival time, average FPS, window size, and scale. Survival time counts from the first moving obstacle, a few seconds after the run starts.

Survival time does not convert to a score. In measured games, the first game after opening Chrome sped up about twice as fast as later ones, so it scored more in the same time.

`slow_frames.csv` lists every frame of a game that took over 40 ms, with the time spent in each stage: window check, calibration, capture, detection, keys, and debug window. Compare `frame_milliseconds` with `processor_milliseconds`: when the frame took far longer than the processor time the bot used, the bot was waiting for the rest of the system, not doing work.

After a death, `game_<number>/` also holds the last 30 captured strips, at most 60 a second, and `decisions.csv` with the last 600 frames: action, speed, obstacles, and which image shows them. Everything stays in memory during play and is written only after the game has ended.

## Results

The goal is an average score of 2,000 or more over 10 games. These games were played on a real X11 desktop, in Chrome's dark theme. Every game was ended on purpose after 10 minutes with the dino still alive, so the scores are minimums.

| Window width | Date | Scores | Average |
| --- | --- | --- | --- |
| 1200 px | 2026-12-27 | 11468, 11148, 11148, 11147, 11147, 11148, 11147, 11148, 11148, 11148 | 11180 |
| 700 px | 2026-12-27 | 11469 | |
| 700 px | 2026-12-30 | 11486, 11149, 11164 | 11266 |

The first 700 px run was meant to be three games but got stuck after one: the measured scale was about 3% too large, so the bot missed the GAME OVER text and never restarted. That was fixed, and all three games were played again. The 1200 px games were played before that fix.

The first game after opening Chrome scores more in the same time because it speeds up faster.

## Input latency and jump timing

Measure them on your machine with:

```sh
.venv/bin/python measure_jumps.py
```

Choose the Chrome window showing `chrome://dino` and leave the mouse and keyboard alone for up to two minutes. The tool starts runs, jumps, and restarts after each crash. Latency is the time from the key press to the first captured frame where the dino has left the ground, so it includes the screen's own delay. Heights are the dino's feet above the ground.

Measured over 25 jumps at the start of runs in a 1200 x 700 window on X11, with a 60 Hz display:

- Latency: median 0.032 s, from 0.029 to 0.064 s

| Jump | Airtime (s) | Peak (units) | Clears a small cactus (s after press) | Clears a large cactus (s after press) |
| --- | --- | --- | --- | --- |
| 0.03 s tap | 0.568 | 90 | 0.095 to 0.539 | 0.133 to 0.507 |
| 0.30 s hold | 0.569 | 90 | 0.082 to 0.526 | 0.114 to 0.493 |
| Hold, down at 0.15 s | 0.269 | 72 | 0.083 to 0.263 | 0.115 to 0.243 |
| Hold, down at 0.25 s | 0.397 | 88 | 0.082 to 0.391 | 0.117 to 0.373 |
| Hold, down at 0.35 s | 0.484 | 90 | 0.085 to 0.479 | 0.118 to 0.465 |

A short tap jumps as high as a long hold. Only pressing down shortens a jump.

If Chrome shows a "Can't update Chrome" popup, close it first. It takes the keyboard focus, so the game gets no keys.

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

## Test fixtures

`tests/fixtures/` holds real frames from `chrome://dino` in Chrome's dark theme: background gray 33, sprites gray 172 with black outlines, score gray 144 or 172, stars about 68 to 70, moon and clouds 37. Each frame is the page area below the browser toolbar. Scales were measured by calibration on the running dino.

| File | Page size | px/unit | Shows |
| --- | --- | --- | --- |
| `dark_theme_intro_one_pixel_per_unit.png` | 1156 x 566 | 1.000 | Start screen |
| `dark_theme_running_window_1156px_wide.png` | 1156 x 566 | 1.936 | Running, no obstacles |
| `dark_theme_running_with_score_window_1156px_wide.png` | 1156 x 566 | 1.936 | Running, one large cactus, stars and moon |
| `dark_theme_game_over_window_1156px_wide.png` | 1156 x 566 | 1.936 | Game over, dead dino overlapping a cactus |
| `dark_theme_cactus_small_single_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | One small cactus |
| `dark_theme_cactus_small_pair_dino_jumping_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | Two small cacti, dino mid-jump |
| `dark_theme_cactus_small_triple_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | Three small cacti |
| `dark_theme_cactus_large_single_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | One large cactus |
| `dark_theme_cactus_large_pair_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | Two large cacti, dino mid-jump |
| `dark_theme_cactus_large_triple_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | Three large cacti, dino mid-jump |
| `dark_theme_cactus_large_then_small_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | A large cactus near the dino and a small one entering at the right edge |
| `dark_theme_game_over_2_02_px_per_unit.png` | 1112 x 522 | 2.021 | Game over, dead dino in the air |
| `dark_theme_running_stars_clouds_1_19_px_per_unit.png` | 656 x 522 | 1.191 | Running, stars, clouds and score, no obstacles |
| `dark_theme_cactus_small_single_1_19_px_per_unit.png` | 656 x 522 | 1.191 | One small cactus |
| `dark_theme_cactus_small_triple_1_19_px_per_unit.png` | 656 x 522 | 1.191 | Three small cacti, dino mid-jump |
| `dark_theme_cactus_large_single_1_19_px_per_unit.png` | 656 x 522 | 1.191 | One large cactus |
| `dark_theme_cactus_mixed_group_1_19_px_per_unit.png` | 656 x 522 | 1.191 | Group of large and small cacti |
| `dark_theme_cactus_small_then_small_pair_1_19_px_per_unit.png` | 656 x 522 | 1.191 | One small cactus, then two small cacti |
| `real_night_cactus_large_group_clouds_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Night mode, a group of large cacti, clouds |
| `real_night_fade_background_65_high_bird_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Start of the fade to night, a high bird |
| `real_night_fade_background_222_high_bird_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | End of the fade to night, a high bird |
| `dark_theme_game_over_1_19_px_per_unit.png` | 656 x 522 | 1.191 | Game over, dead dino in the air |
| `dark_theme_game_over_bird_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Game over against a bird |
| `real_fade_game_over_background_240_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Game over during the fade to night, a cloud over the text |
| `real_night_game_over_cactus_clouds_over_text_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Game over at night, clouds over the text |
| `real_night_game_over_cloud_over_text_1_51_px_per_unit.png` | 700 x 330 | 1.511 | Game over at night in a narrow window, a cloud over the text |
| `dark_theme_score_03196_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Running, score 03196 |
| `dark_theme_score_blinked_off_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Running, score blinked off with the HI score showing |
| `real_night_score_02128_2_00_px_per_unit.png` | 1200 x 390 | 2.000 | Game over at night, score 02128 |
| `real_night_strip_moon_level_*_above_dino_2_00_px_per_unit.png` | 1162 x 224 | 2.000 | Captured strips before a crash: a full moon fading in above the dino, two small cacti |
| `real_night_strip_*_1_51_px_per_unit.png` | 670 x 169 | 1.511 | Captured strips before two crashes in a 700 px window: clouds and the moon near a large cactus or a mid bird |
| `real_night_strip_cloud_near_low_bird_1_30_px_per_unit.png` | 578 x 146 | 1.298 | Captured strip in a 600 px window: a cloud near a low bird |
| `real_fade_score_05600_background_222_1_30_px_per_unit.png` | 600 x 312 | 1.298 | Fade to night with score 05600, when the HI score 11427 is nearly the same gray |
| `dark_theme_score_05299_1_30_px_per_unit.png` | 600 x 312 | 1.298 | Running in a 600 px window, score 05299 |
| `dark_theme_score_blinked_off_1_30_px_per_unit.png` | 600 x 312 | 1.298 | Running in a 600 px window, score blinked off with the HI score 11427 showing |

Measured cactus sizes, counting the light body and not the black outline, from the top of the ground line: a small cactus is about 15 game units wide and 27 tall, a large one about 23 wide and 42 tall. Groups are about 32, 48, or 73 wide. The ground line is 7 units above the dino's bottom edge, and the ground bumps reach 4.5 units above the ground line.

In the dark theme, night mode (from about 700 points) does not invert the canvas. Only the page background changes, from gray 33 to 255 over about a second. Sprites keep their gray 172 fill and black outlines, and clouds become dark outlines. So obstacle detection takes the sprite color from the rows at standing-dino height, below the moon and clouds, and dino matching repaints the background to the template's level when the plain match fails. In narrow windows Chrome blurs the thin cloud outlines into the sprites' gray, so detection drops marks thinner than 1.5 game units, and at least 3 pixels, and anything higher than a high bird flies. The `real_night_*` fixtures (1200 x 390, the page above the debug window, 2.000 px/unit) are real frames of this. Tests also invert the dark frames (`255 - frame`) and blend toward them, which imitates themes where the canvas does invert.

Birds are 42 units wide, and 26 tall with the wings up or 30 with them down. The bottom edge, measured from the ground line, is:

| Bird | Wings up | Wings down |
| --- | --- | --- |
| Low | 5 | -5 |
| Mid | 30 | 20 |
| High | 55 | 45 |

A low bird overlaps the ground, so its bottom edge is worked out from its top edge and wing position. It is told apart from cacti by its width. Birds move up to about 50 units/s faster or slower than cacti, so the two have separate speed estimates. The `dark_theme_bird_*` and `real_night_bird_*` fixtures (1200 x 390, 2.000 px/unit) cover every height and wing position.

