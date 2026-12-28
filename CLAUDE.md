# Dino Bot

A Python bot for Linux that plays the Chrome dinosaur game (`chrome://dino`) using screen capture only.

**Goal:** average a score of 2,000+ over 10 runs, in any reasonably sized window.

## Hard rules

- Never read game state through JavaScript or browser automation. Screen pixels only.
- Never credit Claude or any AI anywhere: no `Co-Authored-By` lines, no "Generated with" text, no AI mentions in commits, branches, issues, pull requests, code, or docs. Commits use my existing git identity; never change it.
- Never write comments or docstrings. See Code style.
- Never commit directly to `main`. See GitHub workflow.
- Never claim something works in the live game unless it was actually run there.

## Editing this file

You may edit CLAUDE.md, but only with my permission.

- Show me the exact change and the reason for it, then wait for a clear yes.
- Permission covers that one change only. Ask again for the next one.
- Suggest an edit when the plan changes, a rule turns out to be wrong or unclear, or we learn something future sessions need.
- Ticking off a milestone after I confirm it works needs no extra permission.

## Attribution settings

Before the first commit, make sure `.claude/settings.json` in this repo contains the following. Create the file if it is missing, and keep any other settings already in it.

```json
{
  "attribution": {
    "commit": "",
    "pr": "",
    "sessionUrl": false
  }
}
```

- Never remove or change these values.
- After every commit, run `git log -1 --format=full` and confirm there is no AI author, committer, co-author, or session link. If there is, amend the commit before pushing.
- Before merging, check the pull request description and the squash commit message the same way.

## Code style

Code must be readable from its names alone.

- No comments and no docstrings. If code seems to need one, rename something or extract a function.
- Function names are verbs that say what they do: `estimate_obstacle_speed`, not `process`.
- Variable names include units where they matter: `time_to_collision_seconds`, `dino_height_pixels`, `obstacle_distance_game_units`.
- Booleans read as questions: `is_night_mode`, `has_window_moved`.
- No unexplained numbers. Give every constant a name; put tunable values in `config.py`.
- Small functions that do one thing. Prefer early returns over deep nesting.
- Type hints on every function signature. Use dataclasses for structured data such as obstacles and calibration results.
- No abbreviations except common ones such as `fps`.

Explanations that names cannot carry, such as setup steps and design reasons, go in `README.md` or the GitHub issue.

## GitHub workflow

Every task follows these steps, using the `gh` CLI:

1. **Issue:** create one describing the task and what "done" means.
2. **Branch:** from an up-to-date `main`, named `<issue-number>-<short-description>`, such as `4-window-picker`.
3. **Work:** small commits with short imperative messages.
4. **Check:** run the full test suite. Do not continue until it passes.
5. **Pull request:** open one with `Closes #<issue-number>` in the body.
6. **Merge:** squash merge into `main`, delete the branch, and confirm the issue closed.

One issue covers one task. Split each milestone into several issues. If unrelated work comes up, open a new issue instead of adding it to the current branch.

If there is no GitHub remote or `gh` is not signed in, stop and tell me.

## Environment

- Linux with X11. Check `XDG_SESSION_TYPE` at startup.
- On Wayland, exit with a clear message pointing to the README, which documents running Chrome and the bot inside Xephyr with a lightweight window manager.
- Libraries: `mss`, `opencv-python`, `numpy`, `pywinctl`, `pynput`, `pytest`. Ask before swapping or adding any.

## Structure

| Module | Responsibility |
| --- | --- |
| `window.py` | List, choose, and track the window |
| `screen_capture.py` | Capture screen regions as image arrays |
| `calibration.py` | Find the dino, scale, and scan area |
| `vision.py` | Detect obstacles and estimate speed |
| `game_over.py` | Detect game over and read the score |
| `control.py` | Decide actions and send key presses |
| `debug_overlay.py` | Draw what the bot sees |
| `run_log.py` | Record scores and deaths |
| `config.py` | All tunable values |
| `main.py` | Main loop |

`calibration.py` and `vision.py` take plain image arrays and never capture the screen themselves, so they can be tested without a live game.

## Requirements

**Window selection**
- List open windows and let me choose one.
- Reject windows too narrow to give enough reaction time.

**Calibration**
- Find the dino with multi-scale template matching, using a template captured from my own screen.
- Derive scale from the standing dino's height, about 47 game units. Verify this value.
- No hardcoded screen coordinates.
- Recalibrate when the window moves or resizes.
- Also recalibrate when the dino leaves its calibrated box for about a second. Chrome rescales the game to the window width when a run starts, for example from 1.0 to 1.94 pixels per unit in a 1156 px window.

**Detection**
- Capture only the strip needed.
- Sample the background color every frame to handle night mode.
- Ignore clouds, stars, the moon, the score, and ground texture.
- Report each obstacle's distance, width, and height.
- Estimate speed from obstacle movement using real timestamps, smoothed across frames.

**Control**
- Decide by time to collision, accounting for obstacle width and measured input latency.
- Jump cacti and low birds, duck mid-height birds, ignore high birds.
- Press down mid-jump to land faster when useful.
- Send keys only while the chosen window is focused.
- Provide a quit hotkey and release all keys on exit.
- Restart after a game over only when asked to with `--games`.

**Debug and logging**
- Show the dino box, scan area, obstacles, speed, time to collision, and FPS, without covering the captured area.
- Detect game over, then save the score or survival time and the last few frames.

## Testing

- Unit test calibration and detection on saved or synthetic frames.
- Cover several scales, day and night, and every obstacle type.
- Every bug fix includes a test that fails without the fix, where the bug can be reproduced without a live game.

## Milestones

Work in order. After each milestone, stop and tell me exactly what to test in the live game. Problems I find become new issues.

- [x] **M1:** environment check, window picker, calibration, debug overlay
- [x] **M2:** obstacle detection and speed estimate, no key presses
  - Birds are deferred: M2 detects cacti only. Bird detection and real bird frames come back later in their own issue.
- [x] **M3:** jumping and ducking
- [ ] **M4:** logging and tuning to reach the goal

Tick off a milestone here once I confirm it works.
