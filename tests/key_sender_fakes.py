from dataclasses import dataclass, field

from pynput import keyboard


@dataclass
class RecordingKeyboard:
    events: list[tuple[str, keyboard.Key]] = field(default_factory=list)
    keys_failing_to_release: set[keyboard.Key] = field(default_factory=set)

    def press(self, key: keyboard.Key) -> None:
        self.events.append(("press", key))

    def release(self, key: keyboard.Key) -> None:
        if key in self.keys_failing_to_release:
            raise RuntimeError("release failed")
        self.events.append(("release", key))


@dataclass
class FocusSwitch:
    is_focused: bool = True

    def __call__(self) -> bool:
        return self.is_focused
