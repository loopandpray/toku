"""Inline arrow-key selection for approvals and history pickers.

This deliberately does not use prompt_toolkit's dialog shortcuts: those open a
full-screen overlay that covers the whole terminal and looks nothing like the
rest of Toku. The menu here is drawn inline, just below the conversation, and
is erased once a choice is made.
"""

import sys
from typing import List, Optional, Sequence, Tuple

from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style


class SelectorUnavailable(Exception):
    """Raised when no interactive selector can run (no TTY, dumb terminal)."""


STYLE = Style.from_dict({
    "title": "bold ansibrightcyan",
    "option": "",
    "selected": "bg:#1f6f8b #ffffff",
    "hint": "#808080",
})

HINT = "↑/↓ move · Enter select · Esc cancel"


def menu_lines(title: str, labels: Sequence[str], index: int) -> List[Tuple[str, str]]:
    """Formatted lines for the inline menu (kept pure so it can be tested)."""
    lines: List[Tuple[str, str]] = [("class:title", title), ("", "\n")]
    for position, label in enumerate(labels):
        marker = "❯ " if position == index else "  "
        style = "class:selected" if position == index else "class:option"
        lines.append((style, marker + label))
        lines.append(("", "\n"))
    lines.append(("class:hint", HINT))
    return lines


def select_option(
    title: str, options: Sequence[Tuple[str, str]]
) -> Optional[str]:
    """Inline selection menu.

    ``options`` are ``(key, label)`` pairs. Returns the chosen key, or ``None``
    when the user cancels. Raises :class:`SelectorUnavailable` if the terminal
    cannot host an interactive menu, so callers can fall back to a plain prompt.
    """
    if not options:
        raise SelectorUnavailable("no options")

    try:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise SelectorUnavailable("no interactive terminal")
    except (AttributeError, ValueError):
        raise SelectorUnavailable("no interactive terminal")

    return run_menu(title, options)


def run_menu(
    title: str,
    options: Sequence[Tuple[str, str]],
    input=None,
    output=None,
) -> Optional[str]:
    """Render the menu and return the chosen key (``None`` when cancelled)."""
    keys = [key for key, _ in options]
    labels = [label for _, label in options]
    state = {"index": 0, "value": None}

    bindings = KeyBindings()

    @bindings.add("up")
    def _up(event) -> None:
        state["index"] = (state["index"] - 1) % len(options)

    @bindings.add("down")
    def _down(event) -> None:
        state["index"] = (state["index"] + 1) % len(options)

    @bindings.add("enter")
    def _choose(event) -> None:
        state["value"] = keys[state["index"]]
        event.app.exit()

    @bindings.add("escape")
    @bindings.add("c-c")
    def _cancel(event) -> None:
        event.app.exit()

    control = FormattedTextControl(
        lambda: menu_lines(title, labels, state["index"])
    )
    app = Application(
        layout=Layout(Window(control, dont_extend_height=True)),
        key_bindings=bindings,
        style=STYLE,
        full_screen=False,
        erase_when_done=True,
        mouse_support=False,
        input=input,
        output=output,
    )

    try:
        app.run()
    except KeyboardInterrupt:
        return None
    return state["value"]
