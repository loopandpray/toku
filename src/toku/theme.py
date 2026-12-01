"""Shared terminal styles for Rich and prompt_toolkit."""

from prompt_toolkit.styles import Style
from rich.text import Text

ACCENT = "#d7875f"
SUCCESS = "#5faf87"

INPUT_STYLE = Style.from_dict({
    "prompt": f"bold {ACCENT}",
    "rule": "ansibrightblack",
    "bottom-toolbar": "noreverse",
    "toolbar-mode": f"bold {ACCENT}",
    "toolbar-muted": "ansibrightblack",
    "completion-menu.completion.current": f"bg:{ACCENT} #171717 bold",
    "completion-menu.meta.completion.current": f"bg:{ACCENT} #171717",
    "title": f"bold {ACCENT}",
    "selected": f"bold {ACCENT}",
    "option": "",
    "hint": "ansibrightblack",
})


def assistant_label() -> Text:
    return Text.assemble(("◆ ", ACCENT), ("Toku", "bold"))
