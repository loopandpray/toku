"""Tests for the inline selection menu."""

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from toku.select import HINT, SelectorUnavailable, menu_lines, run_menu, select_option


def test_menu_marks_only_the_active_option():
    lines = menu_lines("Approve edit_file?", ["Yes", "No"], 1)

    assert lines[0] == ("class:title", "Approve edit_file?")
    assert ("class:option", "  Yes") in lines
    assert ("class:selected", "\u276f No") in lines
    assert lines[-1] == ("class:hint", HINT)


def test_menu_moves_selection_with_index():
    first = menu_lines("Pick", ["a", "b", "c"], 0)
    last = menu_lines("Pick", ["a", "b", "c"], 2)

    assert ("class:selected", "\u276f a") in first
    assert ("class:selected", "\u276f c") in last


def test_selector_needs_a_terminal():
    with pytest.raises(SelectorUnavailable):
        select_option("Pick", [("a", "Option A")])


def test_selector_rejects_empty_options():
    with pytest.raises(SelectorUnavailable):
        select_option("Pick", [])


def test_arrow_keys_move_and_enter_selects():
    options = [("yes", "Yes"), ("remember", "Yes, remember"), ("skip", "No")]
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[B" * 2 + "\r")  # down, down, enter
        assert run_menu("Approve?", options, input=pipe, output=DummyOutput()) == "skip"


def test_escape_cancels_without_a_choice():
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b")
        assert run_menu("Approve?", [("yes", "Yes")], input=pipe, output=DummyOutput()) is None
