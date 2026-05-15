from __future__ import annotations

from retep.vision.parsers import parse_game_clock, parse_gold, parse_int_count, parse_kill_score


def test_parse_game_clock_standard() -> None:
    assert parse_game_clock("12:34") == 754


def test_parse_game_clock_common_ocr_substitutions() -> None:
    assert parse_game_clock("I2:3O") == 750


def test_parse_game_clock_dot_separator() -> None:
    assert parse_game_clock("12.30") == 750


def test_parse_gold_k_suffix() -> None:
    assert parse_gold("12.3k") == 12300


def test_parse_gold_comma_number() -> None:
    assert parse_gold("12,300") == 12300


def test_parse_kill_score_dash() -> None:
    assert parse_kill_score("5 - 8") == (5, 8)


def test_parse_kill_score_slash() -> None:
    assert parse_kill_score("5/8") == (5, 8)


def test_failed_parses_return_none() -> None:
    assert parse_game_clock("not a timer") is None
    assert parse_gold("gold?") is None
    assert parse_kill_score("only one 5") is None
    assert parse_int_count("99", max_value=10) is None
