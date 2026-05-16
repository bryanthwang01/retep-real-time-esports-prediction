from __future__ import annotations

from retep.vision.parsers import parse_game_clock, parse_gold, parse_kill_score, parse_single_int


def test_parse_game_clock_early_game_zero_padded() -> None:
    assert parse_game_clock("02:00") == 120


def test_parse_game_clock_early_game_no_zero_padding() -> None:
    assert parse_game_clock("2:00") == 120


def test_parse_game_clock_standard() -> None:
    assert parse_game_clock("12:34") == 754


def test_parse_game_clock_common_ocr_substitutions() -> None:
    assert parse_game_clock("I2:3O") == 750


def test_parse_game_clock_dot_separator() -> None:
    assert parse_game_clock("12.30") == 750


def test_parse_gold_k_suffix() -> None:
    assert parse_gold("3.8k") == 3800


def test_parse_gold_upper_k_suffix() -> None:
    assert parse_gold("3.8K") == 3800


def test_parse_gold_zero_decimal_k_suffix() -> None:
    assert parse_gold("4.0k") == 4000


def test_parse_gold_large_decimal_k_suffix() -> None:
    assert parse_gold("43.1k") == 43100


def test_parse_gold_missing_decimal_k_suffix() -> None:
    assert parse_gold("446K") == 44600
    assert parse_gold("431K") == 43100
    assert parse_gold("255K") == 25500
    assert parse_gold("38K") == 38000
    assert parse_gold("4K") == 4000


def test_parse_gold_decimal_without_k_as_thousands() -> None:
    assert parse_gold("43.1") == 43100


def test_parse_gold_comma_number() -> None:
    assert parse_gold("12,300") == 12300


def test_parse_gold_plain_integer() -> None:
    assert parse_gold("12300") == 12300


def test_parse_gold_malformed_k_strings() -> None:
    assert parse_gold("1K0") is None
    assert parse_gold("K10") is None
    assert parse_gold("1K.0") is None
    assert parse_gold("") is None
    assert parse_gold("abc") is None


def test_parse_single_int() -> None:
    assert parse_single_int("0") == 0
    assert parse_single_int("4") == 4
    assert parse_single_int("6") == 6
    assert parse_single_int("12") == 12
    assert parse_single_int("abc") is None
    assert parse_single_int("999", max_value=80) is None
    assert parse_single_int("") is None


def test_parse_single_int_objective_range() -> None:
    assert parse_single_int("3", max_value=6) == 3
    assert parse_single_int("0", max_value=6) == 0
    assert parse_single_int("9", max_value=6) is None


def test_parse_kill_score_dash() -> None:
    assert parse_kill_score("5 - 8") == (5, 8)


def test_parse_kill_score_slash() -> None:
    assert parse_kill_score("5/8") == (5, 8)


def test_failed_parses_return_none() -> None:
    assert parse_game_clock("not a timer") is None
    assert parse_gold("gold?") is None
    assert parse_kill_score("only one 5") is None
    assert parse_single_int("99", max_value=10) is None
