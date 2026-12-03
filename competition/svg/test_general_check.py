"""Scorers and verdict of the general-capability guard, on hand-written replies (no model, no download)."""

import pytest
from general_check import compare
from general_tasks import Item, _draw, _openai_schema, score
from ifeval_rules import follows_all
from textgen import Chat

CHAT = Chat([{"role": "user", "content": "q"}])


def _item(area, gold):
    return Item(area, "x", CHAT, gold)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("3 + 4 = 7 apples, then 2 more.\n#### 9", 1.0),
        ("The answer is 1,000 - 991 = 9", 1.0),
        ("#### 9.0", 1.0),
        ("#### 8\nwait, 9", 0.0),
        ("no number here", 0.0),
    ],
)
def test_math_reads_the_marked_answer_before_the_last_number(reply, expected):
    assert score(_item("math", 9.0), reply) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("B", 1.0),
        ("B. Paris", 1.0),
        ("(B)", 1.0),
        ("The answer is B.", 1.0),
        ("Answer: B", 1.0),
        ("**B**", 1.0),
        ("**B. Paris**", 1.0),
        ("The correct answer is **(B)**.", 1.0),
        ("**A**", 0.0),
        ("A", 0.0),
        ("", 0.0),
    ],
)
def test_knowledge_takes_the_stated_letter(reply, expected):
    assert score(_item("knowledge", "B"), reply) == expected


GOLD = [{"geo.area": {"radius": [10], "unit": ["meters", ""], "shape": ["circle"]}}]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('<tool_call>\n{"name": "geo.area", "arguments": {"radius": 10, "shape": "Circle"}}\n</tool_call>', 1.0),
        (
            '<tool_call>{"name": "geo.area", "arguments": {"radius": 10.0, "shape": "circle", "unit": "meters"}}'
            "</tool_call>",
            1.0,
        ),
        ('{"name": "geo.area", "arguments": "{\\"radius\\": 10, \\"shape\\": \\"circle\\"}"}', 1.0),
        ('<tool_call>{"name": "geo.area", "arguments": {"radius": 11, "shape": "circle"}}</tool_call>', 0.0),
        ('<tool_call>{"name": "geo.area", "arguments": {"radius": 10}}</tool_call>', 0.0),
        ('<tool_call>{"name": "geo.area", "arguments": {"radius": 10, "shape": "circle", "x": 1}}</tool_call>', 0.0),
        ('<tool_call>{"name": "geo.volume", "arguments": {"radius": 10, "shape": "circle"}}</tool_call>', 0.0),
        ('<tool_call>{"name": "geo.area", "arguments": {"radius": true, "shape": "circle"}}</tool_call>', 0.0),
        ("<tool_call>{not json}</tool_call>", 0.0),
        ("I cannot do that.", 0.0),
    ],
)
def test_tool_call_matches_name_and_accepted_arguments(reply, expected):
    assert score(_item("tools", GOLD), reply) == expected


def test_irrelevant_tool_items_pass_only_without_a_call():
    assert score(_item("tools", []), "None of these functions fits the question.") == 1.0
    assert score(_item("tools", []), '<tool_call>{"name": "f", "arguments": {}}</tool_call>') == 0.0


@pytest.mark.parametrize(
    ("area", "gold", "reply"),
    [
        ("tools", [], "AssAssAss"),
        ("instructions", (["punctuation:no_comma"], [{}]), "AssAssAss"),
        ("math", 9.0, "#### 9"),
    ],
)
def test_a_reply_cut_at_the_token_cap_scores_zero(area, gold, reply):
    assert score(_item(area, gold), reply) == 1.0
    assert score(_item(area, gold), reply, finished=False) == 0.0


def test_bfcl_python_types_become_json_schema():
    schema = {"type": "dict", "properties": {"x": {"type": "float"}, "p": {"type": "tuple", "items": {"type": "any"}}}}
    assert _openai_schema(schema) == {
        "type": "object",
        "properties": {"x": {"type": "number"}, "p": {"type": "array", "items": {"type": "string"}}},
    }


def test_a_parameter_named_type_keeps_its_schema():
    schema = {"type": "dict", "properties": {"type": {"type": "string", "enum": ["a", "b"]}}}
    assert _openai_schema(schema) == {"type": "object", "properties": {"type": {"type": "string", "enum": ["a", "b"]}}}


@pytest.mark.parametrize(
    ("reply", "ids", "kwargs", "expected"),
    [
        ("all lower case here", ["change_case:english_lowercase"], [{}], True),
        ("Not lower", ["change_case:english_lowercase"], [{}], False),
        ("one, two", ["punctuation:no_comma"], [{}], False),
        ("<<Title>>\nbody", ["detectable_format:title"], [{}], True),
        ("* a\n* b\n- c", ["detectable_format:number_bullet_lists"], [{"num_bullets": 3}], True),
        ("* a\n* b", ["detectable_format:number_bullet_lists"], [{"num_bullets": 3}], False),
        ("p1 *** p2 *** p3", ["length_constraints:number_paragraphs"], [{"num_paragraphs": 3}], True),
        ("a b c", ["length_constraints:number_words"], [{"num_words": 3, "relation": "less than"}], False),
        ("a b c", ["length_constraints:number_words"], [{"num_words": 3, "relation": "at least"}], True),
        ('```json\n{"a": 1}\n```', ["detectable_format:json_format"], [{}], True),
        ("one ****** two", ["combination:two_responses"], [{}], True),
        ("same ****** same", ["combination:two_responses"], [{}], False),
        ("body\nP.S. later", ["detectable_content:postscript"], [{"postscript_marker": "P.S."}], True),
        (
            "first\n\nSecond word",
            ["length_constraints:nth_paragraph_first_word"],
            [{"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"}],
            True,
        ),
        ("no comma, here", ["punctuation:no_comma", "detectable_format:title"], [{}, {}], False),
        ("  \n", ["punctuation:no_comma"], [{}], False),
    ],
)
def test_ifeval_checks_follow_the_official_rules(reply, ids, kwargs, expected):
    assert follows_all(reply, ids, kwargs) is expected


def _side(scores):
    return {"items": [{"id": str(i), "area": "math", "score": s, "finish": "stop"} for i, s in enumerate(scores)]}


def test_compare_flags_a_drop_only_outside_the_interval(capsys):
    base = _side([1.0] * 80 + [0.0] * 20)
    assert compare(base, _side([1.0] * 50 + [0.0] * 50)) is True
    assert "DROP" in capsys.readouterr().out
    assert compare(base, _side([1.0] * 79 + [0.0] * 21)) is False
    assert compare(base, base) is False


def test_compare_calls_a_wide_interval_unresolved_and_prints_its_worst_case(capsys):
    base = _side([1.0] * 80 + [0.0] * 20)
    ten_down_eight_up = _side([1.0] * 70 + [0.0] * 10 + [1.0] * 8 + [0.0] * 12)
    assert compare(base, ten_down_eight_up) is False
    row = capsys.readouterr().out.splitlines()[1].split()
    assert row[2] == "18" and row[-2] == "unresolved" and float(row[-3]) < -0.03


def test_draw_keeps_the_smaller_set_as_its_prefix():
    rows = list(range(1319))
    assert _draw(rows, 300, "math")[:100] == _draw(rows, 100, "math")
    assert sorted(_draw(rows, 5000, "math")) == rows


def test_compare_refuses_different_item_sets():
    with pytest.raises(ValueError, match="different items"):
        compare(_side([1.0]), _side([1.0, 0.0]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
