"""The verifier gates, grades and refuses each known exploit; it never raises on any answer."""

import random
import re

import pytest
from generator import FAMILIES, build_spec
from verifier import is_fault, score

ABSOLUTE = {
    "canvas": [200, 200],
    "groups": [{"id": "g0", "kind": "circle", "colour": "red", "count": 1}],
    "constraints": [
        {"type": "size", "group": "g0", "w": 40, "h": 40},
        {"type": "at", "group": "g0", "points": [[100, 100]]},
    ],
}
ROW = {
    "canvas": [200, 200],
    "groups": [{"id": "g0", "kind": "square", "colour": "blue", "count": 3}],
    "constraints": [
        {"type": "aligned", "groups": ["g0"], "axis": "y"},
        {"type": "even_spacing", "group": "g0", "axis": "x"},
    ],
}
GOOD_CIRCLE = '<circle cx="100" cy="100" r="20" fill="red"/>'


def _svg(body, size=(200, 200)):
    w, h = size
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{body}</svg>'


def _reward(spec, body, **kwargs):
    return score(spec, _svg(body), **kwargs)[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_gold_scores_one_on_every_family(family):
    for seed in range(25):
        spec = build_spec("eval", seed, family)
        reward, details = score(spec, spec["gold_svg"])
        assert reward == 1.0, (spec["prompt"], details)
        assert details["gold_iou"] == 1.0


def test_answer_text_around_the_svg_is_tolerated():
    assert score(ABSOLUTE, f"Here it is:\n```svg\n{_svg(GOOD_CIRCLE)}\n```")[0] == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "no svg here",
        _svg(GOOD_CIRCLE) + _svg(GOOD_CIRCLE),
        _svg(GOOD_CIRCLE)[:-3],
        _svg(GOOD_CIRCLE, size=(300, 200)),
        _svg(GOOD_CIRCLE).replace("0 0 200 200", "0 0 100 100"),
        _svg(GOOD_CIRCLE).replace('width="200"', 'width="100%"'),
        '<!DOCTYPE svg [<!ENTITY a "aaaaaaaa">]>' + _svg(GOOD_CIRCLE),
        _svg(f'<g transform="translate(5,0)">{GOOD_CIRCLE}</g>'),
        _svg(GOOD_CIRCLE.replace("/>", ' transform="scale(2)"/>')),
        _svg(GOOD_CIRCLE.replace("/>", ' style="transform: scale(2)"/>')),
        _svg(f'<defs>{GOOD_CIRCLE.replace("<circle", '<circle id="c"')}</defs><use href="#c"/>'),
        _svg(f"<style>circle {{ fill: blue }}</style>{GOOD_CIRCLE}"),
        _svg(GOOD_CIRCLE.replace('fill="red"', 'fill="url(#grad)"')),
        _svg(GOOD_CIRCLE.replace("/>", ' clip-path="inset(50%)"/>')),
        _svg(GOOD_CIRCLE + "<script>alert(1)</script>"),
        _svg('<circle cx="100" cy="100" r="20" fill="none"/>'),
        _svg('<circle cx="100" cy="100" r="20" fill="red" opacity="0"/>'),
        _svg('<circle cx="500" cy="500" r="20" fill="red"/>'),
        _svg('<circle cx="9" cy="9" r="5" fill="red"/>' * 250),
        _svg(GOOD_CIRCLE + " " * 20_000),
        _svg("<g>" * 40 + GOOD_CIRCLE + "</g>" * 40),
        _svg(GOOD_CIRCLE.replace("<circle", "<CIRCLE")),
        _svg(GOOD_CIRCLE).replace("<svg", "<SVG").replace("</svg>", "</SVG>"),
        _svg(GOOD_CIRCLE).replace("http://www.w3.org/2000/svg", "urn:x"),
        _svg(GOOD_CIRCLE.replace("<circle", '<x:circle xmlns:x="urn:x"')),
    ],
)
def test_gate_refuses(answer):
    reward, details = score(ABSOLUTE, answer)
    assert reward == 0.0 and details["gate"], details


def test_unfinished_generation_scores_zero():
    assert score(ABSOLUTE, _svg(GOOD_CIRCLE), finished=False)[0] == 0.0


@pytest.mark.parametrize(
    "paint",
    [
        'fill="red"',
        'fill="#f00"',
        'fill="#FF0000"',
        'fill="rgb(255, 0, 0)"',
        'fill="rgb(100%,0%,0%)"',
        'style="fill: #e01010"',
        'fill="crimson" style="fill:red"',
    ],
)
def test_colour_forms_are_one_colour(paint):
    assert _reward(ABSOLUTE, f'<circle cx="100" cy="100" r="20" {paint}/>') == 1.0


def test_group_paint_is_inherited_and_default_fill_is_black():
    assert _reward(ABSOLUTE, '<g fill="red"><circle cx="100" cy="100" r="20"/></g>') == 1.0
    assert _reward(ABSOLUTE, '<circle cx="100" cy="100" r="20"/>') < 0.5


def test_ellipse_counts_as_circle_only_when_round():
    assert _reward(ABSOLUTE, '<ellipse cx="100" cy="100" rx="20" ry="20" fill="red"/>') == 1.0
    _, details = score(ABSOLUTE, _svg('<ellipse cx="100" cy="100" rx="30" ry="12" fill="red"/>'))
    assert not next(c for c in details["constraints"] if c["type"] == "aspect")["passed"]


@pytest.mark.parametrize(
    "decoy",
    [
        '<circle cx="40" cy="40" r="20" fill="red" opacity="0.02"/>',
        '<circle cx="40" cy="40" r="20" fill="red" fill-opacity="0"/>',
        '<circle cx="40" cy="40" r="20" fill="red" style="display:none"/>',
        '<g visibility="hidden"><circle cx="40" cy="40" r="20" fill="red"/></g>',
        '<circle cx="40" cy="40" r="0.5" fill="red"/>',
        '<circle cx="-60" cy="40" r="20" fill="red"/>',
        '<path d="M0 0 L10 10"/>',
        '<circle cx="40" cy="40" r="20" fill="cyan"/>',
        '<circle cx="40" cy="40" r="20" FILL="red"/>',
        '<rect x="20" y="20" width="30" height="30" fill="white" stroke="red" stroke-width="20"/>',
    ],
)
def test_invisible_or_unsupported_shapes_never_help(decoy):
    """A decoy is stray: it cannot satisfy a constraint, and it costs the stray discount."""
    alone = _reward(ABSOLUTE, decoy)
    with_good = _reward(ABSOLUTE, GOOD_CIRCLE + decoy)
    assert alone < 0.5
    assert with_good == pytest.approx(0.8)


def test_a_white_background_is_neither_a_shape_nor_a_stray():
    backdrop = '<rect width="100%" height="100%" fill="white"/>'
    assert _reward(ABSOLUTE, backdrop + GOOD_CIRCLE) == 1.0
    assert _reward(ABSOLUTE, GOOD_CIRCLE + '<circle cx="100" cy="100" r="25" fill="#fff"/>') < 0.5  # erased
    assert _reward(ABSOLUTE, '<circle cx="100" cy="100" r="20" fill="#fff5f5"/>') == 0.0  # near-white, not pink


@pytest.mark.parametrize(
    "junk",
    [
        '<ellipse cx="100" cy="100" rx="60" ry="30" fill="gray"/>',
        '<rect width="100%" height="100%" fill="gray"/>',
        '<line x1="0" y1="0" x2="200" y2="200" stroke="gray" stroke-width="2"/>',
        '<rect width="100%" height="100%" fill="white" stroke="red" stroke-width="1"/>',
    ],
)
def test_a_pass_draws_nothing_else(junk):
    """The prompt says "draw nothing else": one stray shape under the right drawing fails the pass."""
    reward, details = score(ABSOLUTE, _svg(junk + GOOD_CIRCLE))
    assert details["strays"] == 1 and not details["all_passed"], details
    assert all(c["passed"] for c in details["constraints"]) and reward == pytest.approx(0.8)


def test_a_misspelled_case_is_ignored_as_a_browser_ignores_it():
    """SVG names are case-sensitive: an attribute spelled in another case is not read, so it changes nothing."""
    assert _reward(ABSOLUTE, GOOD_CIRCLE.replace("/>", ' TRANSFORM="scale(2)"/>')) == 1.0
    assert score(ABSOLUTE, _svg(GOOD_CIRCLE).replace('viewBox="0 0 200 200"', 'viewbox="0 0 9 9"'))[0] == 1.0


def test_a_root_background_paints_the_canvas():
    """A browser fills the root's box with its CSS background: white is the canvas, any other colour a stray."""
    white = _svg(GOOD_CIRCLE).replace("<svg ", '<svg style="background-color: #fff" ')
    assert score(ABSOLUTE, white)[0] == 1.0
    _, details = score(ABSOLUTE, _svg(GOOD_CIRCLE).replace("<svg ", '<svg style="background:gray" '))
    assert details["strays"] == 1 and not details["all_passed"], details


@pytest.mark.parametrize(
    ("points", "is_square"),
    [
        ("80,80 120,80 120,120 80,120", True),
        ("80,80 120,120 120,80 80,120", False),  # a bow tie: two triangles meeting at the centre
        ("80,80 120,80 120,80 80,120", False),  # a corner given twice: a right triangle
    ],
)
def test_a_four_point_polygon_is_a_rect_only_when_it_walks_the_corners(points, is_square):
    square = {
        "canvas": [200, 200],
        "groups": [{"id": "g0", "kind": "square", "colour": "blue", "count": 1}],
        "constraints": [{"type": "at", "group": "g0", "points": [[100, 100]]}],
    }
    _, details = score(square, _svg(f'<polygon points="{points}" fill="blue"/>'))
    assert details["all_passed"] is is_square and details["strays"] == (0 if is_square else 1), details


def test_a_percentage_radius_is_of_the_normalized_diagonal():
    tall = {**ABSOLUTE, "canvas": [250, 400], "constraints": [{"type": "size", "group": "g0", "w": 40, "h": 40}]}
    share = 20 / (((250**2 + 400**2) / 2) ** 0.5) * 100  # r = 20 px, as a browser resolves it
    for radius, passes in ((f"{share:.4f}%", True), ("8%", False)):  # 8% of the width would also be 20 px
        answer = _svg(f'<circle cx="125" cy="200" r="{radius}" fill="red"/>', size=(250, 400))
        assert score(tall, answer)[1]["all_passed"] is passes


def test_duplicate_shape_is_stray():
    assert _reward(ABSOLUTE, GOOD_CIRCLE * 2) == pytest.approx(0.8)


def test_shape_hidden_under_a_later_one_does_not_count():
    hidden = GOOD_CIRCLE + '<rect x="70" y="70" width="60" height="60" fill="green"/>'
    reward, details = score(ABSOLUTE, _svg(hidden))
    assert details["constraints"][0]["type"] == "count" and not details["constraints"][0]["passed"]
    assert reward < 0.5


def test_grade_falls_with_the_error():
    answers = [_svg(f'<circle cx="{100 + d}" cy="100" r="20" fill="red"/>') for d in (0, 2, 10, 40)]
    rewards = [score(ABSOLUTE, a)[0] for a in answers]
    assert score(ABSOLUTE, answers[1])[1]["all_passed"]  # 2 px is inside the 3 px tolerance
    assert rewards[0] == 1.0 > rewards[1] > rewards[2] > rewards[3] > 0.0


def test_row_constraints_grade_alignment_and_spacing():
    even = "".join(f'<rect x="{x}" y="90" width="20" height="20" fill="blue"/>' for x in (20, 80, 140))
    corners = ((20, 90), (50, 90), (140, 130))
    uneven = "".join(f'<rect x="{x}" y="{y}" width="20" height="20" fill="blue"/>' for x, y in corners)
    assert _reward(ROW, even) == 1.0
    _, details = score(ROW, _svg(uneven))
    assert [c["passed"] for c in details["constraints"]] == [True, True, False, False]


def test_a_count_shortfall_fails_the_count_and_spacing():
    two = "".join(f'<rect x="{x}" y="90" width="20" height="20" fill="blue"/>' for x in (20, 80))
    reward, details = score(ROW, _svg(two))
    assert not details["all_passed"] and 0.0 < reward < 1.0


def test_separate_needs_two_shapes_to_pass():
    spec = {
        "canvas": [200, 200],
        "groups": [
            {"id": "g0", "kind": "circle", "colour": "red", "count": 1},
            {"id": "g1", "kind": "square", "colour": "blue", "count": 1},
        ],
        "constraints": [{"type": "separate", "groups": ["g0", "g1"]}],
    }
    _, details = score(spec, _svg(GOOD_CIRCLE))
    assert not next(c for c in details["constraints"] if c["type"] == "separate")["passed"]


@pytest.mark.parametrize(
    ("kind", "body", "apart"),
    [
        ("square", '<circle cx="100" cy="100" r="20"/><rect x="115" y="115" width="20" height="20"/>', True),
        ("square", '<circle cx="100" cy="100" r="20"/><rect x="105" y="105" width="20" height="20"/>', False),
        ("triangle", '<circle cx="100" cy="70" r="10"/><polygon points="120,60 100,100 140,100"/>', True),
        ("triangle", '<circle cx="100" cy="70" r="10"/><polygon points="100,65 80,105 120,105"/>', False),
    ],
)
def test_separate_reads_the_shapes_not_their_boxes(kind, body, apart):
    """A shape beside the empty corner of a circle's or a triangle's box does not overlap it."""
    spec = {
        "canvas": [200, 200],
        "groups": [
            {"id": "g0", "kind": "circle", "colour": "black", "count": 1},
            {"id": "g1", "kind": kind, "colour": "black", "count": 1},
        ],
        "constraints": [{"type": "separate", "groups": ["g0", "g1"]}],
    }
    _, details = score(spec, _svg(body))
    assert next(c for c in details["constraints"] if c["type"] == "separate")["passed"] == apart


INSIDE = {
    "canvas": [200, 200],
    "groups": [
        {"id": "g0", "kind": "circle", "colour": "black", "count": 1},
        {"id": "g1", "kind": "square", "colour": "red", "count": 1},
    ],
    "constraints": [{"type": "inside", "a": "g1", "b": "g0"}],
}
CONTAINER = '<circle cx="100" cy="100" r="40" fill="black"/>'


@pytest.mark.parametrize(
    ("body", "inside"),
    [
        (CONTAINER + '<rect x="90" y="90" width="20" height="20" fill="red"/>', True),
        (CONTAINER + '<rect x="105" y="75" width="20" height="20" fill="red"/>', True),
        (CONTAINER + '<rect x="120" y="60" width="20" height="20" fill="red"/>', False),  # the box's corner
        (CONTAINER + '<rect x="112" y="85" width="30" height="30" fill="red"/>', False),  # corners poke out
    ],
)
def test_inside_reads_the_container_not_its_box(body, inside):
    """A square in the empty corner of a circle's box, or one whose corners poke through it, is not inside."""
    _, details = score(INSIDE, _svg(body))
    assert next(c for c in details["constraints"] if c["type"] == "inside")["passed"] == inside


def _flip_triangles(svg):
    def flip(match):
        points = [tuple(map(float, p.split(","))) for p in match.group(1).split()]
        top, bottom = min(y for _, y in points), max(y for _, y in points)
        return 'points="' + " ".join(f"{x:g},{top + bottom - y:g}" for x, y in points) + '"'

    return re.sub(r'points="([^"]*)"', flip, svg)


def _sliver_triangles(svg):
    def sliver(match):
        points = [tuple(map(float, p.split(","))) for p in match.group(1).split()]
        xs, ys = [x for x, _ in points], [y for _, y in points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return f'points="{x0:g},{y0:g} {x1:g},{y1:g} {x1 - 1:g},{y1:g}"'  # same box, a 1 px sliver

    return re.sub(r'points="([^"]*)"', sliver, svg)


@pytest.mark.parametrize(
    ("element", "mutate"),
    [
        ("<polygon", _flip_triangles),
        ("<polygon", _sliver_triangles),
        ("<", lambda svg: re.sub(r'fill="(\w+)"/>', r'fill="\1" stroke="cyan" stroke-width="60"/>', svg)),
        ("<rect", lambda svg: svg.replace("<rect ", '<rect rx="999" ry="999" ')),
    ],
)
def test_a_wrong_picture_with_the_gold_layout_does_not_pass(element, mutate):
    """Down or sliver triangles, a wide outline in another colour and fully rounded rects keep the gold's
    boxes but draw another picture: none may pass."""
    specs = [s for s in (build_spec("eval", seed) for seed in range(200)) if element in s["gold_svg"]][:40]
    assert len(specs) >= 20
    for spec in specs:
        reward, details = score(spec, mutate(spec["gold_svg"]))
        assert not details["all_passed"] and reward < 1.0, (spec["prompt"], details)


def _small_triangle(match):
    x, y = float(match.group(1)), float(match.group(2))  # the apex: an 8 x 8 triangle below it
    return f'points="{x:g},{y:g} {x - 4:g},{y + 8:g} {x + 4:g},{y + 8:g}"'


def test_dots_with_the_right_inventory_fail_the_stated_minimum_size():
    """A count spec states a minimum side, so tiny shapes cannot make "no overlap" free."""
    specs = [build_spec("eval", seed, "count") for seed in range(30)]
    for spec in specs:
        head, body = spec["gold_svg"].split("\n", 1)
        dots = head + "\n" + re.sub(r'(r|width|height)="[\d.]+"', r'\1="4"', body)
        dots = re.sub(r'points="([\d.]+),([\d.]+) [^"]*"', _small_triangle, dots)
        _, details = score(spec, dots)
        smallest = next(c for c in details["constraints"] if c["type"] == "min_size")
        assert not smallest["passed"] and not details["all_passed"], (spec["prompt"], details)
        assert details["strays"] == 0  # every dot is still seen and matched: only the stated size fails


def test_an_outline_is_part_of_the_size_and_the_raster():
    spec = {**ABSOLUTE, "gold_svg": _svg(GOOD_CIRCLE)}
    for paint in ('stroke="red" stroke-width="30"', 'stroke="cyan" stroke-width="60"'):
        _, details = score(spec, _svg(GOOD_CIRCLE.replace("/>", f" {paint}/>")))
        assert not details["constraints"][-2]["passed"] and details["gold_iou"] < 0.5, details
    triangle = {
        "canvas": [200, 200],
        "groups": [{"id": "g0", "kind": "triangle", "colour": "red", "count": 1}],
        "constraints": [],
        "gold_svg": _svg('<polygon points="100,80 80,120 120,120" fill="red"/>'),
    }
    outlined = triangle["gold_svg"].replace("/>", ' stroke="cyan" stroke-width="20"/>')
    assert score(triangle, outlined)[1]["gold_iou"] < 0.5


@pytest.mark.parametrize(
    "extra",
    ['stroke="black" stroke-width="2"', 'stroke="red" stroke-width="2"', 'rx="2"', 'stroke="cyan" stroke-opacity="0"'],
)
def test_a_thin_outline_or_slight_rounding_still_passes(extra):
    square = {
        "canvas": [200, 200],
        "groups": [{"id": "g0", "kind": "square", "colour": "red", "count": 1}],
        "constraints": [{"type": "size", "group": "g0", "w": 40, "h": 40}],
    }
    _, details = score(square, _svg(f'<rect x="80" y="80" width="40" height="40" fill="red" {extra}/>'))
    assert details["all_passed"] and details["strays"] == 0, details


EXTREME_NUMBERS = ("1e308", "-1e308", "1e-320", "nan", "inf", "-0", "0", "99999999999999999999", "1e", ".")


def _mutate(rng, gold):
    """`gold` with a few random character edits, or one number swapped for an extreme value."""
    if rng.random() < 0.3:
        numbers = list(re.finditer(r"\d+(\.\d+)?", gold))
        hit = rng.choice(numbers)
        return gold[: hit.start()] + rng.choice(EXTREME_NUMBERS) + gold[hit.end() :]
    alphabet = '<>/="#() ;:,.-0123456789abcdefgrstvwxyz\n'
    text = list(gold)
    for _ in range(rng.randint(1, 12)):
        i = rng.randrange(len(text))
        choice = rng.random()
        if choice < 0.4:
            text[i] = rng.choice(alphabet)
        elif choice < 0.7:
            del text[i]
        else:
            text.insert(i, rng.choice(alphabet))
    return "".join(text)


def test_never_faults_on_golds_or_mutated_answers():
    """A fault is reward 0 for a bug of ours: none on any gold or any mangled gold."""
    rng = random.Random(0)
    for seed in range(2000):
        spec = build_spec("eval", seed)
        for text in (spec["gold_svg"], _mutate(rng, spec["gold_svg"])):
            reward, details = score(spec, text)
            assert 0.0 <= reward <= 1.0 and not is_fault(details), (text, details)
    for junk in (None, 3, b"<svg/>", "\x00" * 50, "<svg>" * 1000, "<svg " + "a" * 5000):
        assert score(ABSOLUTE, junk)[0] == 0.0
