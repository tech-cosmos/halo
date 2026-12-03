"""Seeded layout specs for the SVG task: each spec is a prompt, its checkable constraints and a gold SVG.

A spec is built from a gold scene, so the gold answer meets every constraint by construction. The split's draw
decides which families and canvas sizes a spec may use: no train split sees HELD_OUT_FAMILIES or HELD_OUT_CANVASES;
`eval` never draws TRAIN_ONLY_FAMILIES, which `dev` sets score on their own, drawn as eval ones are. `train` is the
recipe's draw; `train-wide` adds canvases, row spacings and wordings, `train-families` the train-only families too.
"""

import itertools
import math
import random
import re
from typing import NamedTuple

from svg_subset import PALETTE
from verifier import score

SEEN_FAMILIES = ("count", "absolute", "relative", "row", "z_order", "composition")
HELD_OUT_FAMILIES = ("symmetry", "grid")
FAMILIES = SEEN_FAMILIES + HELD_OUT_FAMILIES  # the eval roster: its order fixes every eval seed
TRAIN_ONLY_FAMILIES = ("diagonal", "nested", "ordered")  # no mirror, no lattice: the held families stay unseen
TRAIN_FAMILIES = SEEN_FAMILIES + TRAIN_ONLY_FAMILIES
TRAIN_CANVASES = ((200, 200), (300, 200), (300, 300), (400, 300), (400, 400))
HELD_OUT_CANVASES = ((250, 400),)
TRAIN_ONLY_CANVASES = ((250, 250), (350, 250), (350, 350), (350, 200))  # never a held canvas or its transpose
MAX_LAYOUT_TRIES = 500
KINDS = ("circle", "square", "rectangle", "triangle")
EVAL_SEED_STRIDE = 100_000  # eval sets N and N + 1 share no spec while per-family x families stays below it

INSTRUCTIONS = (
    "Answer with only the SVG code: one <svg> element whose width, height and viewBox match the canvas, "
    "using only <rect>, <circle>, <ellipse>, <line> and <polygon> elements. Fill every shape with its colour, "
    "draw nothing else, and do not use transforms. Coordinates are in pixels, with (0, 0) at the top left. "
    "A shape's centre is the centre of its bounding box, and a triangle points up: one corner above the middle "
    "of a horizontal base."
)
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
WORDINGS = {  # each phrase's wordings; wide draws say any, the rest the first (canonical_task maps them back)
    "centred": ("centred at ({x}, {y})", "with its centre at ({x}, {y})", "whose centre is ({x}, {y})"),
    "apart": ("No two shapes may overlap", "No shape may overlap another", "Shapes must not overlap"),
    "spaced": ("evenly spaced", "equally spaced"),
    "ends": (
        "the first centred at ({x0}, {y0}) and the last at ({x1}, {y1})",
        "from a first centre at ({x0}, {y0}) to a last centre at ({x1}, {y1})",
        "the two end shapes centred at ({x0}, {y0}) and ({x1}, {y1})",
    ),
    "on_top": ("is drawn on top of it", "is drawn over it"),
    "left_of": ("draw {a} entirely to the left of {b}.", "draw {b} entirely to the right of {a}."),
    "above": ("draw {a} entirely above {b}.", "draw {b} entirely below {a}."),
}


class Draw(NamedTuple):
    """What a split's specs draw from: families, the roster whose order lays out their seeds, canvases, wordings."""

    families: tuple
    roster: tuple
    canvases: tuple
    wide: bool  # every wording, wider row spacings


DRAWS = {
    "train": Draw(SEEN_FAMILIES, FAMILIES, TRAIN_CANVASES, wide=False),
    "train-wide": Draw(SEEN_FAMILIES, FAMILIES, TRAIN_CANVASES + TRAIN_ONLY_CANVASES, wide=True),
    "train-families": Draw(TRAIN_FAMILIES, TRAIN_FAMILIES, TRAIN_CANVASES + TRAIN_ONLY_CANVASES, wide=True),
    "eval": Draw(FAMILIES, FAMILIES, TRAIN_CANVASES + HELD_OUT_CANVASES, wide=False),
    "dev": Draw(TRAIN_ONLY_FAMILIES, TRAIN_ONLY_FAMILIES, TRAIN_CANVASES + HELD_OUT_CANVASES, wide=False),
}
SPLITS = tuple(DRAWS)
TRAIN_SPLITS = tuple(split for split in SPLITS if split.startswith("train"))


def build_spec(split, seed, family=None):
    """Return the spec for (`split`, `seed`); `family` pins one family, which must belong to the split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    draw = DRAWS[split]
    if family is not None and family not in draw.families:
        raise ValueError(f"family {family!r} is not in the {split} split")
    stream = split.split("-")[0]  # every train draw of a seed shares its random stream and its id
    rng = random.Random(f"svg-spec:{stream}:{seed}")
    family = family or rng.choice(draw.families)
    canvas = rng.choice(draw.canvases)
    for _ in range(MAX_LAYOUT_TRIES):  # a layout that does not fit is drawn again from the same stream
        scene = _Scene(rng, canvas, draw.wide)
        if _BUILDERS[family](scene):
            spec = scene.spec(split, f"{stream}-{seed}", seed, family)
            reward, details = score(spec, spec["gold_svg"])
            if reward != 1.0:  # a gold drawn from its own scene must meet its spec: anything else is a bug
                raise RuntimeError(f"gold of {spec['id']} ({family}) scores {reward}: {details}")
            return spec
    raise RuntimeError(f"no {family} layout on a {canvas} canvas fit in {MAX_LAYOUT_TRIES} tries")


def build_specs(split, families, per_family, first_seed):
    """Return `per_family` specs of each family, each on its own seed from first_seed up, by the split's roster."""
    roster = DRAWS[split].roster
    return [
        build_spec(split, first_seed + k * len(roster) + roster.index(family), family)
        for family in families
        for k in range(per_family)
    ]


def eval_specs(seed, per_family):
    """Return eval set `seed`: `per_family` eval-split specs of every family, held-out ones included."""
    if per_family * len(FAMILIES) > EVAL_SEED_STRIDE:
        raise ValueError(f"per_family x {len(FAMILIES)} families must stay at or below {EVAL_SEED_STRIDE}")
    return build_specs("eval", FAMILIES, per_family, seed * EVAL_SEED_STRIDE)


def dev_specs(seed, per_family):
    """Return dev set `seed`: `per_family` specs of every train-only family, worded and drawn as eval specs are."""
    if per_family * len(TRAIN_ONLY_FAMILIES) > EVAL_SEED_STRIDE:
        raise ValueError(f"per_family x {len(TRAIN_ONLY_FAMILIES)} families must stay at or below {EVAL_SEED_STRIDE}")
    return build_specs("dev", TRAIN_ONLY_FAMILIES, per_family, seed * EVAL_SEED_STRIDE)


class _Scene:
    """Gold objects (in drawing order), their groups, constraints and spec sentences."""

    def __init__(self, rng, canvas, wide):
        self.rng, self.canvas, self.wide = rng, canvas, wide
        self.groups, self.objects, self.constraints, self.sentences = [], [], [], []
        self._used = set()

    def group(self, kind, count, size=None, low=3, high=8):
        """Add a group of `count` shapes of a fresh (class, colour), sized `size` or sampled in [low, high]."""
        shape_class = "rect" if kind in ("square", "rectangle") else kind
        colour = self.rng.choice([c for c in PALETTE if (shape_class, c) not in self._used])
        self._used.add((shape_class, colour))
        group = {"id": f"g{len(self.groups)}", "kind": kind, "colour": colour, "count": count}
        group["size"] = size or self._sample_size(kind, low, high)
        self.groups.append(group)
        return group

    def _sample_size(self, kind, low, high):
        """A (w, h) in multiples of 10, so every half-size and corner stays on the 5-px lattice."""
        w = 10 * max(1, round(self.rng.randint(low, high) * min(self.canvas) / 200))
        if kind in ("circle", "square"):
            return (w, w)
        if kind == "rectangle":
            h = 10 * max(1, round(w * self.rng.choice((0.4, 0.5, 2.0, 2.5)) / 10))
            return (w, h) if abs(w - h) >= max(10, 0.3 * max(w, h)) else (w, 2 * w)
        return (w, 10 * max(1, round(w * self.rng.choice((0.8, 1.0, 1.2)) / 10)))

    def say(self, phrase, **values):
        """`phrase` in one of its WORDINGS at random in a wide scene, else in the first, drawing nothing."""
        wordings = WORDINGS[phrase]
        return (self.rng.choice(wordings) if self.wide else wordings[0]).format(**values)

    def lattice(self, low, high):
        """A multiple of 5 in [low, high], or None when there is none."""
        first, last = int(-(-low // 5)), int(high // 5)
        return 5 * self.rng.randint(first, last) if first <= last else None

    def place(self, group, centre):
        self.objects.append((group, centre))

    def free_centre(self, size, margin=5, tries=100):
        """A lattice centre whose box keeps `margin` from the canvas edge and from every placed object."""
        w, h = size
        for _ in range(tries):
            cx = self.lattice(w / 2 + margin, self.canvas[0] - w / 2 - margin)
            cy = self.lattice(h / 2 + margin, self.canvas[1] - h / 2 - margin)
            if cx is None or cy is None:
                return None
            if all(not _boxes_overlap((cx, cy, w, h), self.box(o), margin) for o in self.objects):
                return (cx, cy)
        return None

    def box(self, obj):
        group, (cx, cy) = obj
        return (cx, cy, *group["size"])

    def fits(self, centre, size):
        (cx, cy), (w, h) = centre, size
        return w / 2 + 5 <= cx <= self.canvas[0] - w / 2 - 5 and h / 2 + 5 <= cy <= self.canvas[1] - h / 2 - 5

    def spec(self, split, spec_id, seed, family):
        w, h = self.canvas
        prompt = f"On a {w}x{h} canvas, " + " ".join(self.sentences) + "\n\n" + INSTRUCTIONS
        groups = [{k: g[k] for k in ("id", "kind", "colour", "count")} for g in self.groups]
        return {
            "id": spec_id,
            "split": split,
            "seed": seed,
            "family": family,
            "held_out": family in HELD_OUT_FAMILIES or self.canvas in HELD_OUT_CANVASES,
            "canvas": [w, h],
            "prompt": prompt,
            "groups": groups,
            "constraints": self.constraints,
            "gold_svg": self.gold_svg(),
        }

    def gold_svg(self):
        w, h = self.canvas
        lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
        lines += [_element(group, centre) for group, centre in self.objects]
        return "\n".join([*lines, "</svg>"])


def _boxes_overlap(a, b, margin):
    return abs(a[0] - b[0]) * 2 < a[2] + b[2] + 2 * margin and abs(a[1] - b[1]) * 2 < a[3] + b[3] + 2 * margin


def _num(value):
    return f"{value:g}"


def _element(group, centre):
    (cx, cy), (w, h), colour = centre, group["size"], group["colour"]
    if group["kind"] == "circle":
        return f'  <circle cx="{_num(cx)}" cy="{_num(cy)}" r="{_num(w / 2)}" fill="{colour}"/>'
    if group["kind"] == "triangle":
        points = [(cx, cy - h / 2), (cx - w / 2, cy + h / 2), (cx + w / 2, cy + h / 2)]
        text = " ".join(f"{_num(x)},{_num(y)}" for x, y in points)
        return f'  <polygon points="{text}" fill="{colour}"/>'
    x, y = cx - w / 2, cy - h / 2
    return f'  <rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{_num(h)}" fill="{colour}"/>'


def _noun(group, plural=False):
    return f"{group['colour']} {group['kind']}{'s' if plural else ''}"


def _sized(group):
    """`group`'s noun phrase with its size, as the spec states it."""
    w, h = group["size"]
    plural = group["count"] > 1
    count = _NUMBER_WORDS[group["count"]] if plural else ("an" if group["colour"][0] in "aeiou" else "a")
    noun = _noun(group, plural)
    if group["kind"] == "circle":
        return f"{count} {noun} of radius {_num(w / 2)}"
    if group["kind"] == "square":
        return f"{count} {noun} of side {_num(w)}"
    pointing = " pointing up" if group["kind"] == "triangle" else ""
    return f"{count} {noun} {_num(w)} wide and {_num(h)} tall{pointing}"


def _size_constraint(group):
    return {"type": "size", "group": group["id"], "w": group["size"][0], "h": group["size"][1]}


def _at_constraint(group, points):
    return {"type": "at", "group": group["id"], "points": [list(p) for p in points]}


def _pattern(wording):
    """A regex matching `wording` with every {field} captured (numbers as digits, phrases up to a full stop)."""
    parts = re.split(r"\{(\w+)\}", wording)
    return "".join(
        re.escape(part) if i % 2 == 0 else (rf"(?P<{part}>\d+)" if part[0] in "xy" else rf"(?P<{part}>[^.]+?)")
        for i, part in enumerate(parts)
    )


_CANONICAL = [(re.compile(_pattern(other)), wordings[0]) for wordings in WORDINGS.values() for other in wordings[1:]]


def canonical_task(text):
    """`text` with every train-only wording replaced by the eval's first wording of the same phrase."""
    for pattern, first in _CANONICAL:
        text = pattern.sub(lambda m, first=first: first.format(**m.groupdict()), text)
    return text


def _build_count(scene):
    """Two or three groups of one to four shapes each, no two overlapping, every side at least a tenth of the
    canvas (a stated floor, so the inventory cannot be met by dots)."""
    kinds = scene.rng.sample(KINDS, scene.rng.randint(2, 3))
    groups = [scene.group(kind, scene.rng.randint(1, 4), low=2, high=6) for kind in kinds]
    smallest = 5 * round(min(scene.canvas) / 50)
    if any(min(g["size"]) < smallest for g in groups):
        return False
    for group in groups:
        for _ in range(group["count"]):
            centre = scene.free_centre(group["size"])
            if centre is None:
                return False
            scene.place(group, centre)
    phrases = [f"{_NUMBER_WORDS[g['count']]} {_noun(g, g['count'] > 1)}" for g in groups]
    apart = scene.say("apart")
    scene.sentences.append(
        f"draw {', '.join(phrases[:-1])} and {phrases[-1]}. {apart}, and every shape is at least "
        f"{smallest} wide and {smallest} tall."
    )
    ids = [g["id"] for g in groups]
    scene.constraints += [{"type": "separate", "groups": ids}, {"type": "min_size", "groups": ids, "value": smallest}]
    return True


def _build_absolute(scene):
    """One or two shapes at stated centres with stated sizes."""
    phrases = []
    for kind in scene.rng.sample(KINDS, scene.rng.randint(1, 2)):
        group = scene.group(kind, 1)
        centre = scene.free_centre(group["size"], margin=10)
        if centre is None:
            return False
        scene.place(group, centre)
        phrases.append(f"{_sized(group)} {scene.say('centred', x=centre[0], y=centre[1])}")
        scene.constraints += [_size_constraint(group), _at_constraint(group, [centre])]
    scene.sentences.append(f"draw {' and '.join(phrases)}.")
    return True


def _build_relative(scene):
    """Two sized shapes placed by one relation (left of, above, inside), sometimes a third at a stated centre."""
    relation = scene.rng.choice(("left_of", "above", "inside"))
    if relation == "inside":
        outer = scene.group(scene.rng.choice(("circle", "square", "rectangle")), 1, low=7, high=10)
        inner = scene.group(scene.rng.choice([k for k in KINDS if k != outer["kind"]]), 1, low=1, high=3)
        if max(inner["size"]) * 2 > min(outer["size"]):
            return False
        centre = scene.free_centre(outer["size"])
        if centre is None:
            return False
        scene.place(outer, centre)
        scene.place(inner, centre)
        scene.sentences.append(f"draw {_sized(outer)} with {_sized(inner)} inside it, drawn on top of it.")
        scene.constraints.append({"type": "inside", "a": inner["id"], "b": outer["id"]})
        pair = (outer, inner)
    else:
        first, second = (scene.group(k, 1) for k in scene.rng.sample(KINDS, 2))
        a = scene.free_centre(first["size"])
        b = scene.free_centre(second["size"]) if a else None
        axis = 0 if relation == "left_of" else 1
        if b is None or a[axis] + first["size"][axis] / 2 >= b[axis] - second["size"][axis] / 2:
            return False
        scene.place(first, a)
        scene.place(second, b)
        scene.sentences.append(scene.say(relation, a=_sized(first), b=_sized(second)))
        scene.constraints.append({"type": relation, "a": first["id"], "b": second["id"]})
        pair = (first, second)
    scene.constraints += [_size_constraint(g) for g in pair]
    if scene.rng.random() < 0.5:
        third = scene.group(scene.rng.choice(KINDS), 1, low=2, high=5)
        centre = scene.free_centre(third["size"])
        if centre is None:
            return False
        scene.place(third, centre)
        scene.sentences.append(
            f"Also draw {_sized(third)} centred at ({centre[0]}, {centre[1]}), overlapping nothing."
        )
        scene.constraints += [
            _size_constraint(third),
            _at_constraint(third, [centre]),
            {"type": "separate", "groups": [third["id"], pair[0]["id"]]},
            {"type": "separate", "groups": [third["id"], pair[1]["id"]]},
        ]
    return True


def _row(scene, group, horizontal):
    """Place `group` evenly spaced along a row (or column) clear of placed objects; return the end centres or None."""
    count, size = group["count"], group["size"]
    along, across = (0, 1) if horizontal else (1, 0)
    gap = (
        scene.lattice(size[along] + 5, size[along] + 80)
        if scene.wide
        else scene.lattice(size[along] + 10, size[along] + 30)
    )
    span = gap * (count - 1)
    start = scene.lattice(size[along] / 2 + 10, scene.canvas[along] - span - size[along] / 2 - 10)
    line = scene.lattice(size[across] / 2 + 10, scene.canvas[across] - size[across] / 2 - 10)
    if start is None or line is None:
        return None
    centres = []
    for i in range(count):
        position = [0, 0]
        position[along], position[across] = start + i * gap, line
        centres.append(tuple(position))
    if any(_boxes_overlap((*c, *size), scene.box(o), 5) for c in centres for o in scene.objects):
        return None
    for centre in centres:
        scene.place(group, centre)
    return centres[0], centres[-1]


def _build_row(scene):
    """Three to five equal shapes in an evenly spaced row or column with stated end centres."""
    group = scene.group(scene.rng.choice(KINDS), scene.rng.randint(3, 5), low=2, high=4)
    horizontal = scene.rng.random() < 0.6
    ends = _row(scene, group, horizontal)
    if ends is None:
        return False
    (x0, y0), (x1, y1) = ends
    shape = "horizontal row" if horizontal else "vertical column"
    spaced, ends = scene.say("spaced"), scene.say("ends", x0=x0, y0=y0, x1=x1, y1=y1)
    scene.sentences.append(f"draw {_sized(group)} in a {shape}, {spaced}, {ends}.")
    scene.constraints += [
        _size_constraint(group),
        {"type": "aligned", "groups": [group["id"]], "axis": "y" if horizontal else "x"},
        {"type": "even_spacing", "group": group["id"], "axis": "x" if horizontal else "y"},
        _at_constraint(group, [(x0, y0), (x1, y1)]),
    ]
    return True


def _build_z_order(scene):
    """A smaller sized shape overlapping a larger one, both at stated centres, and drawn on top of it."""
    bottom = scene.group(scene.rng.choice(("circle", "square", "rectangle")), 1, low=6, high=9)
    top = scene.group(scene.rng.choice(KINDS), 1, low=2, high=4)
    a = scene.free_centre(bottom["size"], margin=10)
    if a is None:
        return False
    w, h = bottom["size"]
    b = (scene.lattice(a[0] - w / 4, a[0] + w / 4), scene.lattice(a[1] - h / 4, a[1] + h / 4))
    if None in b or not scene.fits(b, top["size"]) or max(top["size"]) > 0.6 * min(w, h):
        return False
    scene.place(bottom, a)
    scene.place(top, b)
    scene.sentences.append(
        f"draw {_sized(bottom)} {scene.say('centred', x=a[0], y=a[1])} and "
        f"{_sized(top)} {scene.say('centred', x=b[0], y=b[1])}. "
        f"The {_noun(top)} overlaps the {_noun(bottom)} and {scene.say('on_top')}."
    )
    scene.constraints += [
        _size_constraint(bottom),
        _size_constraint(top),
        _at_constraint(bottom, [a]),
        _at_constraint(top, [b]),
        {"type": "on_top", "a": top["id"], "b": bottom["id"]},
    ]
    return True


def _build_composition(scene):
    """An evenly spaced row (or column) of equal shapes entirely above (or left of) a sized shape."""
    row = scene.group(scene.rng.choice(KINDS), scene.rng.randint(3, 4), low=2, high=3)
    horizontal = scene.rng.random() < 0.5
    if _row(scene, row, horizontal) is None:
        return False
    other = scene.group(scene.rng.choice([k for k in KINDS if k != row["kind"]]), 1)
    centre = scene.free_centre(other["size"], margin=10)
    if centre is None:
        return False
    axis = 1 if horizontal else 0
    row_end = max(c[axis] for _, c in scene.objects) + row["size"][axis] / 2
    if row_end >= centre[axis] - other["size"][axis] / 2:
        return False
    scene.place(other, centre)
    relation, words = ("above", "entirely above") if horizontal else ("left_of", "entirely to the left of")
    shape = "horizontal row" if horizontal else "vertical column"
    scene.sentences.append(
        f"draw {_sized(row)} in an evenly spaced {shape}, {words} {_sized(other)} centred at "
        f"({centre[0]}, {centre[1]})."
    )
    scene.constraints += [
        _size_constraint(row),
        _size_constraint(other),
        {"type": "aligned", "groups": [row["id"]], "axis": "y" if horizontal else "x"},
        {"type": "even_spacing", "group": row["id"], "axis": "x" if horizontal else "y"},
        _at_constraint(other, [centre]),
        {"type": relation, "a": row["id"], "b": other["id"]},
    ]
    return True


def _build_diagonal(scene):
    """Three to five equal shapes evenly spaced on a slanted line between stated end centres."""
    group = scene.group(scene.rng.choice(KINDS), scene.rng.randint(3, 5), low=2, high=4)
    n, (w, h) = group["count"], group["size"]
    dx = scene.lattice(w + 5, w + 60) * scene.rng.choice((1, -1))
    dy = scene.lattice(h + 5, h + 60) * scene.rng.choice((1, -1))
    x = scene.lattice(w / 2 + 10, scene.canvas[0] - w / 2 - 10 - abs(dx) * (n - 1))
    y = scene.lattice(h / 2 + 10, scene.canvas[1] - h / 2 - 10 - abs(dy) * (n - 1))
    if x is None or y is None:
        return False
    x0, y0 = (x if dx > 0 else x - dx * (n - 1)), (y if dy > 0 else y - dy * (n - 1))
    points = [(x0 + i * dx, y0 + i * dy) for i in range(n)]
    for point in points:
        scene.place(group, point)
    (xa, ya), (xb, yb) = points[0], points[-1]
    spaced, ends = scene.say("spaced"), scene.say("ends", x0=xa, y0=ya, x1=xb, y1=yb)
    scene.sentences.append(f"draw {_sized(group)} {spaced} along a straight slanted line, {ends}.")
    scene.constraints += [_size_constraint(group), _at_constraint(group, points)]
    return True


def _area(group):
    w, h = group["size"]
    return {"circle": math.pi / 4, "triangle": 0.5}.get(group["kind"], 1.0) * w * h


def _fits_inside(inner, outer, margin=5):
    """Whether `inner` at `outer`'s centre keeps `margin` inside it and covers at most half of it (more would hide
    the container from the verifier's visibility gate)."""
    (iw, ih), (ow, oh) = inner["size"], outer["size"]
    if _area(inner) > 0.5 * _area(outer):
        return False
    if outer["kind"] != "circle":
        return iw + 2 * margin <= ow and ih + 2 * margin <= oh
    reach = iw / 2 if inner["kind"] == "circle" else math.hypot(iw / 2, ih / 2)  # a triangle's base corners too
    return reach + margin <= ow / 2


def _build_nested(scene):
    """Two or three shapes sharing a stated centre, each inside the one before it and drawn over it."""
    groups = [scene.group(scene.rng.choice(("circle", "square", "rectangle")), 1, low=7, high=10)]
    depth = scene.rng.randint(1, 2)
    for level in range(depth):
        kind = scene.rng.choice(KINDS if level == depth - 1 else ("circle", "square", "rectangle"))
        inner = scene.group(kind, 1, low=2, high=7)
        if not _fits_inside(inner, groups[-1]):
            return False
        groups.append(inner)
    centre = scene.free_centre(groups[0]["size"], margin=10)
    if centre is None:
        return False
    for group in groups:
        scene.place(group, centre)
    names = [_sized(group) for group in groups]
    scene.sentences.append(
        f"draw {names[0]} {scene.say('centred', x=centre[0], y=centre[1])}, with {', and inside that '.join(names[1:])}"
        f", all sharing that centre; each shape lies inside the one before it and {scene.say('on_top')}."
    )
    for group in groups:
        scene.constraints += [_size_constraint(group), _at_constraint(group, [centre])]
    for outer, inner in itertools.pairwise(groups):
        scene.constraints += [
            {"type": "inside", "a": inner["id"], "b": outer["id"]},
            {"type": "on_top", "a": inner["id"], "b": outer["id"]},
        ]
    return True


def _build_ordered(scene):
    """Three or four shapes of one kind and different sizes in a row (or column), in a stated order, apart."""
    kind = scene.rng.choice(KINDS)
    groups = [scene.group(kind, 1, low=2, high=6) for _ in range(scene.rng.randint(3, 4))]
    if len({group["size"] for group in groups}) < len(groups):
        return False
    horizontal = scene.rng.random() < 0.6
    along, across = (0, 1) if horizontal else (1, 0)
    thickest = max(group["size"][across] for group in groups)
    line = scene.lattice(thickest / 2 + 10, scene.canvas[across] - thickest / 2 - 10)
    edge = scene.lattice(10, 40)
    if line is None:
        return False
    for group in groups:
        length = group["size"][along]
        if edge + length + 10 > scene.canvas[along]:
            return False
        centre = [0, 0]
        centre[along], centre[across] = edge + length / 2, line
        scene.place(group, tuple(centre))
        edge += length + scene.lattice(10, 40)
    shape, order = (
        ("horizontal row", "from left to right") if horizontal else ("vertical column", "from top to bottom")
    )
    names = [_sized(group) for group in groups]
    scene.sentences.append(
        f"draw {', '.join(names[:-1])} and {names[-1]} in a {shape}, {order} in that order, centres on one line. "
        f"{scene.say('apart')}."
    )
    relation = "left_of" if horizontal else "above"
    scene.constraints += [_size_constraint(group) for group in groups]
    scene.constraints.append(
        {"type": "aligned", "groups": [group["id"] for group in groups], "axis": "y" if horizontal else "x"}
    )
    scene.constraints += [{"type": relation, "a": a["id"], "b": b["id"]} for a, b in itertools.pairwise(groups)]
    return True


def _build_symmetry(scene):
    """A sized shape at a stated centre and a same-sized one mirroring it across the vertical centre line."""
    kind = scene.rng.choice(KINDS)
    first = scene.group(kind, 1)
    second = scene.group(kind, 1, first["size"])
    centre = scene.free_centre(first["size"], margin=10)
    if centre is None or centre[0] + first["size"][0] / 2 + 5 > scene.canvas[0] / 2:
        return False
    scene.place(first, centre)
    scene.place(second, (scene.canvas[0] - centre[0], centre[1]))
    scene.sentences.append(
        f"draw {_sized(first)} centred at ({centre[0]}, {centre[1]}), and {_sized(second)} "
        f"that mirrors it across the vertical centre line of the canvas."
    )
    scene.constraints += [
        _size_constraint(first),
        _at_constraint(first, [centre]),
        {"type": "symmetric", "a": second["id"], "b": first["id"]},
    ]
    return True


def _build_grid(scene):
    """A rows x cols grid of equal shapes from a stated top-left centre and spacing."""
    rows, cols = scene.rng.choice(((2, 2), (2, 3), (3, 2), (3, 3)))
    group = scene.group(scene.rng.choice(KINDS), rows * cols, low=1, high=3)
    w, h = group["size"]
    dx, dy = scene.lattice(w + 10, w + 25), scene.lattice(h + 10, h + 25)
    x0 = scene.lattice(w / 2 + 10, scene.canvas[0] - dx * (cols - 1) - w / 2 - 10)
    y0 = scene.lattice(h / 2 + 10, scene.canvas[1] - dy * (rows - 1) - h / 2 - 10)
    if x0 is None or y0 is None:
        return False
    points = [(x0 + c * dx, y0 + r * dy) for r in range(rows) for c in range(cols)]
    for point in points:
        scene.place(group, point)
    size = _sized({**group, "count": 1}).split(" ", 3)[-1]  # the size words after "a(n) <colour> <kind>"
    scene.sentences.append(
        f"draw a grid of {_NUMBER_WORDS[rows]} rows and {_NUMBER_WORDS[cols]} columns of {_noun(group, plural=True)} "
        f"{size}: the top-left one centred at ({x0}, {y0}), centres {dx} apart horizontally and {dy} apart vertically."
    )
    scene.constraints += [_size_constraint(group), _at_constraint(group, points)]
    return True


_BUILDERS = {
    "count": _build_count,
    "absolute": _build_absolute,
    "relative": _build_relative,
    "row": _build_row,
    "z_order": _build_z_order,
    "composition": _build_composition,
    "diagonal": _build_diagonal,
    "nested": _build_nested,
    "ordered": _build_ordered,
    "symmetry": _build_symmetry,
    "grid": _build_grid,
}
