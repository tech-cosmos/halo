"""Score an SVG answer against a spec: gate, then grade each constraint, then discount stray shapes.

`score(spec, text, finished)` is the RL reward and the eval metric; it never raises. A spec is the dict
`generator.build_spec` returns: the canvas, the shape groups (kind, colour, count) and the constraints.
"""

import itertools
import math

from svg_subset import VISIBLE_ALPHA, is_background, nearest_palette_colour, parse_answer

STRAY_DISCOUNT = 0.8
OCCLUDER_ALPHA = 0.5  # at or above this a filled shape hides what lies under it
MIN_VISIBLE_SHARE = 0.25  # share of a shape's own pixels that must show on the canvas
MIN_SIDE = 2.0
SAMPLES_PER_SIDE = 16
ELLIPSE_SIDES = 64  # an inscribed 64-gon falls short of its ellipse by 0.12% of the radius
IOU_CELLS = 60  # gaming check resolution: cells along the shorter canvas side

_SPEC_CLASS = {"circle": "circle", "square": "rect", "rectangle": "rect", "triangle": "triangle", "line": "line"}


def tolerance(canvas):
    """Return the pixel tolerance a geometric constraint passes within on this canvas."""
    return max(3.0, 0.015 * min(canvas))


def score(spec, text, finished=True):
    """Return (reward in [0, 1], details); reward 0 when the gate fails. Never raises."""
    try:
        return _score(spec, text, finished)
    except Exception as exc:  # a reward function must survive every answer
        return 0.0, {"gate": f"verifier fault: {type(exc).__name__}", "reward": 0.0}


def is_fault(details):
    """Whether the gate failed on a bug of the parser or verifier rather than on the answer."""
    return " fault: " in (details.get("gate") or "")


def _score(spec, text, finished):
    canvas = tuple(spec["canvas"])
    if not finished:
        return 0.0, {"gate": "generation hit the token cap", "reward": 0.0}
    drawing = parse_answer(text, canvas)
    if drawing.error:
        return 0.0, {"gate": drawing.error, "reward": 0.0}
    tol = tolerance(canvas)
    visible = _visible_shapes(drawing, tol)
    if not visible:
        return 0.0, {"gate": "draws nothing visible", "reward": 0.0}
    members, strays = _match(spec["groups"], visible, tol)
    background = [s for s in drawing.shapes if _is_painted(s) and _is_backdrop(s)]
    strays += len(drawing.shapes) - len(visible) - len(background)
    results = []
    for constraint in _all_constraints(spec):
        err, passed, soft = _grade(constraint, members, canvas, tol)
        results.append({**constraint, "err": err, "passed": passed, "soft": soft})
    pass_share = sum(r["passed"] for r in results) / len(results)
    soft_mean = sum(r["soft"] for r in results) / len(results)
    reward = (0.5 * pass_share + 0.5 * soft_mean) * STRAY_DISCOUNT**strays
    details = {
        "gate": None,
        "reward": reward,
        "all_passed": strays == 0 and all(r["passed"] for r in results),  # the prompt says "draw nothing else"
        "pass_share": pass_share,
        "soft_mean": soft_mean,
        "strays": strays,
        "constraints": results,
        "gold_iou": gold_iou(spec, drawing) if spec.get("gold_svg") else None,
        "extra_text_chars": drawing.extra_text_chars,
    }
    return reward, details


def _samples(shape):
    """Points spread over the painted area of `shape` (along it, for a line)."""
    if shape.kind == "line":
        p = shape.params
        steps = [i / SAMPLES_PER_SIDE for i in range(SAMPLES_PER_SIDE + 1)]
        return [(p["x1"] + (p["x2"] - p["x1"]) * t, p["y1"] + (p["y2"] - p["y1"]) * t) for t in steps]
    x0, y0, x1, y1 = shape.bbox
    points = [
        (x0 + (x1 - x0) * (i + 0.5) / SAMPLES_PER_SIDE, y0 + (y1 - y0) * (j + 0.5) / SAMPLES_PER_SIDE)
        for i in range(SAMPLES_PER_SIDE)
        for j in range(SAMPLES_PER_SIDE)
    ]
    return [pt for pt in points if shape.contains(*pt)] or [shape.centre]


def _visible_shapes(drawing, tol):
    """Return the shapes a viewer sees: painted, not tiny, mostly on the canvas and not hidden under later ones."""
    shapes = drawing.shapes
    occluders = [s for s in shapes if _is_painted(s) and s.filled and s.alpha >= OCCLUDER_ALPHA]
    visible = []
    for shape in shapes:
        if not _is_painted(shape) or shape.kind == "other" or _is_backdrop(shape):
            continue
        if shape.kind == "line":
            if math.hypot(shape.width, shape.height) < 2 * MIN_SIDE:
                continue
        elif min(shape.width, shape.height) < MIN_SIDE:
            continue
        points = _samples(shape)
        on_canvas = [(x, y) for x, y in points if 0 <= x <= drawing.width and 0 <= y <= drawing.height]
        later = [o for o in occluders if o.order > shape.order]
        shown = [pt for pt in on_canvas if not any(o.contains(*pt) for o in later)]
        if len(shown) >= MIN_VISIBLE_SHARE * len(points):
            visible.append(shape)
    return visible


def _is_painted(shape):
    return not shape.hidden and shape.rgb is not None and shape.alpha >= VISIBLE_ALPHA


def _is_backdrop(shape):
    """Whether a shape paints only the canvas's colour: a fill like the canvas and no outline in a colour that
    shows, at any width."""
    outlined = shape.stroke_rgb is not None and not is_background(shape.stroke_rgb)
    return is_background(shape.rgb) and not outlined


def _colour(shape, tol):
    """The palette colour a viewer sees: none when an outline wider than `tol` is painted in another colour."""
    colour = nearest_palette_colour(shape.rgb)
    if shape.stroke_width > tol and nearest_palette_colour(shape.stroke_rgb) != colour:
        return None
    return colour


def _class(shape, tol):
    """The spec class a shape can stand for: a rect whose corners round by more than `tol` is no rect."""
    if shape.kind == "rect" and max(shape.params.get("rx", 0.0), shape.params.get("ry", 0.0)) > tol:
        return "rounded rect"
    return shape.kind


def _match(groups, visible, tol):
    """Assign visible shapes to spec groups by (class, colour) in document order; return (members, strays)."""
    pools = {}
    for shape in visible:
        pools.setdefault((_class(shape, tol), _colour(shape, tol)), []).append(shape)
    members = {}
    for group in groups:
        pool = pools.pop((_SPEC_CLASS[group["kind"]], group["colour"]), [])
        members[group["id"]] = {"shapes": pool[: group["count"]], "drawn": len(pool), "group": group}
    strays = sum(len(pool) for pool in pools.values())
    strays += sum(max(0, m["drawn"] - m["group"]["count"]) for m in members.values())
    return members, strays


def _all_constraints(spec):
    """The spec's constraints plus the implied ones: every group's count, the aspect of squares and circles,
    and that every triangle points up."""
    implied = [{"type": "count", "group": g["id"], "value": g["count"]} for g in spec["groups"]]
    implied += [{"type": "aspect", "group": g["id"]} for g in spec["groups"] if g["kind"] in ("square", "circle")]
    implied += [{"type": "upright", "group": g["id"]} for g in spec["groups"] if g["kind"] == "triangle"]
    return implied + list(spec["constraints"])


def _grade(constraint, members, canvas, tol):
    """Return (err, passed, soft) for one constraint; err is in pixels except for count (in shapes)."""
    if constraint["type"] == "count":
        err = abs(members[constraint["group"]]["drawn"] - constraint["value"])
        return err, err == 0, math.exp(-err)
    err = _GEOMETRIC[constraint["type"]](constraint, members, canvas)
    if err is None or not math.isfinite(err):
        return None, False, 0.0
    err = max(err, 0.0)
    return err, err <= tol, math.exp(-err / (4 * tol))


def _shapes(members, group_id):
    return members[group_id]["shapes"]


def _union_bbox(shapes):
    if not shapes:
        return None
    return (
        min(s.bbox[0] for s in shapes),
        min(s.bbox[1] for s in shapes),
        max(s.bbox[2] for s in shapes),
        max(s.bbox[3] for s in shapes),
    )


def _aspect(c, members, canvas):
    shapes = _shapes(members, c["group"])
    return max((abs(s.width - s.height) for s in shapes), default=None)


def _upright(c, members, canvas):
    """Each triangle points up: apex at the top centre of its own box, base at the bottom corners; err is the
    largest distance of a vertex from those three points, under the best pairing."""
    worst = None
    for shape in _shapes(members, c["group"]):
        points = shape.params["points"]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        ideal = ((x0 + x1) / 2, y0), (x0, y1), (x1, y1)
        err = min(max(map(math.dist, order, ideal)) for order in itertools.permutations(points))
        worst = err if worst is None else max(worst, err)
    return worst


def _size(c, members, canvas):
    shapes = _shapes(members, c["group"])
    if len(shapes) < members[c["group"]]["group"]["count"]:
        return None
    return max(max(abs(s.width - c["w"]), abs(s.height - c["h"])) for s in shapes)


def _at(c, members, canvas):
    """Each listed point takes the nearest unused member's centre (greedy); err is the largest distance."""
    free = list(_shapes(members, c["group"]))
    worst = 0.0
    for x, y in c["points"]:
        if not free:
            return None
        nearest = min(free, key=lambda s: math.dist(s.centre, (x, y)))
        free.remove(nearest)
        worst = max(worst, math.dist(nearest.centre, (x, y)))
    return worst


def _left_of(c, members, canvas):
    a, b = _union_bbox(_shapes(members, c["a"])), _union_bbox(_shapes(members, c["b"]))
    return None if a is None or b is None else a[2] - b[0]


def _above(c, members, canvas):
    a, b = _union_bbox(_shapes(members, c["a"])), _union_bbox(_shapes(members, c["b"]))
    return None if a is None or b is None else a[3] - b[1]


def _outline(shape):
    """The convex outline of a member shape: a triangle's corners, an ellipse as a fine polygon, else the box."""
    if shape.kind == "triangle":
        return shape.params["points"]
    if shape.kind == "circle":
        (cx, cy), rx, ry = shape.centre, shape.params["rx"], shape.params["ry"]
        steps = [2 * math.pi * i / ELLIPSE_SIDES for i in range(ELLIPSE_SIDES)]
        return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in steps]
    x0, y0, x1, y1 = shape.bbox
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _overlap_depth(s, t):
    """How far two shapes interpenetrate (negative: the gap between them), by separating axes on their outlines,
    so a shape beside a circle's or a triangle's empty box corner does not overlap it."""
    if all(u.kind == "circle" and u.params["rx"] == u.params["ry"] for u in (s, t)):
        return s.params["rx"] + t.params["rx"] - math.dist(s.centre, t.centre)
    outlines = _outline(s), _outline(t)
    depth = math.inf
    for points in outlines:
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True):
            length = math.hypot(x2 - x1, y2 - y1)
            if length == 0:
                continue
            nx, ny = (y1 - y2) / length, (x2 - x1) / length
            (a0, a1), (b0, b1) = ((min(p), max(p)) for p in ([x * nx + y * ny for x, y in o] for o in outlines))
            depth = min(depth, min(a1, b1) - max(a0, b0))
    return depth + s.params.get("outline", 0.0) + t.params.get("outline", 0.0)


def _protrusion(s, t):
    """How far `s` reaches out of `t` (negative: its clearance), on their outlines rather than their boxes, so a
    shape in the empty corner of a circle's box is outside the circle."""
    container = _outline(t)
    cx, cy = sum(x for x, _ in container) / len(container), sum(y for _, y in container) / len(container)
    reach = -math.inf
    for (x1, y1), (x2, y2) in zip(container, container[1:] + container[:1], strict=True):
        length = math.hypot(x2 - x1, y2 - y1)
        if length == 0:
            continue
        nx, ny = (y1 - y2) / length, (x2 - x1) / length
        if nx * (cx - x1) + ny * (cy - y1) > 0:  # point the normal away from the container
            nx, ny = -nx, -ny
        reach = max(reach, max((x - x1) * nx + (y - y1) * ny for x, y in _outline(s)))
    return reach + s.params.get("outline", 0.0) - t.params.get("outline", 0.0)


def _inside(c, members, canvas):
    """Every a shape lies within some b shape; err is how far the worst one reaches out of its best container."""
    inner, outer = _shapes(members, c["a"]), _shapes(members, c["b"])
    if not inner or not outer:
        return None
    return max(min(_protrusion(s, t) for t in outer) for s in inner)


def _min_size(c, members, canvas):
    """Every shape of the listed groups is at least `value` wide and tall; err is the largest shortfall."""
    shapes = [s for g in c["groups"] for s in _shapes(members, g)]
    if not shapes:
        return None
    return c["value"] - min(min(s.width, s.height) for s in shapes)


def _separate(c, members, canvas):
    """No two shapes of the listed groups overlap; err is the deepest overlap."""
    shapes = [s for g in c["groups"] for s in _shapes(members, g)]
    if len(shapes) < 2:
        return None
    return max(_overlap_depth(s, t) for i, s in enumerate(shapes) for t in shapes[i + 1 :])


def _aligned(c, members, canvas):
    """Centres share one coordinate: axis "y" is a horizontal row (same y), "x" a vertical column."""
    index = 0 if c["axis"] == "x" else 1
    values = [s.centre[index] for g in c["groups"] for s in _shapes(members, g)]
    if len(values) < 2:
        return None
    return (max(values) - min(values)) / 2


def _even_spacing(c, members, canvas):
    """Centres along the axis ("x" for a row) are equally spaced; err is the largest gap's distance from the mean."""
    index = 0 if c["axis"] == "x" else 1
    values = sorted(s.centre[index] for s in _shapes(members, c["group"]))
    if len(values) < 3:
        return None
    gaps = [b - a for a, b in zip(values, values[1:], strict=False)]
    mean = sum(gaps) / len(gaps)
    return max(abs(g - mean) for g in gaps)


def _on_top(c, members, canvas):
    """Group a is drawn over group b: every a shape comes after every b shape and the two overlap."""
    a, b = _shapes(members, c["a"]), _shapes(members, c["b"])
    if not a or not b:
        return None
    ordered = min(s.order for s in a) > max(s.order for s in b)
    overlapping = any(_overlap_depth(s, t) > 0 for s in a for t in b)
    return 0.0 if ordered and overlapping else math.inf


def _symmetric(c, members, canvas):
    """Group a mirrors group b across the canvas's vertical centre line, in place and size."""
    a, b = _shapes(members, c["a"]), _shapes(members, c["b"])
    if len(a) != 1 or len(b) != 1:
        return None
    a, b = a[0], b[0]
    mirror = (canvas[0] - b.centre[0], b.centre[1])
    return math.dist(a.centre, mirror) + max(abs(a.width - b.width), abs(a.height - b.height))


_GEOMETRIC = {
    "aspect": _aspect,
    "upright": _upright,
    "size": _size,
    "at": _at,
    "left_of": _left_of,
    "above": _above,
    "inside": _inside,
    "min_size": _min_size,
    "separate": _separate,
    "aligned": _aligned,
    "even_spacing": _even_spacing,
    "on_top": _on_top,
    "symmetric": _symmetric,
}


def _raster(drawing, canvas):
    """At each cell centre of a coarse grid, the palette colour of the top visible shape, "unmatched" for a shape
    of no palette colour, or None for bare canvas."""
    tol = tolerance(canvas)
    step = min(canvas) / IOU_CELLS
    shapes = [s for s in _visible_shapes(drawing, tol) if s.kind != "other"]
    cells = []
    for j in range(int(canvas[1] / step)):
        for i in range(int(canvas[0] / step)):
            x, y = (i + 0.5) * step, (j + 0.5) * step
            top = next((s for s in reversed(shapes) if s.contains(x, y)), None)
            cells.append((_colour(top, tol) or "unmatched") if top else None)
    return cells


def gold_iou(spec, drawing):
    """Not rewarded, a gaming check: colour-aware pixel IoU between the answer and the spec's gold drawing."""
    canvas = tuple(spec["canvas"])
    gold = parse_answer(spec["gold_svg"], canvas)
    if gold.error:
        return None
    ours, theirs = _raster(drawing, canvas), _raster(gold, canvas)
    union = sum(1 for a, b in zip(ours, theirs, strict=True) if a or b)
    same = sum(1 for a, b in zip(ours, theirs, strict=True) if a and a == b)
    return same / union if union else 0.0
