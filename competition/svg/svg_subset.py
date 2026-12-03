"""Parse a model's answer into the shapes it draws, for the SVG subset the task allows.

`parse_answer` never raises: anything it cannot read is a gate failure with a reason, and drawing
elements outside the subset come back as shapes of kind ``other`` for the verifier to count as stray.
"""

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

MAX_ANSWER_CHARS = 20_000
MAX_ELEMENTS = 200
MAX_DEPTH = 16
MAX_MAGNITUDE = 1e6  # a larger number is no canvas coordinate, and its square could overflow a float
VISIBLE_ALPHA = 0.1  # below this opacity a fill or stroke counts as not painted

# The colours a spec may name, as CSS defines them; a drawn colour counts as the nearest one within
# COLOUR_MATCH_DISTANCE (Euclidean, 0-255 RGB), so "#00f", "rgb(0,0,255)" and "blue" are the same colour.
PALETTE = {
    "red": (255, 0, 0),
    "orange": (255, 165, 0),
    "yellow": (255, 255, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "purple": (128, 0, 128),
    "pink": (255, 192, 203),
    "brown": (165, 42, 42),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
}
COLOUR_MATCH_DISTANCE = 130.0
_NAMED_COLOURS = PALETTE | {
    "grey": (128, 128, 128),
    "white": (255, 255, 255),
    "lime": (0, 255, 0),
    "navy": (0, 0, 128),
    "maroon": (128, 0, 0),
    "violet": (238, 130, 238),
    "magenta": (255, 0, 255),
    "fuchsia": (255, 0, 255),
    "cyan": (0, 255, 255),
    "aqua": (0, 255, 255),
    "gold": (255, 215, 0),
    "silver": (192, 192, 192),
    "darkgreen": (0, 100, 0),
    "darkblue": (0, 0, 139),
    "darkred": (139, 0, 0),
    "lightblue": (173, 216, 230),
    "lightgreen": (144, 238, 144),
    "darkgray": (169, 169, 169),
    "darkgrey": (169, 169, 169),
    "lightgray": (211, 211, 211),
    "lightgrey": (211, 211, 211),
}
BACKGROUND = (255, 255, 255)
# A paint the parser cannot read: it draws (a browser falls back to some colour) but matches no palette entry.
UNREADABLE_PAINT = (-1, -1, -1)

_SHAPE_TAGS = {"rect", "circle", "ellipse", "line", "polygon"}
_OTHER_DRAWING_TAGS = {"path", "polyline", "text"}
_SKIPPED_TAGS = {"title", "desc", "metadata"}
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
# Attributes that move, clip, filter or reference other content: the verifier cannot see their effect.
_REFUSED_ATTRIBUTES = {"transform", "clip-path", "mask", "filter", "href"}
_PAINT_PROPERTIES = ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity", "opacity")
# `display` is not inherited in SVG, but a hidden ancestor hides its subtree, so carrying it down is equivalent.
_INHERITED = ("fill", "stroke", "stroke-width", "fill-opacity", "stroke-opacity", "visibility", "display")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?(px)?$")
_POINTS_SPLIT = re.compile(r"[\s,]+")
_SVG_BLOCK = re.compile(r"<svg\b.*?</svg\s*>", re.DOTALL | re.IGNORECASE)


@dataclass
class Shape:
    """One drawn element: its class, paint and geometry in canvas pixels."""

    kind: str  # rect | circle | triangle | line | polygon | other
    order: int
    rgb: tuple | None
    alpha: float
    filled: bool
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    params: dict = field(default_factory=dict)
    hidden: bool = False  # display:none or visibility:hidden
    stroke_rgb: tuple | None = None  # a painted outline of an area shape, which the geometry already includes
    stroke_width: float = 0.0

    @property
    def centre(self):
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    @property
    def width(self):
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self):
        return self.bbox[3] - self.bbox[1]

    def contains(self, x, y):
        """Whether the point is painted by this shape (fill for areas, the stroke for a line)."""
        p = self.params
        if self.kind == "rect":
            x0, y0, x1, y1 = self.bbox
            rx, ry = p.get("rx", 0.0), p.get("ry", 0.0)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                return False
            dx, dy = max(x0 + rx - x, 0.0, x - (x1 - rx)), max(y0 + ry - y, 0.0, y - (y1 - ry))
            return dx == 0 or dy == 0 or (dx / rx) ** 2 + (dy / ry) ** 2 <= 1.0
        if self.kind == "circle":
            return ((x - p["cx"]) / p["rx"]) ** 2 + ((y - p["cy"]) / p["ry"]) ** 2 <= 1.0
        if self.kind in ("triangle", "polygon"):
            points, outline = p["points"], p.get("outline", 0.0)
            if _point_in_polygon(x, y, points):
                return True
            edges = zip(points, points[1:] + points[:1], strict=True)
            return outline > 0 and any(_distance_to_segment(x, y, *a, *b) <= outline for a, b in edges)
        if self.kind == "line":
            return _distance_to_segment(x, y, p["x1"], p["y1"], p["x2"], p["y2"]) <= max(p["stroke_width"], 1.0) / 2
        return False


@dataclass
class Drawing:
    """The parsed answer: `error` is set when the gate fails, else the canvas and shapes in document order."""

    error: str | None = None
    width: float = 0.0
    height: float = 0.0
    shapes: list = field(default_factory=list)
    extra_text_chars: int = 0


def nearest_palette_colour(rgb):
    """Return the palette name within COLOUR_MATCH_DISTANCE of `rgb`, or None (also for the background's colour)."""
    if rgb is None or rgb == UNREADABLE_PAINT or is_background(rgb):
        return None
    name, distance = min(((n, math.dist(rgb, c)) for n, c in PALETTE.items()), key=lambda item: item[1])
    return name if distance <= COLOUR_MATCH_DISTANCE else None


def is_background(rgb):
    """Whether `rgb` is nearer the white canvas than any palette colour: such a shape cannot be seen."""
    if rgb is None or rgb == UNREADABLE_PAINT:
        return False
    return math.dist(rgb, BACKGROUND) < min(math.dist(rgb, c) for c in PALETTE.values())


def parse_answer(text, canvas):
    """Return the Drawing of the first ``<svg>`` block in `text`, gated against the (width, height) `canvas`."""
    try:
        return _parse_answer(text, canvas)
    except Exception as exc:  # the verifier is a reward: no input may crash it
        return Drawing(error=f"parser fault: {type(exc).__name__}")


def _parse_answer(text, canvas):
    if not isinstance(text, str) or not text.strip():
        return Drawing(error="empty answer")
    if len(text) > MAX_ANSWER_CHARS:
        return Drawing(error="answer too long")
    if re.search(r"<!(DOCTYPE|ENTITY)", text, re.IGNORECASE):
        return Drawing(error="DOCTYPE or ENTITY declaration")
    blocks = _SVG_BLOCK.findall(text)
    if len(blocks) != 1:
        return Drawing(error="no svg block" if not blocks else "more than one svg block")
    outside = _SVG_BLOCK.sub("", text).replace("```svg", "").replace("```xml", "").replace("```", "")
    try:
        root = ET.fromstring(blocks[0])
    except ET.ParseError:
        return Drawing(error="malformed XML")
    if _local(root.tag) != "svg":
        return Drawing(error="root is not svg")
    if _foreign(root.tag):
        return Drawing(error="svg outside the SVG namespace")
    refused = _REFUSED_ATTRIBUTES.intersection(_local(k) for k in root.attrib)
    if refused:
        return Drawing(error=f"unsupported attribute {sorted(refused)[0]}")
    error = _check_canvas(root, canvas)
    if error:
        return Drawing(error=error)
    drawing = Drawing(width=float(canvas[0]), height=float(canvas[1]), extra_text_chars=len(outside.strip()))
    root_style = {"fill": "black", "stroke": "none", "stroke-width": "1", "visibility": "visible"}
    style = _presentation(root, root_style)
    if "refused" in style:
        return Drawing(error=f"unsupported style property {style['refused']}")
    opacity = _unit_interval(style.get("opacity"), 1.0)
    backdrop = _css_background(root)
    if backdrop is not None:  # a browser fills the root's box with it, under every shape
        drawing.shapes.append(Shape("rect", -1, backdrop, opacity, True, (0.0, 0.0, drawing.width, drawing.height)))
    error = _walk(root, style, opacity, 0, drawing)
    if error:
        return Drawing(error=error)
    if len(drawing.shapes) > MAX_ELEMENTS:
        return Drawing(error="too many elements")
    return drawing


def _local(name):
    """An element or attribute name without its namespace; case is kept, as SVG's names are case-sensitive."""
    return name.rsplit("}", 1)[-1] if isinstance(name, str) else ""


def _foreign(name):
    """Whether an element name sits in a namespace other than SVG's: a viewer draws no such element."""
    return name.startswith("{") and not name.startswith("{" + SVG_NAMESPACE + "}")


def _css_background(root):
    """The paint of the root's CSS ``background`` or ``background-color`` declaration, or None."""
    paint = None
    for declaration in {_local(k): v for k, v in root.attrib.items()}.get("style", "").split(";"):
        name, _, value = declaration.partition(":")
        if name.strip().lower() in ("background", "background-color"):
            paint = _paint(value)
    return paint


def _number(value):
    if value is None:
        return None
    value = value.strip()
    if not _NUMBER.match(value):
        return None
    number = float(value.removesuffix("px"))
    return number if abs(number) <= MAX_MAGNITUDE else None


def _check_canvas(root, canvas):
    attributes = {_local(k): v for k, v in root.attrib.items()}
    width, height = _number(attributes.get("width")), _number(attributes.get("height"))
    if width is None or height is None:
        return "svg lacks a numeric width or height"
    if abs(width - canvas[0]) > 0.5 or abs(height - canvas[1]) > 0.5:
        return "svg size differs from the canvas"
    if "viewBox" in attributes:
        box = [_number(v) for v in _POINTS_SPLIT.split(attributes["viewBox"].strip())]
        if len(box) != 4 or None in box or any(abs(a - b) > 0.5 for a, b in zip(box, (0, 0, *canvas), strict=True)):
            return "viewBox differs from 0 0 width height"
    return None


def _presentation(element, inherited):
    """Merge `element`'s paint attributes and its style declarations over the inherited ones."""
    style = {k: v for k, v in inherited.items() if k in _INHERITED}
    style["opacity"] = "1"
    attributes = {_local(k): v for k, v in element.attrib.items()}
    for name in (*_PAINT_PROPERTIES, "visibility", "display"):
        if name in attributes:
            style[name] = attributes[name].strip()
    for declaration in attributes.get("style", "").split(";"):
        name, _, value = declaration.partition(":")
        name = name.strip().lower()
        if name in (*_PAINT_PROPERTIES, "visibility", "display"):
            style[name] = value.strip()
        elif name in _REFUSED_ATTRIBUTES:
            style["refused"] = name
    if inherited.get("display") == "none":
        style["display"] = "none"
    return style


def _walk(element, style, opacity, depth, drawing):
    if depth > MAX_DEPTH:
        return "nesting too deep"
    for child in element:
        if not isinstance(child.tag, str):  # comments and processing instructions
            continue
        if len(drawing.shapes) > MAX_ELEMENTS:
            return None
        tag = _local(child.tag)
        if tag in _SKIPPED_TAGS:
            continue
        if _foreign(child.tag):
            return f"element {tag} outside the SVG namespace"
        attributes = {_local(k): v for k, v in child.attrib.items()}
        refused = _REFUSED_ATTRIBUTES.intersection(attributes)
        if refused:
            return f"unsupported attribute {sorted(refused)[0]}"
        if any("url(" in v for v in attributes.values()):
            return "paint server or url() reference"
        child_style = _presentation(child, style)
        if "refused" in child_style:
            return f"unsupported style property {child_style['refused']}"
        child_opacity = opacity * _unit_interval(child_style.get("opacity"), 1.0)
        if tag == "g":
            error = _walk(child, child_style, child_opacity, depth + 1, drawing)
            if error:
                return error
        elif tag in _SHAPE_TAGS:
            canvas = (drawing.width, drawing.height)
            drawing.shapes.append(_shape(tag, attributes, child_style, child_opacity, len(drawing.shapes), canvas))
        elif tag in _OTHER_DRAWING_TAGS:
            drawing.shapes.append(Shape("other", len(drawing.shapes), None, 0.0, False))
        else:
            return f"unsupported element {tag}"
    return None


def _unit_interval(value, default):
    number = _number(value) if value is not None else None
    if number is None and value is not None and value.strip().endswith("%"):
        number = _number(value.strip()[:-1])
        number = None if number is None else number / 100
    return default if number is None else min(max(number, 0.0), 1.0)


def _paint(value):
    """Return the RGB of a paint value, None for no paint, UNREADABLE_PAINT for one the parser cannot read."""
    value = (value or "").strip().lower()
    if value in ("none", "transparent"):
        return None
    if value in _NAMED_COLOURS:
        return _NAMED_COLOURS[value]
    if re.fullmatch(r"#[0-9a-f]{3}", value):
        return tuple(int(c * 2, 16) for c in value[1:])
    if re.fullmatch(r"#[0-9a-f]{6}", value):
        return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))
    match = re.fullmatch(r"rgba?\(([^)]*)\)", value)
    if match:
        parts = [p.strip() for p in match.group(1).split(",")]
        channels = []
        for part in parts[:3]:
            number = _number(part.removesuffix("%"))
            if number is None:
                return UNREADABLE_PAINT
            channels.append(round(min(max(number * 2.55 if part.endswith("%") else number, 0), 255)))
        if len(parts) in (3, 4) and len(channels) == 3:
            return tuple(channels)
    return UNREADABLE_PAINT


def _shape(tag, attributes, style, opacity, order, canvas):
    hidden = style.get("display") == "none" or style.get("visibility") in ("hidden", "collapse")
    if tag == "line":
        rgb = _paint(style.get("stroke"))
        alpha = opacity * _unit_interval(style.get("stroke-opacity"), 1.0)
        filled = False
    else:
        rgb = _paint(style.get("fill"))
        alpha = opacity * _unit_interval(style.get("fill-opacity"), 1.0)
        filled = rgb is not None
    shape = Shape("other", order, rgb, alpha if rgb is not None else 0.0, filled, hidden=hidden)
    geometry = _geometry(tag, attributes, style, canvas)
    if geometry is None:
        return shape  # malformed geometry draws nothing the verifier can place
    shape.kind, shape.bbox, shape.params = geometry
    stroke = _paint(style.get("stroke"))
    stroke_alpha = opacity * _unit_interval(style.get("stroke-opacity"), 1.0)
    if tag != "line" and stroke is not None and stroke_alpha >= VISIBLE_ALPHA:
        width = _number(style.get("stroke-width"))
        if width is None:
            shape.kind = "other"  # an outline of unknown width: neither its size nor its colour can be read
        elif width > 0:
            _grow(shape, width / 2)
            shape.stroke_rgb, shape.stroke_width = stroke, width
    return shape


def _grow(shape, margin):
    """Widen `shape` by the outer half of its stroke (round joins: a polygon paints `margin` around its edges)."""
    x0, y0, x1, y1 = shape.bbox
    shape.bbox = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    if shape.kind == "circle":
        shape.params = {**shape.params, "rx": shape.params["rx"] + margin, "ry": shape.params["ry"] + margin}
    elif shape.kind in ("triangle", "polygon"):
        shape.params = {**shape.params, "outline": margin}


def _geometry(tag, a, style, canvas):
    def num(name, default=None):
        """An attribute in pixels; a percentage is of the canvas width (x names), height (y names) or, for ``r``,
        its normalized diagonal."""
        if name not in a:
            return default
        value = a[name].strip()
        if value.endswith("%"):
            share = _number(value[:-1])
            reference = canvas[1] if name in ("y", "height", "cy", "ry", "y1", "y2") else canvas[0]
            if name == "r":
                reference = math.hypot(*canvas) / math.sqrt(2)
            return None if share is None else share / 100 * reference
        return _number(value)

    if tag == "rect":
        x, y, w, h = num("x", 0.0), num("y", 0.0), num("width"), num("height")
        if None in (x, y, w, h) or w <= 0 or h <= 0:
            return None
        rx, ry = num("rx"), num("ry")
        rx, ry = (rx if rx is not None else ry) or 0.0, (ry if ry is not None else rx) or 0.0
        rx, ry = min(max(rx, 0.0), w / 2), min(max(ry, 0.0), h / 2)
        return "rect", (x, y, x + w, y + h), {"rx": rx, "ry": ry} if rx > 0 and ry > 0 else {}
    if tag in ("circle", "ellipse"):
        cx, cy = num("cx", 0.0), num("cy", 0.0)
        rx, ry = (num("r"), num("r")) if tag == "circle" else (num("rx"), num("ry"))
        if None in (cx, cy, rx, ry) or rx <= 0 or ry <= 0:
            return None
        return "circle", (cx - rx, cy - ry, cx + rx, cy + ry), {"cx": cx, "cy": cy, "rx": rx, "ry": ry}
    if tag == "line":
        x1, y1, x2, y2 = num("x1", 0.0), num("y1", 0.0), num("x2", 0.0), num("y2", 0.0)
        width = _number(style.get("stroke-width"))
        if None in (x1, y1, x2, y2, width) or width <= 0:
            return None
        bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        return "line", bbox, {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "stroke_width": width}
    values = [_number(v) for v in _POINTS_SPLIT.split(a.get("points", "").strip()) if v]
    if len(values) < 6 or len(values) % 2 or None in values:
        return None
    points = list(zip(values[::2], values[1::2], strict=True))
    if len(points) > 3 and points[-1] == points[0]:
        points.pop()
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    if bbox[2] - bbox[0] <= 0 or bbox[3] - bbox[1] <= 0:
        return None
    if len(points) == 3:
        return "triangle", bbox, {"points": points}
    corners = all(x in (bbox[0], bbox[2]) for x in xs) and all(y in (bbox[1], bbox[3]) for y in ys)
    edges = zip(points, points[1:] + points[:1], strict=True)
    if len(set(points)) == 4 and corners and all(a[0] == b[0] or a[1] == b[1] for a, b in edges):
        return "rect", bbox, {}  # the four corners walked round the box, not crossed as a bow tie
    return "polygon", bbox, {"points": points}


def _point_in_polygon(x, y, points):
    inside = False
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _distance_to_segment(x, y, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq == 0 else min(max(((x - x1) * dx + (y - y1) * dy) / length_sq, 0.0), 1.0)
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
