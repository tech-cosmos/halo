"""Draw a TorNet sample as the two-panel picture the model reads: reflectivity and radial velocity, north up.

Each panel maps the sample's polar grid (azimuth centres evenly from az_lower to az_upper, range centres from
rng_lower to rng_upper, as TorNet's own display does) onto a square window centred on the sample, where TorNet puts
its event, nearest-gate. The window is at most WINDOW_KM wide, so a couplet keeps enough pixels after the model's
image processor shrinks the picture. White
is no echo, grey is outside the scanned sector, purple is range-folded velocity. Text states units and scale only.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL = 512  # pixels per side of each square panel
WINDOW_KM = 80.0
GAP = 16
TITLE_H = 30
BAR_H = 40
OUTSIDE = (225, 225, 225)
NO_ECHO = (255, 255, 255)
FOLDED = (138, 43, 226)

# NWS reflectivity palette: one colour per 5 dBZ from 5 to 75+; below 5 dBZ is no echo
REFL_START, REFL_STEP = 5.0, 5.0
REFL_COLOURS = np.array(
    [
        (4, 233, 231),
        (1, 159, 244),
        (3, 0, 244),
        (2, 253, 2),
        (1, 197, 1),
        (0, 142, 0),
        (253, 248, 2),
        (229, 188, 0),
        (253, 149, 0),
        (253, 0, 0),
        (212, 0, 0),
        (188, 0, 0),
        (248, 0, 253),
        (152, 84, 198),
        (253, 253, 253),
    ],
    dtype=np.uint8,
)
VEL_LIMIT = 40.0  # m/s at the palette's ends; faster speeds take the end colour
VEL_STOPS = [
    (0.0, (180, 255, 180)),
    (0.12, (0, 255, 0)),
    (0.35, (0, 160, 0)),
    (0.48, (47, 90, 47)),
    (0.5, (140, 140, 140)),
    (0.52, (90, 47, 47)),
    (0.65, (160, 0, 0)),
    (0.88, (255, 0, 0)),
    (1.0, (255, 180, 180)),
]


def _velocity_lut(n: int = 256) -> np.ndarray:
    xs = np.linspace(0, 1, n)
    stops, colours = zip(*VEL_STOPS, strict=True)
    return np.stack([np.interp(xs, stops, [c[k] for c in colours]) for k in range(3)], axis=1).round().astype(np.uint8)


VEL_LUT = _velocity_lut()


def _geometry(az_lower: float, az_upper: float, rng_lower: float, rng_upper: float, shape: tuple[int, int]):
    """Gate indices (azimuth, range) under each panel pixel, a mask of pixels inside the sector, and the window's
    width in km."""
    n_az, n_rng = shape
    span = (az_upper - az_lower) % 360.0
    az = np.deg2rad(az_lower + np.linspace(0.0, span, 33))
    rng = np.linspace(rng_lower, rng_upper, 9) / 1e3
    xs, ys = np.outer(np.sin(az), rng), np.outer(np.cos(az), rng)  # sector outline, km east and north of the radar
    mid_az, mid_r = np.deg2rad(az_lower + span / 2), (rng_lower + rng_upper) / 2e3
    cx, cy = mid_r * np.sin(mid_az), mid_r * np.cos(mid_az)
    width = min(WINDOW_KM, 2 * max(np.abs(xs - cx).max(), np.abs(ys - cy).max()))
    step = width / PANEL
    offsets = (np.arange(PANEL) + 0.5) * step - width / 2
    x = cx + offsets[None, :]  # columns run east
    y = cy - offsets[:, None]  # rows run south, so north is up
    r = np.hypot(x, y) * 1e3
    theta = (np.rad2deg(np.arctan2(x, y)) - az_lower) % 360.0
    ia = np.rint(theta / span * (n_az - 1)).astype(int)
    ir = np.rint((r - rng_lower) / (rng_upper - rng_lower) * (n_rng - 1)).astype(int)
    inside = (ia >= 0) & (ia < n_az) & (ir >= 0) & (ir < n_rng) & (theta <= span + 0.5 * span / (n_az - 1))
    return np.clip(ia, 0, n_az - 1), np.clip(ir, 0, n_rng - 1), inside, width


def _reflectivity_rgb(dbz: np.ndarray) -> np.ndarray:
    idx = np.floor((np.nan_to_num(dbz, nan=-1e9) - REFL_START) / REFL_STEP).astype(int)
    rgb = REFL_COLOURS[np.clip(idx, 0, len(REFL_COLOURS) - 1)]
    rgb[idx < 0] = NO_ECHO
    return rgb


def _velocity_rgb(vel: np.ndarray, folded: np.ndarray) -> np.ndarray:
    frac = (np.clip(np.nan_to_num(vel, nan=0.0), -VEL_LIMIT, VEL_LIMIT) + VEL_LIMIT) / (2 * VEL_LIMIT)
    rgb = VEL_LUT[np.rint(frac * (len(VEL_LUT) - 1)).astype(int)]
    rgb[np.isnan(vel)] = NO_ECHO
    rgb[folded] = FOLDED
    return rgb


def _panel(rgb_gates: np.ndarray, ia: np.ndarray, ir: np.ndarray, inside: np.ndarray) -> np.ndarray:
    out = rgb_gates[ia, ir]
    out[~inside] = OUTSIDE
    return out


def _bar(img: Image.Image, font, left: int, top: int, colours: np.ndarray, labels: list[tuple[float, str]]):
    """A colour strip PANEL wide with labels at fractions of its width."""
    strip = np.repeat(colours[None, :, :], 12, axis=0)
    cols = np.linspace(0, len(colours) - 1, PANEL).round().astype(int)
    img.paste(Image.fromarray(np.ascontiguousarray(strip[:, cols])), (left, top))
    draw = ImageDraw.Draw(img)
    for frac, text in labels:
        anchor = "la" if frac == 0 else "ra" if frac == 1 else "ma"
        draw.text((left + frac * (PANEL - 1), top + 14), text, fill=(0, 0, 0), font=font, anchor=anchor)


def render(
    dbz: np.ndarray,
    vel: np.ndarray,
    folded: np.ndarray,
    az_lower: float,
    az_upper: float,
    rng_lower: float,
    rng_upper: float,
) -> Image.Image:
    """The RGB picture of one sample's (120, 240) gate arrays."""
    ia, ir, inside, width = _geometry(az_lower, az_upper, rng_lower, rng_upper, dbz.shape)
    left = _panel(_reflectivity_rgb(dbz), ia, ir, inside)
    right = _panel(_velocity_rgb(vel, folded), ia, ir, inside)
    img = Image.new("RGB", (2 * PANEL + GAP, TITLE_H + PANEL + BAR_H), (255, 255, 255))
    img.paste(Image.fromarray(left), (0, TITLE_H))
    img.paste(Image.fromarray(right), (PANEL + GAP, TITLE_H))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=16)
    draw.text(
        (PANEL // 2, 6), f"Reflectivity, dBZ ({width:.0f} km across, north up)", fill=(0, 0, 0), font=font, anchor="ma"
    )
    draw.text(
        (PANEL + GAP + PANEL // 2, 6),
        "Radial velocity, m/s (green toward radar, red away)",
        fill=(0, 0, 0),
        font=font,
        anchor="ma",
    )
    top = TITLE_H + PANEL + 4
    refl_labels = [
        (k / (len(REFL_COLOURS) - 1), f"{REFL_START + k * REFL_STEP:.0f}") for k in range(0, len(REFL_COLOURS), 2)
    ]
    _bar(img, font, 0, top, REFL_COLOURS, refl_labels)
    _bar(
        img,
        font,
        PANEL + GAP,
        top,
        VEL_LUT,
        [(0.0, f"-{VEL_LIMIT:.0f}"), (0.25, "-20"), (0.5, "0"), (0.75, "20"), (1.0, f"+{VEL_LIMIT:.0f}")],
    )
    return img


def render_sample(sample) -> Image.Image:
    """The picture of a `tornet.Sample`."""
    return render(
        sample.dbz, sample.vel, sample.folded, sample.az_lower, sample.az_upper, sample.rng_lower, sample.rng_upper
    )
