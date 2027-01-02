"""Zero-dependency 24-bit ANSI/ASCII Studio TUI engine for the Obscuro Studio BurgQ CLI.

Provides:
- Official pixel-accurate **BurgQ** bug icon and framed wordmark banner (Unicode half-blocks & 7-bit ASCII).
- Six harmonized color schemes (`nebula`, `republic`, `cryo`, `amber_lab`, `phosphor`, `plasma`).
- Multiple banner styles: `burgq` (default official icon + wordmark), `icon`, `wordmark`, `gemini`, `network`, `both`.
- Matched Unicode and pure 7-bit ASCII icons & box borders (`--ascii` + `--no-color`).
- Layout primitives: framed panels, aligned tables, signed expectation bars, sparklines,
  and color-coded multi-wire quantum circuit diagrams rendered directly from BHIR JSON.
- Framed interactive Studio prompt with live cursor, placeholder hint,
  command history, Tab completion, and `Ctrl+T` theme cycling on TTY terminals.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from burgq.brand import (
    BURGQ_BANNER_ASCII,
    BURGQ_BANNER_UNICODE,
    BURGQ_ICON_ASCII,
    BURGQ_ICON_MINI_ASCII,
    BURGQ_ICON_MINI_UNICODE,
    BURGQ_ICON_UNICODE,
    BURGQ_WORDMARK_ASCII,
    BURGQ_WORDMARK_UNICODE,
    PUBLISHER,
)
from burgq.compiler import compile_circuit

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RGB = tuple[int, int, int]

_VT_ENABLED = False


def enable_windows_ansi() -> None:
    """Enable Virtual Terminal Processing on Windows consoles and prefer UTF-8 stdout."""
    global _VT_ENABLED
    if _VT_ENABLED:
        return
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            enable_vt = 0x0004
            for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
                handle = kernel32.GetStdHandle(handle_id)
                if handle and handle != -1:
                    mode = ctypes.c_uint32()
                    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                        kernel32.SetConsoleMode(handle, mode.value | enable_vt)
        except Exception:
            pass
    _VT_ENABLED = True


def supports_unicode() -> bool:
    """Return True if the active stdout encoding can represent box-drawing & block glyphs."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "╭─╮│╰╯█▓▒░·❯◈⏣⊞∇⛁✔▲✖⚡◐⚿•▁▂▃▄▅▆▇".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def supports_color(no_color: bool = False) -> bool:
    """Return True if ANSI 24-bit color escapes should be emitted."""
    if no_color:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return True


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def visible_len(text: str) -> int:
    return len(strip_ansi(text))


def pad_right(text: str, width: int) -> str:
    pad = max(0, width - visible_len(text))
    return text + (" " * pad)


def truncate_visible(text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if visible_len(text) <= max_width:
        return text
    raw = strip_ansi(text)
    if max_width <= 3:
        return raw[:max_width]
    return raw[: max_width - 3] + "..."


def term_width(default: int = 96, max_width: int = 112) -> int:
    try:
        cols = shutil.get_terminal_size((default, 30)).columns
    except Exception:
        cols = default
    return max(60, min(cols, max_width))


def fg(rgb: RGB, text: str, enabled: bool = True) -> str:
    if not enabled or not text:
        return text
    r, g, b = rgb
    return f"\x1b[38;2;{r};{g};{b}m{text}\x1b[0m"


def bold(text: str, enabled: bool = True) -> str:
    if not enabled or not text:
        return text
    return f"\x1b[1m{text}\x1b[0m"


def dim(text: str, enabled: bool = True) -> str:
    if not enabled or not text:
        return text
    return f"\x1b[2m{text}\x1b[0m"


def fg_bold(rgb: RGB, text: str, enabled: bool = True) -> str:
    if not enabled or not text:
        return text
    r, g, b = rgb
    return f"\x1b[1;38;2;{r};{g};{b}m{text}\x1b[0m"


def lerp_rgb(c1: RGB, c2: RGB, t: float) -> RGB:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def lerp_gradient(stops: Sequence[RGB], t: float) -> RGB:
    if not stops:
        return (255, 255, 255)
    if len(stops) == 1:
        return stops[0]
    t = max(0.0, min(1.0, t))
    scaled = t * (len(stops) - 1)
    idx = min(int(scaled), len(stops) - 2)
    return lerp_rgb(stops[idx], stops[idx + 1], scaled - idx)


def gradient_text(text: str, stops: Sequence[RGB], enabled: bool = True, is_bold: bool = False) -> str:
    if not enabled or not text:
        return text
    n = max(1, len(text) - 1)
    parts: list[str] = []
    prefix = "\x1b[1;" if is_bold else "\x1b["
    for i, ch in enumerate(text):
        if ch == " ":
            parts.append(" ")
            continue
        r, g, b = lerp_gradient(stops, i / n)
        parts.append(f"{prefix}38;2;{r};{g};{b}m{ch}")
    parts.append("\x1b[0m")
    return "".join(parts)


@dataclass(frozen=True)
class Theme:
    name: str
    label: str
    description: str
    default_art: str
    gradient_stops: tuple[RGB, ...]
    shadow_rgb: RGB
    primary_rgb: RGB
    secondary_rgb: RGB
    accent_rgb: RGB
    success_rgb: RGB
    warning_rgb: RGB
    error_rgb: RGB
    muted_rgb: RGB
    border_rgb: RGB


THEMES: dict[str, Theme] = {
    "nebula": Theme(
        name="nebula",
        label="Nebula",
        description="Gemini-inspired electric blue -> indigo -> violet -> coral",
        default_art="burgq",
        gradient_stops=((76, 166, 255), (108, 134, 245), (168, 114, 232), (229, 115, 146)),
        shadow_rgb=(46, 42, 74),
        primary_rgb=(108, 156, 255),
        secondary_rgb=(176, 128, 242),
        accent_rgb=(234, 122, 150),
        success_rgb=(74, 222, 128),
        warning_rgb=(251, 191, 36),
        error_rgb=(248, 113, 113),
        muted_rgb=(128, 138, 160),
        border_rgb=(72, 84, 118),
    ),
    "republic": Theme(
        name="republic",
        label="Republic",
        description="Official Obscuro Studio monochrome white, silver & halftone charcoal",
        default_art="burgq",
        gradient_stops=((255, 255, 255), (220, 224, 232), (168, 174, 186), (112, 118, 130)),
        shadow_rgb=(54, 58, 66),
        primary_rgb=(245, 247, 250),
        secondary_rgb=(194, 200, 210),
        accent_rgb=(255, 255, 255),
        success_rgb=(220, 255, 230),
        warning_rgb=(245, 230, 175),
        error_rgb=(255, 160, 160),
        muted_rgb=(120, 126, 138),
        border_rgb=(110, 116, 128),
    ),
    "cryo": Theme(
        name="cryo",
        label="Cryo",
        description="Dilution-fridge cyan -> ice teal -> deep sapphire",
        default_art="burgq",
        gradient_stops=((103, 232, 249), (45, 212, 191), (56, 189, 248), (59, 130, 246)),
        shadow_rgb=(22, 54, 72),
        primary_rgb=(56, 189, 248),
        secondary_rgb=(45, 212, 191),
        accent_rgb=(165, 243, 252),
        success_rgb=(52, 211, 153),
        warning_rgb=(250, 204, 21),
        error_rgb=(251, 113, 133),
        muted_rgb=(112, 142, 158),
        border_rgb=(48, 102, 126),
    ),
    "amber_lab": Theme(
        name="amber_lab",
        label="Amber Lab",
        description="Warm phosphor lab gold -> amber -> vermilion",
        default_art="burgq",
        gradient_stops=((253, 224, 71), (251, 191, 36), (249, 115, 22), (239, 68, 68)),
        shadow_rgb=(74, 42, 22),
        primary_rgb=(251, 191, 36),
        secondary_rgb=(249, 115, 22),
        accent_rgb=(254, 240, 138),
        success_rgb=(134, 239, 172),
        warning_rgb=(253, 186, 116),
        error_rgb=(248, 113, 113),
        muted_rgb=(156, 134, 112),
        border_rgb=(128, 86, 42),
    ),
    "phosphor": Theme(
        name="phosphor",
        label="Phosphor",
        description="Retro CRT neon mint -> emerald -> jade teal",
        default_art="burgq",
        gradient_stops=((187, 247, 208), (74, 222, 128), (16, 185, 129), (20, 184, 166)),
        shadow_rgb=(20, 62, 46),
        primary_rgb=(74, 222, 128),
        secondary_rgb=(45, 212, 191),
        accent_rgb=(187, 247, 208),
        success_rgb=(134, 239, 172),
        warning_rgb=(250, 204, 21),
        error_rgb=(251, 113, 133),
        muted_rgb=(98, 142, 118),
        border_rgb=(42, 112, 82),
    ),
    "plasma": Theme(
        name="plasma",
        label="Plasma",
        description="Ion-trap laser rose -> fuchsia -> ultraviolet -> cyan",
        default_art="burgq",
        gradient_stops=((251, 113, 133), (232, 121, 249), (167, 139, 250), (56, 189, 248)),
        shadow_rgb=(64, 30, 68),
        primary_rgb=(232, 121, 249),
        secondary_rgb=(167, 139, 250),
        accent_rgb=(56, 189, 248),
        success_rgb=(74, 222, 128),
        warning_rgb=(251, 191, 36),
        error_rgb=(251, 113, 133),
        muted_rgb=(144, 124, 158),
        border_rgb=(106, 66, 122),
    ),
}

THEME_ORDER = list(THEMES.keys())


def get_theme(name: str | None = None) -> Theme:
    key = (name or os.environ.get("BURG_Q_THEME") or "nebula").strip().lower()
    if key not in THEMES:
        raise ValueError(f"Unknown theme '{key}'. Choose from: {', '.join(THEME_ORDER)}")
    return THEMES[key]


def next_theme(name: str) -> Theme:
    idx = THEME_ORDER.index(name) if name in THEME_ORDER else -1
    return THEMES[THEME_ORDER[(idx + 1) % len(THEME_ORDER)]]


@dataclass(frozen=True)
class Icons:
    prompt: str
    quantum: str
    circuit: str
    backend: str
    memory: str
    grad: str
    ok: str
    warn: str
    err: str
    spark: str
    theme: str
    lock: str
    bullet: str
    arrow: str
    badge: str
    wire: str
    ctrl: str
    targ: str
    swap: str
    meas: str


_UNICODE_ICONS = Icons(
    prompt="❯",
    quantum="◈",
    circuit="⊞",
    backend="⏣",
    memory="⛁",
    grad="∇",
    ok="✔",
    warn="▲",
    err="✖",
    spark="⚡",
    theme="◐",
    lock="⚿",
    bullet="•",
    arrow="→",
    badge="◈ × Obscuro Studio",
    wire="─",
    ctrl="●",
    targ="⊕",
    swap="×",
    meas="⟨M⟩",
)

_ASCII_ICONS = Icons(
    prompt=">",
    quantum="<Q>",
    circuit="[#]",
    backend="(o)",
    memory="[M]",
    grad="d/dx",
    ok="[OK]",
    warn="[!]",
    err="[X]",
    spark="[*]",
    theme="(@)",
    lock="[+]",
    bullet="*",
    arrow="->",
    badge="[B] x Obscuro Studio",
    wire="-",
    ctrl="*",
    targ="+",
    swap="x",
    meas="<M>",
)


def get_icons(ascii_only: bool = False) -> Icons:
    return _ASCII_ICONS if ascii_only else _UNICODE_ICONS


@dataclass(frozen=True)
class Borders:
    tl: str
    tr: str
    bl: str
    br: str
    h: str
    v: str
    ml: str
    mr: str


_UNICODE_BORDERS = Borders("╭", "╮", "╰", "╯", "─", "│", "├", "┤")
_ASCII_BORDERS = Borders("+", "+", "+", "+", "-", "|", "+", "+")


def get_borders(ascii_only: bool = False) -> Borders:
    return _ASCII_BORDERS if ascii_only else _UNICODE_BORDERS


# ---------------------------------------------------------------------------
# Bitmap Fonts: 6-row bold block font (Reference 1) & 5-row crisp pixel font
# ---------------------------------------------------------------------------

_BLOCK_GLYPHS: dict[str, tuple[str, ...]] = {
    ">": (
        "##....",
        "..##..",
        "....##",
        "..##..",
        "##....",
        "......",
    ),
    " ": (
        "...",
        "...",
        "...",
        "...",
        "...",
        "...",
    ),
    "B": (
        "######.",
        "##...##",
        "######.",
        "##...##",
        "######.",
        ".......",
    ),
    "U": (
        "##...##",
        "##...##",
        "##...##",
        "##...##",
        ".#####.",
        ".......",
    ),
    "R": (
        "######.",
        "##...##",
        "######.",
        "##..##.",
        "##...##",
        ".......",
    ),
    "G": (
        ".######",
        "##.....",
        "##..###",
        "##...##",
        ".#####.",
        ".......",
    ),
    "Q": (
        ".#####.",
        "##...##",
        "##.#.##",
        "##..##.",
        ".####.#",
        ".......",
    ),
}

_PIXEL_GLYPHS: dict[str, tuple[str, ...]] = {
    "H": ("#...#", "#...#", "#####", "#...#", "#...#"),
    "Y": ("#...#", ".#.#.", "..#..", "..#..", "..#.."),
    "B": ("####.", "#...#", "####.", "#...#", "####."),
    "R": ("####.", "#...#", "####.", "#..#.", "#...#"),
    "I": ("#####", "..#..", "..#..", "..#..", "#####"),
    "D": ("####.", "#...#", "#...#", "#...#", "####."),
    "Q": (".###.", "#...#", "#.#.#", "#..#.", ".##.#"),
    "U": ("#...#", "#...#", "#...#", "#...#", ".###."),
    "A": (".###.", "#...#", "#####", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#"),
    "T": ("#####", "..#..", "..#..", "..#..", "..#.."),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#"),
    "S": (".####", "#....", ".###.", "....#", "####."),
    "E": ("#####", "#....", "####.", "#....", "#####"),
}


def render_bloch_dither(
    cols: int = 36,
    rows: int = 14,
    *,
    ascii_only: bool = False,
    phase: float = 0.65,
) -> list[str]:
    """Procedurally generate a halftone-dithered Bloch sphere + quantum interference ripples."""
    ramp = " .:-=+*#%@" if ascii_only else " ·░▒▓█"
    # Bayer 2x2 ordered dither matrix keeps crisp Image-2 pixel texture
    bayer = ((0.0, 0.5), (0.75, 0.25))
    lines: list[str] = []
    max_lvl = len(ramp) - 1
    for r in range(rows):
        row_chars: list[str] = []
        ny = (r / max(1, rows - 1)) * 2.0 - 1.0
        for c in range(cols):
            nx = (c / max(1, cols - 1)) * 2.0 - 1.0
            # Correct for ~2:1 terminal character aspect ratio
            px = nx * 1.15
            py = ny * 1.05
            dist2 = px * px + py * py
            if dist2 <= 0.78:
                dist = math.sqrt(dist2)
                nz = math.sqrt(max(0.0, 0.78 - dist2))
                # Directional studio key light
                lum = max(0.0, 0.58 * (-px * 0.62 - py * 0.52 + nz * 0.88))
                # Bloch equator & meridian rings
                equator = abs(py + 0.14 * px)
                meridian = abs(px * 0.88 - nz * 0.35)
                if equator < 0.055 or meridian < 0.048:
                    lum = max(lum, 0.92)
                # Subtle quantum phase interference contour
                ripple = 0.18 * math.cos(10.0 * dist - phase)
                lum += ripple
                # Tilted state vector axis (|psi>)
                if abs(px - 0.52 * (-py)) < 0.042 and py < 0.12 and dist > 0.08:
                    lum = 1.0
            else:
                dist = math.sqrt(dist2)
                # Outer orbital interference waves fading smoothly into space
                wave = 0.5 + 0.5 * math.cos(11.5 * dist - phase)
                halo = math.exp(-3.1 * max(0.0, dist - 0.88))
                lum = wave * halo * 0.58
                # Sparse starfield stipple
                if ((r * 37 + c * 73) % 97 == 0) and dist > 1.0:
                    lum = max(lum, 0.42)
            lum = max(0.0, min(1.0, lum))
            dith = (bayer[r % 2][c % 2] - 0.375) * 0.16
            idx = int(round(max(0.0, min(1.0, lum + dith)) * max_lvl))
            row_chars.append(ramp[idx])
        lines.append("".join(row_chars))
    return lines


def render_gemini_banner(
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
    width: int | None = None,
) -> str:
    """Render Reference-1 style 3D extruded block-pixel `> BURG Q` banner with RGB gradient."""
    text = "> BURG Q"
    glyph_rows = 6
    # Build raw mask
    raw_rows: list[str] = []
    for r in range(glyph_rows):
        raw_rows.append(" ".join(_BLOCK_GLYPHS[ch][r] for ch in text))

    h = glyph_rows + 1
    w = max(len(row) for row in raw_rows) + 1
    # 0 = empty, 1 = foreground block, 2 = 3D drop-shadow block
    grid = [[0 for _ in range(w)] for _ in range(h)]
    for r, row in enumerate(raw_rows):
        for c, ch in enumerate(row):
            if ch == "#":
                grid[r][c] = 1
                if r + 1 < h and c + 1 < w and grid[r + 1][c + 1] == 0:
                    grid[r + 1][c + 1] = 2

    fg_ch = "#" if ascii_only else "█"
    sh_ch = "." if ascii_only else "█"

    art_lines: list[str] = []
    denom = max(1, w - 1)
    for r in range(h):
        parts: list[str] = []
        for c in range(w):
            cell = grid[r][c]
            if cell == 1:
                rgb = lerp_gradient(theme.gradient_stops, c / denom)
                parts.append(fg(rgb, fg_ch, color))
            elif cell == 2:
                parts.append(fg(theme.shadow_rgb, sh_ch, color))
            else:
                parts.append(" ")
        art_lines.append("".join(parts))

    total_w = width or term_width()
    if total_w >= w + 26:
        sphere = render_bloch_dither(cols=20, rows=h, ascii_only=ascii_only, phase=0.8)
        merged: list[str] = []
        for r in range(h):
            s_col = fg(
                lerp_gradient(theme.gradient_stops, 1.0 - (r / max(1, h - 1)) * 0.6),
                sphere[r],
                color,
            )
            merged.append(f"{art_lines[r]}    {s_col}")
        return "\n".join(merged)
    return "\n".join(art_lines)


def _render_pixel_word(word: str, ascii_only: bool) -> list[str]:
    ch_on = "#" if ascii_only else "█"
    rows: list[str] = []
    for r in range(5):
        segs = [_PIXEL_GLYPHS[c][r].replace("#", ch_on).replace(".", " ") for c in word]
        rows.append(" ".join(segs))
    return rows


def render_network_states_banner(
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
) -> str:
    """Render Reference-2 style stark editorial pixel headline + halftone Bloch interference sphere."""
    icons = get_icons(ascii_only)
    left: list[str] = [
        fg_bold(theme.primary_rgb, icons.badge, color),
        "",
    ]
    for word_idx, word in enumerate(("HYBRID", "QUANTUM", "STATES")):
        word_rows = _render_pixel_word(word, ascii_only=ascii_only)
        stop = lerp_gradient(theme.gradient_stops, word_idx / 2.0)
        for wr in word_rows:
            left.append(fg_bold(stop, wr, color))
        if word_idx < 2:
            left.append("")
    left.append("")
    left.append(fg(theme.muted_rgb, f"{PUBLISHER} // BurgQ Lab", color))
    left.append(fg(theme.muted_rgb, f"Python {icons.bullet} Rust {icons.bullet} Q#", color))
    try:
        from burgq import __version__ as _bq_ver
    except Exception:
        _bq_ver = "3.1.0"
    left.append(fg(theme.secondary_rgb, f"v{_bq_ver} // 13 crates", color))

    left_w = max(visible_len(line) for line in left)
    sphere_rows = len(left)
    sphere = render_bloch_dither(cols=36, rows=sphere_rows, ascii_only=ascii_only, phase=1.1)

    combined: list[str] = []
    for idx, l_line in enumerate(left):
        s_rgb = lerp_gradient(theme.gradient_stops, 0.15 + 0.75 * (idx / max(1, sphere_rows - 1)))
        combined.append(f"{pad_right(l_line, left_w)}    {fg(s_rgb, sphere[idx], color)}")
    return "\n".join(combined)


def _colorize_art_lines(
    art: Sequence[str],
    theme: Theme,
    *,
    color: bool = True,
    vertical: bool = False,
) -> list[str]:
    if not color:
        return list(art)
    max_w = max((len(ln) for ln in art), default=1)
    n_rows = max(1, len(art) - 1)
    out: list[str] = []
    for r, ln in enumerate(art):
        if vertical:
            out.append(fg(lerp_gradient(theme.gradient_stops, r / n_rows), ln, True))
        else:
            parts: list[str] = []
            denom = max(1, max_w - 1)
            for c, ch in enumerate(ln):
                if ch == " ":
                    parts.append(" ")
                else:
                    parts.append(fg(lerp_gradient(theme.gradient_stops, c / denom), ch, True))
            out.append("".join(parts))
    return out


def render_burgq_icon(
    theme: Theme,
    *,
    mini: bool = False,
    ascii_only: bool = False,
    color: bool = True,
) -> str:
    """Render the official Obscuro Studio pixel-art BurgQ bug icon."""
    if mini:
        art = BURGQ_ICON_MINI_ASCII if ascii_only else BURGQ_ICON_MINI_UNICODE
    else:
        art = BURGQ_ICON_ASCII if ascii_only else BURGQ_ICON_UNICODE
    return "\n".join(_colorize_art_lines(art, theme, color=color, vertical=True))


def render_burgq_wordmark(
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
) -> str:
    """Render the official framed `BurgQ` wordmark nameplate."""
    art = BURGQ_WORDMARK_ASCII if ascii_only else BURGQ_WORDMARK_UNICODE
    return "\n".join(_colorize_art_lines(art, theme, color=color, vertical=False))


def attach_mini_icon(
    lines: Sequence[str],
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
) -> list[str]:
    """Place the compact pixel-art BurgQ bug icon to the left of text lines."""
    raw_icon = BURGQ_ICON_MINI_ASCII if ascii_only else BURGQ_ICON_MINI_UNICODE
    icon_w = max((len(ln) for ln in raw_icon), default=14)
    colored_icon = _colorize_art_lines(raw_icon, theme, color=color, vertical=True)
    total = max(len(colored_icon), len(lines))
    merged: list[str] = []
    for i in range(total):
        left = colored_icon[i] if i < len(colored_icon) else ""
        right = lines[i] if i < len(lines) else ""
        merged.append(f"{pad_right(left, icon_w)}   {right}" if right else pad_right(left, icon_w))
    return merged


def render_burgq_banner(
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
) -> str:
    """Render the official Obscuro Studio BurgQ bug icon + framed wordmark banner."""
    icons = get_icons(ascii_only)
    art = BURGQ_BANNER_ASCII if ascii_only else BURGQ_BANNER_UNICODE
    colored = _colorize_art_lines(art, theme, color=color, vertical=True)
    try:
        from burgq import __version__ as _bq_ver
    except Exception:
        _bq_ver = "3.1.0"
    tag = (
        f"{PUBLISHER}  {icons.bullet}  Python  {icons.bullet}  Rust (13 crates)  "
        f"{icons.bullet}  Q#  {icons.bullet}  v{_bq_ver}"
    )
    pad = max(0, (72 - len(tag)) // 2)
    colored.append("")
    colored.append((" " * pad) + fg(theme.muted_rgb, tag, color))
    return "\n".join(colored)


def render_banner(
    theme: Theme,
    *,
    art: str = "auto",
    ascii_only: bool = False,
    color: bool = True,
) -> str:
    mode = theme.default_art if art == "auto" else art
    if mode == "burgq":
        return render_burgq_banner(theme, ascii_only=ascii_only, color=color)
    if mode == "icon":
        return render_burgq_icon(theme, mini=False, ascii_only=ascii_only, color=color)
    if mode == "wordmark":
        return render_burgq_wordmark(theme, ascii_only=ascii_only, color=color)
    if mode == "network":
        return render_network_states_banner(theme, ascii_only=ascii_only, color=color)
    if mode == "gemini":
        return render_gemini_banner(theme, ascii_only=ascii_only, color=color)
    if mode == "both":
        b1 = render_burgq_banner(theme, ascii_only=ascii_only, color=color)
        b2 = render_network_states_banner(theme, ascii_only=ascii_only, color=color)
        return f"{b1}\n\n{b2}"
    return render_burgq_banner(theme, ascii_only=ascii_only, color=color)


def theme_swatch(theme: Theme, *, ascii_only: bool = False, color: bool = True, width: int = 24) -> str:
    ch = "#" if ascii_only else "█"
    if not color:
        return ch * width
    n = max(1, width - 1)
    parts = []
    for i in range(width):
        r, g, b = lerp_gradient(theme.gradient_stops, i / n)
        parts.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
    parts.append("\x1b[0m")
    return "".join(parts)


def render_panel(
    title: str,
    lines: Sequence[str],
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
    min_width: int = 60,
) -> str:
    b = get_borders(ascii_only)
    content_w = max(visible_len(line) for line in lines) if lines else 0
    title_str = f" {title} " if title else ""
    inner_w = max(min_width - 4, content_w, visible_len(title_str) + 4)

    if title_str:
        dash_rem = max(1, inner_w - visible_len(title_str))
        top = (
            fg(theme.border_rgb, f"{b.tl}{b.h}", color)
            + gradient_text(title_str, theme.gradient_stops, color, is_bold=True)
            + fg(theme.border_rgb, f"{b.h * (dash_rem + 1)}{b.tr}", color)
        )
    else:
        top = fg(theme.border_rgb, f"{b.tl}{b.h * (inner_w + 2)}{b.tr}", color)

    body = [
        fg(theme.border_rgb, f"{b.v} ", color)
        + pad_right(line, inner_w)
        + fg(theme.border_rgb, f" {b.v}", color)
        for line in lines
    ]
    bot = fg(theme.border_rgb, f"{b.bl}{b.h * (inner_w + 2)}{b.br}", color)
    return "\n".join([top, *body, bot])


def render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
) -> list[str]:
    b = get_borders(ascii_only)
    clean_headers = [str(h).replace("\r", " ").replace("\n", " ") for h in headers]
    clean_rows = [[str(cell).replace("\r", " ").replace("\n", " ") for cell in row] for row in rows]
    widths = [visible_len(h) for h in clean_headers]
    for row in clean_rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], visible_len(cell))
    hdr = "  ".join(fg_bold(theme.primary_rgb, pad_right(h, widths[i]), color) for i, h in enumerate(clean_headers))
    sep = fg(theme.border_rgb, "  ".join(b.h * w for w in widths), color)
    out = [hdr, sep]
    for row in clean_rows:
        out.append("  ".join(pad_right(cell, widths[i]) for i, cell in enumerate(row[: len(widths)])))
    return out


def render_sparkline(values: Sequence[float], *, ascii_only: bool = False) -> str:
    if not values:
        return ""
    glyphs = "_.-~*#@" if ascii_only else "▁▂▃▄▅▆▇█"
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return "?" * len(values)
    lo = min(finite)
    hi = max(finite)
    span = hi - lo
    mid_g = glyphs[len(glyphs) // 2]
    out = []
    for raw_v in values:
        v = float(raw_v)
        if not math.isfinite(v):
            out.append("?")
        elif span < 1e-12:
            out.append(mid_g)
        else:
            idx = int(round(((v - lo) / span) * (len(glyphs) - 1)))
            out.append(glyphs[max(0, min(len(glyphs) - 1, idx))])
    return "".join(out)


def render_expval_bars(
    labels: Sequence[str],
    values: Sequence[float],
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
    half_width: int = 12,
) -> list[str]:
    fill_ch = "#" if ascii_only else "█"
    empty_ch = "." if ascii_only else "·"
    axis_ch = "|" if ascii_only else "│"
    lbl_w = max((len(lbl) for lbl in labels), default=4)
    lines: list[str] = []
    for lbl, val in zip(labels, values):
        fv = float(val)
        if not math.isfinite(fv):
            bar = f"[{empty_ch * half_width}{fg(theme.border_rgb, axis_ch, color)}{empty_ch * half_width}]"
            lines.append(f"{lbl:<{lbl_w}}  {bar}  {fg_bold(theme.error_rgb, str(fv), color)}")
            continue
        v = max(-1.0, min(1.0, fv))
        mag = int(round(abs(v) * half_width))
        if v < 0:
            left_bar = empty_ch * (half_width - mag) + fg(theme.accent_rgb, fill_ch * mag, color)
            right_bar = empty_ch * half_width
        else:
            left_bar = empty_ch * half_width
            right_bar = fg(theme.primary_rgb, fill_ch * mag, color) + empty_ch * (half_width - mag)
        bar = f"[{left_bar}{fg(theme.border_rgb, axis_ch, color)}{right_bar}]"
        val_rgb = theme.success_rgb if v >= 0.0 else theme.accent_rgb
        lines.append(f"{lbl:<{lbl_w}}  {bar}  {fg_bold(val_rgb, f'{v:+.4f}', color)}")
    return lines


def _format_gate_param(param: Any) -> tuple[str, str]:
    """Return `(short_label, role)` where role is 'input', 'weight', 'const', or 'fixed'."""
    if param is None:
        return "", "fixed"
    if isinstance(param, dict):
        if "Input" in param:
            return f"x{param['Input']['index']}", "input"
        if "Weight" in param:
            return f"w{param['Weight']['index']}", "weight"
        if "Constant" in param:
            return f"{float(param['Constant']):.2f}", "const"
        if "Fixed" in param:
            return f"{float(param['Fixed']):.2f}", "const"
    if isinstance(param, (int, float)):
        return f"{float(param):.2f}", "const"
    return "", "fixed"


def render_circuit_ascii(
    spec: Any,
    theme: Theme,
    *,
    ascii_only: bool = False,
    color: bool = True,
    max_cols: int = 84,
) -> list[str]:
    """Render a color-coded multi-wire ASCII/Unicode quantum circuit diagram from BHIR JSON."""
    icons = get_icons(ascii_only)
    art = compile_circuit(spec, optimize=False)
    bhir = json.loads(art.bhir_json)
    circ = bhir["circuits"][0]
    n_q = int(circ["num_qubits"])
    gates: list[dict[str, Any]] = circ["gates"]
    obs_dicts = spec.observables_as_dicts()

    wire_ch = icons.wire
    rows: list[str] = [f"q{q} |0> {wire_ch}" for q in range(n_q)]
    col_lens = [visible_len(r) for r in rows]

    # Simple greedy column packing across non-overlapping qubit spans
    obs_suffix = []
    for q in range(n_q):
        names = [o["name"] for o in obs_dicts if any(int(op[0]) == q for t in o["terms"] for op in t["ops"])]
        tag = f"<{names[0]}>" if names else icons.meas
        obs_suffix.append(f"{wire_ch} {fg(theme.accent_rgb, tag, color)}")

    truncated = False
    for gate in gates:
        kind = str(gate["kind"])
        qs = [int(q) for q in gate["qubits"]]
        p_lbl, role = _format_gate_param(gate.get("param"))
        lo, hi = min(qs), max(qs)
        cur_col = max(col_lens[lo : hi + 1])
        if cur_col > max_cols:
            truncated = True
            break

        # Build column token per qubit in [lo..hi]
        if len(qs) == 1:
            q = qs[0]
            txt = f"{kind}({p_lbl})" if p_lbl else kind
            cell_raw = f"[{txt}]"
            cell_w = len(cell_raw)
            role_rgb = (
                theme.primary_rgb if role == "input" else theme.secondary_rgb if role == "weight" else theme.muted_rgb
            )
            token = fg(role_rgb, cell_raw, color)
            pad = cur_col - col_lens[q]
            rows[q] += (wire_ch * pad) + token + wire_ch
            col_lens[q] = cur_col + cell_w + 1
        else:
            q_ctrl, q_targ = qs[0], qs[1]
            if kind in ("CNOT", "CX"):
                cell_w = 1
                lbls = {q_ctrl: fg_bold(theme.accent_rgb, icons.ctrl, color), q_targ: fg_bold(theme.accent_rgb, icons.targ, color)}
            elif kind == "CZ":
                cell_w = 1
                lbls = {q_ctrl: fg_bold(theme.accent_rgb, icons.ctrl, color), q_targ: fg_bold(theme.accent_rgb, icons.ctrl, color)}
            elif kind == "SWAP":
                cell_w = 1
                lbls = {q_ctrl: fg_bold(theme.accent_rgb, icons.swap, color), q_targ: fg_bold(theme.accent_rgb, icons.swap, color)}
            elif kind.startswith("CR"):
                inner = f"[{kind}({p_lbl})]" if p_lbl else f"[{kind}]"
                cell_w = len(inner)
                c_pad = (cell_w - 1) // 2
                c_str = wire_ch * c_pad + fg_bold(theme.accent_rgb, icons.ctrl, color) + wire_ch * (cell_w - 1 - c_pad)
                lbls = {q_ctrl: c_str, q_targ: fg(theme.secondary_rgb, inner, color)}
            else:
                inner = f"[{kind}({p_lbl})]" if p_lbl else f"[{kind}]"
                cell_w = len(inner)
                lbls = {q_ctrl: fg(theme.secondary_rgb, inner, color), q_targ: fg(theme.secondary_rgb, inner, color)}

            vert_ch = "|" if ascii_only else "│"
            for q in range(lo, hi + 1):
                pad = cur_col - col_lens[q]
                if q in lbls:
                    tok = lbls[q]
                else:
                    c_pad = (cell_w - 1) // 2
                    tok = wire_ch * c_pad + fg(theme.border_rgb, vert_ch, color) + wire_ch * (cell_w - 1 - c_pad)
                rows[q] += (wire_ch * pad) + tok + wire_ch
                col_lens[q] = cur_col + cell_w + 1

    end_col = max(col_lens)
    out: list[str] = []
    for q in range(n_q):
        pad = end_col - col_lens[q]
        out.append(rows[q] + (wire_ch * pad) + obs_suffix[q])
    if truncated:
        out.append(fg(theme.muted_rgb, f"... truncated at {max_cols} cols ({len(gates)} total gates)", color))
    legend = (
        f"{fg(theme.primary_rgb, '[input]', color)}  "
        f"{fg(theme.secondary_rgb, '[weight]', color)}  "
        f"{fg(theme.accent_rgb, f'{icons.ctrl}/{icons.targ} entangler', color)}  "
        f"{fg(theme.accent_rgb, '<obs> measure', color)}"
    )
    out.append("")
    out.append(legend)
    return out


# ---------------------------------------------------------------------------
# Interactive Session State & Gemini-Style Framed Prompt Box
# ---------------------------------------------------------------------------


@dataclass
class StudioSession:
    theme_name: str = "nebula"
    art: str = "auto"
    ascii_only: bool = False
    color: bool = True
    backend: str = "rust_simulator"
    circuit: str = "variational"
    qubits: int = 4
    layers: int = 1
    gradient: str = "auto"
    shots: int | None = None
    history: list[str] | None = None

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []

    @property
    def theme(self) -> Theme:
        return get_theme(self.theme_name)

    @property
    def icons(self) -> Icons:
        return get_icons(self.ascii_only)


SLASH_COMMANDS = (
    "/help",
    "/theme",
    "/art",
    "/icon",
    "/ascii",
    "/use",
    "/circuit",
    "/simulate",
    "/verify-gradients",
    "/compile",
    "/qir",
    "/train",
    "/doctor",
    "/dist-doctor",
    "/info",
    "/memory",
    "/jobs",
    "/clear",
    "/quit",
    "/exit",
)


def _format_cwd() -> str:
    cwd = os.getcwd()
    home = os.path.expanduser("~")
    if cwd.startswith(home):
        return "~" + cwd[len(home) :]
    return cwd


def render_studio_chrome(session: StudioSession, rust_info: dict[str, Any], max_budget_mb: float) -> list[str]:
    """Build the 5-line Gemini-style context bar + framed input box + 3-column status footer."""
    theme = session.theme
    icons = session.icons
    b = get_borders(session.ascii_only)
    c = session.color
    w = term_width(default=92, max_width=104)
    inner_w = w - 2

    # 1. Context line above the box
    threads = rust_info.get("rayon_threads", "?")
    try:
        from burgq import __version__ as _bq_ver
    except Exception:
        _bq_ver = "3.1.0"
    right_ctx = f"{theme.label.upper()} mode {icons.bullet} Ctrl+T theme"
    left_raw = (
        f"{PUBLISHER} {icons.bullet} Rust Core v{rust_info.get('crate_version', _bq_ver)} "
        f"({threads} threads) {icons.bullet} /help"
    )
    left_ctx = truncate_visible(left_raw, max(12, w - visible_len(right_ctx) - 2))
    gap_top = max(1, w - visible_len(left_ctx) - visible_len(right_ctx))
    ctx_line = fg(theme.muted_rgb, left_ctx, c) + (" " * gap_top) + fg(theme.accent_rgb, right_ctx, c)

    # 2. Framed prompt box
    top = fg(theme.border_rgb, f"{b.tl}{b.h * inner_w}{b.tr}", c)
    prompt_prefix = fg_bold(theme.primary_rgb, f" {icons.prompt} ", c)
    mid = fg(theme.border_rgb, b.v, c) + pad_right(prompt_prefix, inner_w) + fg(theme.border_rgb, b.v, c)
    bot = fg(theme.border_rgb, f"{b.bl}{b.h * inner_w}{b.br}", c)

    # 3. Bottom 3-column status bar
    col_cap = max(12, (w - 4) // 3)
    cwd_s = truncate_visible(_format_cwd(), col_cap)
    shot_s = f"{session.shots} shots" if session.shots is not None else "exact"
    mid_s = truncate_visible(f"{icons.backend} {session.backend} ({shot_s})", col_cap)
    right_s = truncate_visible(f"{session.qubits}q {session.circuit} {icons.bullet} {max_budget_mb:.0f} MB", col_cap)
    free = max(2, w - visible_len(cwd_s) - visible_len(mid_s) - visible_len(right_s))
    g1 = free // 2
    g2 = free - g1
    status_line = (
        fg(theme.muted_rgb, cwd_s, c)
        + (" " * g1)
        + fg(theme.error_rgb if "ibm" in session.backend or "azure" in session.backend else theme.secondary_rgb, mid_s, c)
        + (" " * g2)
        + fg(theme.primary_rgb, right_s, c)
    )
    return [ctx_line, top, mid, bot, status_line]


def _read_key_windows() -> str:
    import msvcrt  # type: ignore[import-not-found]

    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        ext = msvcrt.getwch()
        return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(ext, "")
    return ch


def _read_key_posix() -> str:
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if not ch:
            return "\x04"
        if ch == "\x1b":
            rlist, _, _ = select.select([fd], [], [], 0.05)
            if not rlist:
                return ""
            nxt = sys.stdin.read(1)
            if nxt == "[":
                rlist2, _, _ = select.select([fd], [], [], 0.05)
                if rlist2:
                    code = sys.stdin.read(1)
                    return {"A": "UP", "B": "DOWN", "D": "LEFT", "C": "RIGHT"}.get(code, "")
            return ""
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_framed_input(
    session: StudioSession,
    rust_info: dict[str, Any],
    max_budget_mb: float,
    *,
    on_theme_cycle: Callable[[], None] | None = None,
) -> str | None:
    """Read one command inside the Gemini-style framed box (with safe non-TTY fallback)."""
    is_tty = bool(sys.stdin.isatty() and sys.stdout.isatty())
    if not is_tty:
        # Clean non-interactive fallback for CliRunner / piped scripts
        line = sys.stdin.readline()
        if not line:
            return None
        return line.rstrip("\r\n")

    read_key = _read_key_windows if os.name == "nt" else _read_key_posix
    placeholder = "Type a /command (e.g. /circuit, /simulate, /train, /theme, /help)"
    buf: list[str] = []
    cursor = 0
    if session.history is None:
        session.history = []
    hist = session.history
    hist_idx = len(hist)

    chrome = render_studio_chrome(session, rust_info, max_budget_mb)
    sys.stdout.write("\n".join(chrome) + "\n")
    # Jump up 3 lines onto the middle prompt line (box top=4 up, box mid=3 up, box bot=2 up, status=1 up)
    sys.stdout.write("\x1b[3A")
    sys.stdout.flush()

    def _redraw_box_line() -> None:
        theme = session.theme
        icons = session.icons
        b = get_borders(session.ascii_only)
        c = session.color
        w = term_width(default=92, max_width=104)
        inner_w = w - 2
        prompt_raw = f" {icons.prompt} "
        avail = max(8, inner_w - len(prompt_raw) - 1)
        if not buf:
            shown = fg(theme.muted_rgb, truncate_visible(placeholder, avail), c)
            col_after = 1 + len(prompt_raw) + 1
        else:
            text = "".join(buf)
            # Scroll window horizontally if buffer exceeds box width
            offset = max(0, cursor - avail + 1)
            vis = text[offset : offset + avail]
            shown = vis
            col_after = 1 + len(prompt_raw) + (cursor - offset) + 1
        line = (
            fg(theme.border_rgb, b.v, c)
            + fg_bold(theme.primary_rgb, prompt_raw, c)
            + pad_right(shown, inner_w - len(prompt_raw))
            + fg(theme.border_rgb, b.v, c)
        )
        sys.stdout.write(f"\r{line}\x1b[{col_after}G")
        sys.stdout.flush()

    _redraw_box_line()

    while True:
        key = read_key()
        if key in ("\r", "\n"):
            sys.stdout.write("\x1b[3B\r\n")
            sys.stdout.flush()
            result = "".join(buf).strip()
            if result and (not hist or hist[-1] != result):
                hist.append(result)
            return result
        if key == "\x03":  # Ctrl+C
            if buf:
                buf.clear()
                cursor = 0
                _redraw_box_line()
                continue
            sys.stdout.write("\x1b[3B\r\n")
            sys.stdout.flush()
            return None
        if key == "\x04":  # Ctrl+D
            sys.stdout.write("\x1b[3B\r\n")
            sys.stdout.flush()
            return None
        if key == "\x14":  # Ctrl+T -> cycle theme live!
            session.theme_name = next_theme(session.theme_name).name
            if on_theme_cycle is not None:
                on_theme_cycle()
            # Move to top of chrome (2 lines up from middle), redraw all 5 lines, return to middle
            sys.stdout.write("\x1b[2A\r")
            chrome = render_studio_chrome(session, rust_info, max_budget_mb)
            for row in chrome:
                sys.stdout.write(f"\x1b[2K{row}\n")
            sys.stdout.write("\x1b[3A")
            sys.stdout.flush()
            _redraw_box_line()
            continue
        if key == "\t":  # Tab completion for slash commands
            cur = "".join(buf)
            if cur.startswith("/"):
                matches = [cmd for cmd in SLASH_COMMANDS if cmd.startswith(cur)]
                if len(matches) == 1:
                    buf = list(matches[0])
                    cursor = len(buf)
                elif len(matches) > 1:
                    common = os.path.commonprefix(matches)
                    if len(common) > len(cur):
                        buf = list(common)
                        cursor = len(buf)
            _redraw_box_line()
            continue
        if key in ("\x08", "\x7f"):  # Backspace
            if cursor > 0:
                buf.pop(cursor - 1)
                cursor -= 1
                _redraw_box_line()
            continue
        if key == "LEFT":
            if cursor > 0:
                cursor -= 1
                _redraw_box_line()
            continue
        if key == "RIGHT":
            if cursor < len(buf):
                cursor += 1
                _redraw_box_line()
            continue
        if key == "UP":
            if hist and hist_idx > 0:
                hist_idx -= 1
                buf = list(hist[hist_idx])
                cursor = len(buf)
                _redraw_box_line()
            continue
        if key == "DOWN":
            if hist_idx < len(hist) - 1:
                hist_idx += 1
                buf = list(hist[hist_idx])
                cursor = len(buf)
            else:
                hist_idx = len(hist)
                buf.clear()
                cursor = 0
            _redraw_box_line()
            continue
        if key and len(key) == 1 and ord(key) >= 32:
            buf.insert(cursor, key)
            cursor += 1
            _redraw_box_line()
