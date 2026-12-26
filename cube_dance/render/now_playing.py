"""Compact operator display for the desktop viewer."""

from functools import lru_cache

from PIL import Image, ImageDraw

from ..dj_link import Snapshot, TrackInfo, WAVE_SIZE
from .hud import _load_font

_FONT = lru_cache(maxsize=4)(_load_font)
_WHITE = "#f6f8ff"
_MUTED = "#a8b6ca"
_MINT = "#64edca"
_AMBER, _INK = "#ffb020", "#241500"
_WIDTH = WAVE_SIZE[0] + 32
_HEADER, _ROW = 36, 140
_INFO = 60
_WAVE_X, _WAVE_Y = 16, 76


def _row_height(snapshot):
    return _ROW + (_INFO if any(d.info for d in snapshot.decks) else 0)


def waveform_at(snapshot: Snapshot, x: float, y: float) -> int | None:
    """Hit test in panel pixels. Rows may be reordered or missing."""
    row, offset = divmod(y - _HEADER, _row_height(snapshot))
    if (0 <= row < len(snapshot.decks) and _WAVE_X <= x < _WAVE_X + WAVE_SIZE[0]
            and _WAVE_Y <= offset < _WAVE_Y + WAVE_SIZE[1]):
        # Some players can provide detail even if the preview is unavailable.
        return snapshot.decks[int(row)].number
    return None


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def _fit(text, font, width):
    if font.getlength(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if font.getlength(text[:mid] + "…") <= width:
            low = mid
        else:
            high = mid - 1
    return text[:low] + "…"


@lru_cache(maxsize=8)
def _background(count, simulated, row_height):
    height = _HEADER + (row_height * count if count else 36)
    img = Image.new("RGBA", (_WIDTH, height))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, _WIDTH - 1, height - 1), 12, "#090e19f5", "#344151")
    draw.text((16, 10), "PRO DJ LINK", font=_FONT(14), fill=_WHITE)
    label = "SIMULATED" if simulated else "BEAT LINK TRIGGER"
    draw.text((_WIDTH - 16, 10), label, font=_FONT(13), anchor="ra",
              fill="#ffce73" if simulated else _MUTED)
    return img


def _tag(draw, x, y):
    """Say that this song has a look mapped to it. Returns where the title can start."""
    font = _FONT(11)
    end = x + font.getlength("MAPPED") + 12
    draw.rounded_rectangle((x, y - 8, end, y + 8), 5, _AMBER)
    draw.text((x + 6, y), "MAPPED", font=font, fill=_INK, anchor="lm")
    return end + 7


@lru_cache(maxsize=32)
def _labels(number, state, air, master, bpm, title, artist, has_beat, times, mapped=False):
    """Keep text shaping out of the beat transition path."""
    small, medium, large = _FONT(13), _FONT(14), _FONT(18)
    img = Image.new("RGBA", (_WIDTH, 76))
    draw = ImageDraw.Draw(img)
    draw.line((16, 0, _WIDTH - 16, 0), fill="#293344")
    draw.text((16, 10), f"DECK {number}  {state}", font=small, fill=_MUTED)
    if air is True:
        draw.rounded_rectangle((167, 7, 231, 27), 5, _MINT)
        draw.text((199, 10), "ON AIR", font=small, anchor="ma", fill="#06251e")
    else:
        draw.text((199, 10), "OFF AIR" if air is False else "AIR ?", font=small, anchor="ma", fill=_MUTED)
    if bpm:
        draw.text((_WIDTH - 16, 10), f"{bpm:.1f} BPM", font=small, fill=_WHITE, anchor="ra")
    if master:
        draw.text((248, 10), "MASTER", font=small, fill="#ffce73")
    left = _tag(draw, 16, 43) if mapped else 16
    title_width = _WIDTH - (72 if has_beat else 16) - left
    draw.text((left, 32), _fit(title, large, title_width), font=large, fill=_WHITE)
    draw.text((_WIDTH - 16, 57), times, font=small, fill=_MUTED, anchor="ra")
    available = _WIDTH - 48 - small.getlength(times)
    draw.text((16, 56), _fit(artist, medium, available), font=medium, fill=_MUTED)
    return img


@lru_cache(maxsize=64)
def _info_strip(info: TrackInfo | None):
    img = Image.new("RGBA", (_WIDTH, _INFO))
    draw = ImageDraw.Draw(img)
    font = _FONT(13)
    if info is None:
        draw.text((16, 2), "Track tags unavailable", font=font, fill=_MUTED)
        return img

    def field(x, y, end, label, value, color=_WHITE):
        draw.text((x, y), label, font=font, fill=_MUTED)
        start = x + font.getlength(label + " ")
        draw.text((start, y), _fit(value or "—", font, end - start), font=font, fill=color)

    field(16, 0, 208, "GENRE", info.genre)
    field(220, 0, 299, "KEY", info.key)
    field(312, 0, 424, "MOOD", info.mood)
    release = " · ".join(filter(None, (info.album, info.label)))
    field(16, 18, 329, "RELEASE", release)
    draw.text((424, 18), info.date[:10], font=font, fill=_MUTED, anchor="ra")
    field(16, 36, 204, "PHRASE", info.phrase, _MINT)
    field(220, 36, 362, "NEXT", info.next_phrase)
    if info.next_ms is not None:
        draw.text((424, 36), "@" + _clock(info.next_ms / 1000), font=font, fill=_MUTED, anchor="ra")
    return img


def _warning(draw, y, text):
    """An amber box around the whole deck, and what to do in a solid one where the waveform goes."""
    draw.rounded_rectangle((5, y + 3, _WIDTH - 6, y + _ROW - 4), 9, outline=_AMBER, width=2)
    top = y + _WAVE_Y - 4
    draw.rounded_rectangle((_WAVE_X, top, _WIDTH - _WAVE_X, top + 54), 7, _AMBER)
    draw.polygon(((44, top + 11), (28, top + 41), (60, top + 41)), fill=_INK)
    draw.line((44, top + 21, 44, top + 31), fill=_AMBER, width=4)
    draw.rectangle((42, top + 34, 45, top + 37), fill=_AMBER)
    draw.multiline_text((74, top + 27), text, font=_FONT(14), fill=_INK, anchor="lm", spacing=5)


def strip_text(snapshot: Snapshot, mapped=()) -> tuple:
    """Everything ``draw_strip`` shows, to tell whether it needs drawing again."""
    return (snapshot.status if not snapshot.decks else "", *(
        (d.number, bool(d.on_air), d.number in mapped, d.title, d.artist, f"{d.bpm:.1f}" if d.bpm else "",
         _clock(d.remaining) if d.remaining is not None else "") for d in snapshot.decks))


def draw_strip(snapshot: Snapshot, mapped=()) -> Image.Image:
    """One line for each deck: what's on, how fast and how long is left. ``mapped`` decks are tagged."""
    decks = snapshot.decks
    img = Image.new("RGBA", (_WIDTH, 8 + 24 * max(1, len(decks))))
    draw = ImageDraw.Draw(img)
    font = _FONT(13)
    draw.rounded_rectangle((0, 0, _WIDTH - 1, img.height - 1), 8, "#090e19b0")
    if not decks:
        draw.text((12, 16), _fit(snapshot.status, font, _WIDTH - 24), font=font, fill=_MUTED, anchor="lm")
    for i, deck in enumerate(decks):
        y = 16 + 24 * i
        colour = _MINT if deck.on_air else _MUTED
        draw.text((12, y), str(deck.number), font=font, fill=colour, anchor="lm")
        times = "  ".join(filter(None, (f"{deck.bpm:.1f}" if deck.bpm else "", "-" + _clock(deck.remaining) if deck.remaining is not None else "")))
        draw.text((_WIDTH - 12, y), times, font=font, fill=_MUTED, anchor="rm")
        name = f"{deck.title} - {deck.artist}" if deck.artist else deck.title
        left = _tag(draw, 30, y) if deck.number in mapped else 30
        draw.text((left, y), _fit(name, font, _WIDTH - 30 - left - font.getlength(times)), font=font, fill=_WHITE if deck.on_air else _MUTED, anchor="lm")
    return img


def draw_panel(snapshot: Snapshot, mapped=()) -> Image.Image:
    row_height = _row_height(snapshot)
    img = _background(len(snapshot.decks), snapshot.simulated, row_height).copy()
    draw = ImageDraw.Draw(img)
    if not snapshot.decks:
        draw.text((16, _HEADER + 4), snapshot.status, font=_FONT(14), fill=_MUTED)
    for i, deck in enumerate(snapshot.decks):
        y = _HEADER + i * row_height
        timing = []
        if deck.elapsed is not None:
            timing.append(_clock(deck.elapsed))
        if deck.remaining is not None:
            timing.append("-" + _clock(deck.remaining))
        img.alpha_composite(_labels(deck.number, deck.state, deck.on_air, deck.master, deck.bpm,
                                    "Not connected" if deck.hint else deck.title, deck.artist, bool(deck.beat), "   ".join(timing), deck.number in mapped and not deck.hint), (0, y))
        if deck.beat:
            for j in range(4):
                x = _WIDTH - 61 + j * 12
                draw.rounded_rectangle((x, y + 39, x + 8, y + 44), 2,
                                       _MINT if j + 1 == deck.beat else "#394961")
        if deck.hint:
            _warning(draw, y, deck.hint)
        elif deck.waveform is not None:
            img.alpha_composite(deck.waveform, (_WAVE_X, y + _WAVE_Y))
        else:
            draw.text((_WIDTH // 2, y + 104), "Waveform unavailable", font=_FONT(13), fill=_MUTED, anchor="mm")
        if row_height > _ROW:
            img.alpha_composite(_info_strip(deck.info), (0, y + _ROW))
    return img
