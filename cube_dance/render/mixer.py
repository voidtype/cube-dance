"""Lightweight two-player transport drawn at the bottom of the native viewer."""

import textwrap

import numpy as np
from PIL import Image, ImageDraw

from ..dj_link_db import render_waveform_detail
from .hud import HudOverlay, _load_font

COLOURS = ("#60e5ed", "#ffb372")
INK = "#e5eaf1"
DIM = "#a9b9c9"
DARK = "#0a1019"
WIDTH, HEIGHT = 1500, 292
ORIGINS = (22, 922)
SPAN = 556


def clock(seconds):
    return f"{int(seconds)//60}:{int(seconds)%60:02}"


def overview(track):
    # Cache once. Bound the peak scan to ~512 samples per column for long sets.
    edges = np.linspace(0, len(track.samples), SPAN + 1, dtype=int)
    return [min(1., float(np.abs(track.samples[a:b:max(1, (b-a)//512)]).max(initial=0.)))
            for a, b in zip(edges, edges[1:])]


class MixPanel:
    every = .066  # seconds between redraws
    hint = "K  Pause / resume"

    def __init__(self, ctx, mix):
        self.mix = mix
        self.hud = HudOverlay(ctx) if ctx is not None else None
        self.font = _load_font(19)
        self.bold = _load_font(23)
        self.next_draw = 0.
        self.drag = None
        self.base = self.backdrop()

    def backdrop(self):
        """Everything that stays put while a song is loaded."""
        base = Image.new("RGBA", (WIDTH, HEIGHT), (9, 14, 24, 246))
        pen = ImageDraw.Draw(base)
        for x, d, colour, name in zip(ORIGINS, self.mix.decks, COLOURS, "AB"):
            pen.text((x, 15), name, font=self.bold, fill=colour)
            title = d.name if len(d.name) < 24 else d.name[:22] + "…"
            pen.text((x + 34, 17), title, font=self.font, fill=INK)
            pen.rectangle((x, 55, x + SPAN, 115), fill="#050811")
            for i, peak in enumerate(overview(d.track)):
                h = int(peak * 29)
                pen.line((x+i, 85-h, x+i, 85+h), fill=colour)
        pen.text((750, 42), "CROSSFADER", font=self.bold, fill=INK, anchor="mm")
        pen.text((750, 195), self.hint, font=self.font, fill=DIM, anchor="mm")
        return base

    def image(self):
        img = self.base.copy()
        p = ImageDraw.Draw(img)

        def button(x, w, text, colour, on=False, y=130):
            p.rounded_rectangle((x, y, x+w, y+42), 7, outline=colour, fill=colour if on else None)
            p.text((x+w/2, y+22), text, font=self.font, fill=DARK if on else colour, anchor="mm")

        def slider(x, y, length, f, colour):
            p.line((x, y, x+length, y), fill="#37404a", width=6)
            pos = x + length*f
            p.line((x, y, pos, y), fill=colour, width=6)
            p.ellipse((pos-9, y-9, pos+9, y+9), fill=colour)

        for x, d, colour in zip(ORIGINS, self.mix.decks, COLOURS):
            t = d.fraction * d.track.duration
            p.text((x+SPAN, 17), f"{clock(t)} / {clock(d.track.duration)}", fill=DIM,
                   anchor="ra", font=self.font)
            pos = x + SPAN*d.fraction
            p.line((pos, 54, pos, 116), fill="white", width=3)
            button(x, 92, "Pause" if d.playing else "Play", colour, d.playing)
            button(x+104, 76, "Cue", INK)
            button(x+192, 110, "Low cut", colour, d.low_cut)
            p.text((x+318, 151), "Level", font=self.font, fill=DIM, anchor="lm")
            slider(x+400, 151, 148, d.level, colour)
            p.text((x, 206), "Tempo", font=self.font, fill=DIM, anchor="lm")
            slider(x+87, 206, 369, (d.rate-.88)/.24, colour)
            p.text((x+SPAN, 206), f"{100*(d.rate-1):+.1f}%", font=self.font, fill=INK, anchor="rm")
            button(x, 190, "<   Scratch   >", colour, d.scratch_target is not None, y=232)
            p.text((x+198, 253), "CUE", fill=DIM, font=self.font, anchor="lm")
            for j, cue in enumerate(d.cues):
                button(x+240+j*40, 36, "ABCDEFGH"[j], colour, cue is not None, y=232)
        p.text((750, 253), "Shift-click clears a cue", font=self.font, fill=DIM, anchor="mm")
        slider(634, 92, 232, self.mix.crossfade, "#ffda91")
        button(622, 50, "A", COLOURS[0])
        button(686, 128, "Centre", INK)
        button(828, 50, "B", COLOURS[1])
        return img

    def render(self, now, w, h):
        if now >= self.next_draw:
            self.hud.set_image(self.image())
            self.next_draw = now + self.every
        self.hud.render(w, h, bottom=True)

    def release(self):
        if self.drag and self.drag[1] in ("scratch", "hold"):
            self.mix.control(self.drag[0], "release")
        self.drag = None
        self.next_draw = 0.

    def press(self, x, y, shift=False):
        self.release()
        self.next_draw = 0.
        for i, start in enumerate(ORIGINS):
            u = x-start
            if not -8 <= u <= SPAN+8:
                continue
            if 50 <= y <= 120:
                self.drag = (i, "seek", start, SPAN)
            elif 125 <= y <= 178:
                if u >= 385:
                    self.drag = (i, "level", start+400, 148)
                elif u <= 302:
                    self.mix.control(i, "play" if u < 98 else "cue" if u < 186 else "cut")
            elif 184 <= y <= 230:
                self.drag = (i, "tempo", start+87, 369)
            elif 231 <= y <= 282:
                if u <= 190:
                    self.mix.control(i, "grab")
                    self.drag = (i, "scratch", x, 252)
                elif 240 <= u < 560:
                    self.mix.control(i, "clear" if shift else "hot", int((u-240)//40))
        if 613 <= x <= 887:
            if 65 <= y <= 119:
                self.drag = (0, "crossfade", 634, 232)
            elif 126 <= y <= 176:
                self.mix.control(0, "crossfade", 0. if x < 680 else .5 if x < 820 else 1.)
        self.move(x)

    def move(self, x):
        if self.drag:
            i, action, start, width = self.drag
            value = (x-start)/width
            if action == "scratch":
                value *= .38
                self.drag = (i, action, x, width)
            if action == "tempo" and abs(value-.5) < .008:
                value = .5
            self.mix.control(i, action, value)
            self.next_draw = 0.


TOP = 128  # the rows CdjPanel adds above the mixer's own
CDJ_BUTTONS = ((0, 70, "Load", "load", 0), (78, 70, "Sync", "sync", 0), (156, 46, "<4", "jump", -4), (208, 46, "4>", "jump", 4),
               (260, 48, "Key", "key", 0))
AUTO = (670, 12, 830, 46)  # the Automix button


class CdjPanel(MixPanel):
    """The mixer with a load button, sync, beat jumps, key lock and a close-up of each waveform."""

    every = 1 / 60  # the close-ups scroll
    hint = ""

    def __init__(self, ctx, mix):
        super().__init__(ctx, mix)
        self.version = mix.version
        self._still = None  # (what it shows, the picture) of everything but the close-ups
        self.wants = None  # the deck whose Load button was pressed
        self.target = None  # the deck a dragged song would land on

    def image(self):
        auto = self.mix.auto
        shown = (self.target, self.mix.version, self.mix.crossfade, self.mix.problem, auto and (auto.on, auto.line), *(
            (d.playing, int(d.seconds), int(d.fraction * SPAN), d.level, d.rate, d.low_cut, d.key_lock, d.scratch_target is not None,
             tuple(cue is not None for cue in d.cues), f"{d.bpm or 0:.1f}", self.mix.loading[i], self.mix.on_air(i))
            for i, d in enumerate(self.mix.decks)))
        if self._still is None or self._still[0] != shown:  # drawing the text takes most of the time
            self._still = shown, self.still()
        img = self._still[1].copy()
        p = ImageDraw.Draw(img)
        for x, d in zip(ORIGINS, self.mix.decks):
            wave = d.bundle.detail
            close = render_waveform_detail(wave, (SPAN, 68), elapsed_s=d.seconds) if wave else None
            if close:
                img.paste(close, (x, 56))
            else:
                p.rectangle((x, 56, x+SPAN, 124), fill="#050811")
        return img

    def still(self):
        if self.version != self.mix.version:
            self.version, self.base = self.mix.version, self.backdrop()
        img = Image.new("RGBA", (WIDTH, HEIGHT + TOP), (9, 14, 24, 246))
        img.paste(super().image(), (0, TOP))
        p = ImageDraw.Draw(img)
        for i, (x, d, colour) in enumerate(zip(ORIGINS, self.mix.decks, COLOURS)):
            for at, w, text, action, _ in CDJ_BUTTONS:
                on = action == "key" and d.key_lock
                p.rounded_rectangle((x+at, 12, x+at+w, 46), 7, fill=colour if on else None,
                                    outline=colour if on or text == "Load" else INK)
                p.text((x+at+w/2, 30), text, font=self.font, fill="#080c17" if on else colour if text == "Load" else INK, anchor="mm")
            coming = self.mix.loading[i]
            if coming:
                line = f"Loading {coming.title[:22]}"
            else:
                air = "ON AIR" if d.song and d.playing and self.mix.on_air(i) else ""
                key = d.song.key if d.song else ""
                line = "   ".join(part for part in (air, key, f"{d.bpm:.1f} BPM" if d.bpm else "") if part)
            p.text((x+SPAN, 30), line, font=self.font, fill=INK, anchor="rm")
        auto = self.mix.auto
        if auto:
            p.rounded_rectangle(AUTO, 7, fill="#ffda91" if auto.on else None, outline="#ffda91")
            p.text((750, 30), "Automix", font=self.font, fill="#080c17" if auto.on else "#ffda91", anchor="mm")
        note = self.mix.problem or (auto.line if auto and auto.on else "")
        for i, line in enumerate(textwrap.wrap(note, 28)[:3]):
            p.text((750, 66 + 26 * i), line, font=self.font, fill="#ff8a70" if self.mix.problem else DIM, anchor="mm")
        if self.target is not None:
            x = ORIGINS[self.target]
            p.rounded_rectangle((x - 14, 4, x + SPAN + 14, HEIGHT + TOP - 4), 10, outline=COLOURS[self.target], width=4)
        return img

    def press(self, x, y, shift=False):
        if y >= TOP:
            return super().press(x, y - TOP, shift)
        self.release()
        self.next_draw = 0.
        if self.mix.auto and AUTO[0] <= x <= AUTO[2] and AUTO[1] <= y <= AUTO[3]:
            self.mix.auto.toggle()
        for i, start in enumerate(ORIGINS):
            u = x - start
            if 12 <= y <= 46:
                for at, w, _, action, value in CDJ_BUTTONS:
                    if at <= u <= at + w:
                        if action == "load":
                            self.wants = i
                        else:
                            self.mix.control(i, action, value * (4 if shift else 1))
            elif 0 <= u <= SPAN and self.mix.decks[i].song:  # take hold of the close-up itself
                self.mix.control(i, "grab")
                self.drag = (i, "hold", x, self.mix.decks[i].seconds)

    def move(self, x):
        if self.drag and self.drag[1] == "hold":  # it stays under the pointer: pull right to go back
            i, _, start, seconds = self.drag
            self.mix.control(i, "hold", seconds - (x - start) / 150)  # it draws 150 columns a second
            self.next_draw = 0.
        else:
            super().move(x)

