"""Lightweight two-player transport drawn at the bottom of the native viewer."""

import numpy as np
from PIL import Image, ImageDraw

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
    def __init__(self, ctx, mix):
        self.mix = mix
        self.hud = HudOverlay(ctx) if ctx is not None else None
        self.font = _load_font(19)
        self.bold = _load_font(23)
        self.next_draw = 0.
        self.drag = None
        self.base = Image.new("RGBA", (WIDTH, HEIGHT), (9, 14, 24, 246))
        pen = ImageDraw.Draw(self.base)
        for x, d, colour, name in zip(ORIGINS, mix.decks, COLOURS, "AB"):
            pen.text((x, 15), name, font=self.bold, fill=colour)
            title = d.name if len(d.name) < 24 else d.name[:22] + "…"
            pen.text((x + 34, 17), title, font=self.font, fill=INK)
            pen.rectangle((x, 55, x + SPAN, 115), fill="#050811")
            for i, peak in enumerate(overview(d.track)):
                h = int(peak * 29)
                pen.line((x+i, 85-h, x+i, 85+h), fill=colour)
        pen.text((750, 42), "CROSSFADER", font=self.bold, fill=INK, anchor="mm")
        pen.text((750, 195), "K  Pause / resume", font=self.font, fill=DIM, anchor="mm")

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
            button(x, 252, "<   Scratch   >", colour, d.scratch_target is not None, y=232)
            p.text((x+271, 253), "HOT CUE", fill=DIM, font=self.font, anchor="lm")
            for j, cue in enumerate(d.cues):
                button(x+374+j*63, 56, str(j+1), colour, cue is not None, y=232)
        p.text((750, 253), "Shift-click clears a cue", font=self.font, fill=DIM, anchor="mm")
        slider(634, 92, 232, self.mix.crossfade, "#ffda91")
        button(622, 50, "A", COLOURS[0])
        button(686, 128, "Centre", INK)
        button(828, 50, "B", COLOURS[1])
        return img

    def render(self, now, w, h):
        if now >= self.next_draw:
            self.hud.set_image(self.image())
            self.next_draw = now + .066
        self.hud.render(w, h, bottom=True)

    def release(self):
        if self.drag and self.drag[1] == "scratch":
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
                if u <= 252:
                    self.mix.control(i, "grab")
                    self.drag = (i, "scratch", x, 252)
                elif u >= 374:
                    self.mix.control(i, "clear" if shift else "hot", min(2, int((u-374)//63)))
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
