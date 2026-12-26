"""The pop-up where a profile chooses its looks for each genre, and for the song that's playing."""

from PIL import Image, ImageDraw

from ..presets import ELSE, PRESET_ORDER
from ..profiles import DEFAULT, GENRES, usual_order
from ..songmatch import typed
from ..track_controls import score_genre_match
from .hud import HudOverlay, _load_font

WIDTH, HEIGHT, ROW = 860, 776, 28  # at the design size, a 1280 x 800 window
SPLIT = 330
INK, DIM, ACCENT, PICKED = "#e5eaf1", "#a9b9c9", "#ffda91", "#24405c"
MARGIN = 12
MOST = 9  # looks in one list


class ProfilePanel:
    """Draws itself and says what was clicked. ``app`` lends it profiles, looks and the playing song."""

    def __init__(self, ctx, profiles, songs, playing, show):
        self.profiles, self.playing, self.show = profiles, playing, show
        self.song_programs = songs  # () -> the SongPrograms everyone gets
        self.hud = HudOverlay(ctx) if ctx is not None else None
        self.open = False
        self.setting = None  # ("song", title, artist) or ("genre", name)
        self.query = ""
        self.naming = None  # the new profile's name while it's being typed
        self.note = ""
        self.skip = False  # the key that opened it arrives as text too
        self.tops = {"settings": 0, "looks": 0}
        self.rolled = 0.
        self.spots = []  # ((x0, y0, x1, y1), action) in the picture
        self.scale = 1.
        self._shown = None
        self._listed = None

    def toggle(self) -> None:
        self.open = not self.open
        self.query, self.naming, self.note, self.skip = "", None, "", True
        if self.open:
            self.refresh()
            self.setting = self.settings()[0][0]

    def refresh(self) -> None:
        """Read the profile again, as programs may have been added to its folder."""
        try:
            fresh = self.profiles.use(self.profiles.current.name)
            self.note = fresh.problems[0] if fresh.problems else self.profiles.problem
        except (OSError, ValueError) as exc:
            self.note = str(exc)
        self._listed = None

    # --- What there is ---
    def settings(self) -> list:
        """``(setting, words)`` for each line on the left, what's playing first."""
        title, artist, genre = self.playing()
        lines = []
        if title:
            lines.append((("song", title, artist), f"This song: {title}"))
        genres = list(GENRES) + [g for g in self.profiles.current.looks if g not in GENRES]
        if genre and not any(score_genre_match(genre, g) == 1 for g in genres):
            genres.insert(0, genre)
        return lines + [(("genre", g), g) for g in genres]

    def chosen(self, setting) -> list[str]:
        """This profile's own looks for a setting."""
        profile = self.profiles.current
        if setting[0] == "song":
            return profile.song_looks(*setting[1:])
        return profile.looks.get(setting[1], [])

    def usual(self, setting) -> tuple:
        """What plays while a profile has no choice of its own there."""
        if setting[0] == "song":
            return ()
        return tuple(self.profiles.current.genre_looks(setting[1])) or usual_order(setting[1])

    def looks(self) -> list:
        """``(name, words, whose)`` for every look that has what's been typed."""
        if self._listed is None or self._listed[0] != (self.query, self.profiles.current):
            profile = self.profiles.current
            every = [(n, n, "yours") for n in profile.files]
            every += [(n, n, "") for n in PRESET_ORDER]
            every += [(s.name, f"{s.title} - {s.artist}" if s.artist else s.title, "song") for s in self.song_programs().programs if s.path]
            asked = typed(self.query)
            self._listed = (self.query, profile), [
                look for look in every if all(part in " ".join(typed(f"{look[0]} {look[1]}")) for part in asked)]
        return self._listed[1]

    # --- Doing things ---
    def do(self, action, *what) -> None:
        profile = self.profiles.current
        self.note = ""
        if action != "new":
            self.naming = None
        if action == "close":
            self.open = False
        elif action == "setting":
            self.setting = what[0]
        elif action == "new":
            self.naming = ""
        elif action == "clear":
            self.query, self.tops["looks"] = "", 0
        elif action == "show":
            self.note = f"Showing {what[0]}" if self.show(what[0]) else f"{what[0]} wouldn't load"
        else:
            try:
                if action == "profile":
                    now = self.profiles.use(what[0])
                    self.note = now.problems[0] if now.problems else f"Using {now.name}"
                elif action == "create":
                    self.note = f"Made {self.profiles.create(what[0]).name}. Now pick its looks"
                elif not profile.editable:
                    self.note = "Default stays as it is. Make a profile with + New first"
                else:
                    self._change(action, *what)
            except (OSError, ValueError) as exc:
                self.note = str(exc)

    def _change(self, action, *what) -> None:
        looks = list(self.chosen(self.setting))
        if action == "add":
            if what[0] in looks:
                self.note = f"{what[0]} is already in the list"
                return
            if len(looks) == MOST:
                self.note = f"{MOST} is the most a list can hold"
                return
            looks.append(what[0])
        elif action == "remove":
            del looks[what[0]]
        elif action == "up":
            looks.insert(what[0] - 1, looks.pop(what[0]))
        elif action == "reset":
            looks = []
        profile = self.profiles.current
        if self.setting[0] == "song":
            profile.set_song(*self.setting[1:], looks)
        else:
            profile.set_genre(self.setting[1], looks)

    def key(self, key, keys) -> None:
        if key == keys.ESCAPE:
            if self.naming is not None:
                self.naming = None
            elif self.query:
                self.do("clear")
            else:
                self.open = False
        elif key == keys.BACKSPACE:
            if self.naming is not None:
                self.naming = self.naming[:-1]
            else:
                self.query, self.tops["looks"] = self.query[:-1], 0
        elif key == keys.ENTER:
            if self.naming is not None:
                name, before = self.naming, self.profiles.current
                self.do("create", name)
                if self.profiles.current is before:
                    self.naming = name  # it wasn't made: let them fix the name
            elif self.query and self.looks():
                self.do("add", self.looks()[0][0])
        elif key in (keys.UP, keys.DOWN):
            lines = [s for s, _ in self.settings()]
            at = lines.index(self.setting) if self.setting in lines else 0
            self.setting = lines[(at + (1 if key == keys.DOWN else -1)) % len(lines)]

    def type(self, char: str) -> None:
        if self.skip:
            self.skip = False
            if char.lower() == "l":
                return
        if not char.isprintable():
            return
        if self.naming is not None:
            self.naming = (self.naming + char)[:24]
        else:
            self.query, self.tops["looks"] = (self.query + char)[:40], 0

    # --- Mouse ---
    def _point(self, x, y, window, buffer):
        return ((x * buffer[0] / window[0] - MARGIN) / self.scale, (y * buffer[1] / window[1] - MARGIN) / self.scale)

    def press(self, x, y, window, buffer) -> bool:
        """True if the click was on the pop-up."""
        u, v = self._point(x, y, window, buffer)
        if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
            return False
        for (x0, y0, x1, y1), action in reversed(self.spots):  # the last drawn is on top
            if x0 <= u < x1 and y0 <= v < y1:
                self.do(*action)
                break
        return True

    def scroll(self, x, y, window, buffer, amount) -> bool:
        u, v = self._point(x, y, window, buffer)
        if not (0 <= u < WIDTH and 0 <= v < HEIGHT):
            return False
        self.rolled -= amount * 2
        rows = int(self.rolled)
        self.rolled -= rows
        self.tops["settings" if u < SPLIT else "looks"] += rows  # drawing keeps it in range
        return True

    # --- Drawing ---
    @staticmethod
    def width(w, h) -> float:
        return WIDTH * min(w / 1280, h / 800) + MARGIN

    def render(self, w, h) -> None:
        scale = min(w / 1280, h / 800)
        profile = self.profiles.current
        settings = self.settings()
        if self.setting not in [s for s, _ in settings] and self.setting[0] == "song":  # the next song came on
            self.setting = settings[0][0]
        shows = lambda: (scale, profile, repr(profile.looks), repr(profile.songs), settings, self.setting, self.query, self.naming,
                         self.note, tuple(self.tops.values()))
        if self._shown != shows():
            self.hud.set_image(self.image(scale))
            self._shown = shows()  # drawing may have scrolled back to the end of a list
        self.hud.render(w, h, margin=MARGIN)

    def image(self, scale: float = 1.):
        k = self.scale = scale
        font, small = _load_font(max(8, round(17 * k))), _load_font(max(8, round(14 * k)))
        img = Image.new("RGBA", (round(WIDTH * k), round(HEIGHT * k)), (9, 14, 24, 240))
        p = ImageDraw.Draw(img)
        self.spots = []
        profile = self.profiles.current

        def text(x, y, words, colour=INK, room=9999, anchor="lm", face=font):
            while words and face.getlength(words) > room * k:
                words = words[:-2].rstrip() + "…" if len(words) > 2 else ""
            p.text((x * k, y * k), words, font=face, fill=colour, anchor=anchor)

        def button(x, y, words, action, on=False, w=None):
            w = w or font.getlength(words) / k + 24
            p.rounded_rectangle((x * k, y * k, (x + w) * k, (y + 30) * k), 6 * k, outline=ACCENT if on else "#4a5a6c",
                                fill=PICKED if on else None)
            text(x + w / 2, y + 16, words, INK, anchor="mm")
            self.spots.append(((x, y, x + w, y + 30), action))
            return x + w + 8

        def listed(what, count, top, rows, right):
            """The first line to draw, and a scroll bar if there are more than fit."""
            at = self.tops[what] = max(0, min(self.tops[what], count - rows))
            if count > rows:
                tall = rows * ROW
                size = max(24, tall * rows / count)
                y = top + (tall - size) * at / (count - rows)
                p.rounded_rectangle((right * k, y * k, (right + 6) * k, (y + size) * k), 3 * k, fill="#4a5a6c")
            return at

        # Whose looks
        x = 14
        text(x, 28, "PROFILE", DIM)
        x += 86
        for name in self.profiles.names():
            if x > 620:
                break  # the rest can be picked with --profile
            x = button(x, 13, name, ("profile", name), name == profile.name)
        if self.naming is None:
            button(x, 13, "+ New", ("new",))
        else:
            button(x, 13, f"{self.naming}|", ("new",), True, 200)
        button(WIDTH - 44, 13, "x", ("close",), w=30)
        note = self.note or ("Type a name, then Enter" if self.naming is not None else
                             "Each new song gets the next look in its list, never the one that's showing.")
        text(14, 62, note, ACCENT if self.note or self.naming is not None else DIM, WIDTH - 28, face=small)

        # What for
        lines, top, rows = self.settings(), 84, (HEIGHT - 92) // ROW
        at = listed("settings", len(lines), top, rows, SPLIT - 12)
        for n, (setting, words) in enumerate(lines[at:at + rows]):
            y = top + n * ROW
            here = setting == self.setting
            if here:
                p.rectangle((8 * k, y * k, (SPLIT - 16) * k, (y + ROW - 1) * k), fill=PICKED)
            own = self.chosen(setting)
            if setting[0] == "song":
                text(16, y + ROW / 2, words, INK if here or own else DIM, SPLIT - 36)
            else:
                text(16, y + ROW / 2, words, INK, 140)
                text(160, y + ROW / 2, " ".join(own or self.usual(setting)), ACCENT if own else "#64758a", SPLIT - 182, face=small)
            self.spots.append(((8, y, SPLIT - 16, y + ROW), ("setting", setting)))
        p.line((SPLIT * k, 80 * k, SPLIT * k, HEIGHT * k), fill="#1d2938", width=max(1, round(k)))

        # Its looks, in order
        left, y = SPLIT + 16, 84
        own, usual = self.chosen(self.setting), self.usual(self.setting)
        name = self.setting[1]
        title = f"Looks for {name if name != ELSE else 'anything else'}"
        text(left, y + 14, title, INK, 400)
        if own and profile.editable:
            button(WIDTH - 92, y - 2, "Reset", ("reset",), w=78)
        y += 34
        if not own:
            text(left, y + 12, f"Nothing of {'its' if profile.name == DEFAULT else 'your'} own yet. "
                 + ("The song's own show plays, or its genre's." if self.setting[0] == "song" else "These play" + (f", then {len(usual) - MOST} more:" if len(usual) > MOST else ":")), DIM, 490, face=small)
            y += ROW
        for i, look in enumerate((own or usual)[:MOST]):
            text(left, y + ROW / 2, f"{i + 1}", DIM)
            text(left + 26, y + ROW / 2, look, ACCENT if own else "#8296ab", 330)
            self.spots.append(((left, y, left + 370, y + ROW), ("show", look)))
            if own and profile.editable:
                if i:
                    button(WIDTH - 130, y - 1, "up", ("up", i), w=44)
                button(WIDTH - 78, y - 1, "x", ("remove", i), w=30)
            y += ROW + (3 if own else 0)

        # Every look there is
        y = 400
        p.rounded_rectangle((left * k, y * k, (WIDTH - 14) * k, (y + 32) * k), 6 * k, fill="#050811", outline="#37404a")
        text(left + 12, y + 17, f"{self.query}|" if self.naming is None and self.query else self.query or "Type to find a look", INK if self.query else DIM, 440)
        if self.query:
            text(WIDTH - 32, y + 17, "x", DIM, anchor="mm")
            self.spots.append(((WIDTH - 50, y, WIDTH - 14, y + 32), ("clear",)))
        y += 40
        found, rows = self.looks(), int((HEIGHT - y - 34) // ROW)
        at = listed("looks", len(found), y, rows, WIDTH - 12)
        for n, (look, words, whose) in enumerate(found[at:at + rows]):
            line = y + n * ROW
            text(left + 4, line + ROW / 2, words, ACCENT if look in own else INK, 330)
            text(left + 400, line + ROW / 2, whose, DIM, anchor="rm", face=small)
            self.spots.append(((left, line, left + 400, line + ROW), ("add", look)))
            button(WIDTH - 88, line - 1, "try", ("show", look), w=54)
        if not found:
            text(left + 4, y + ROW / 2, "Nothing like that", DIM)
        text(left, HEIGHT - 16, "Click a look to add it. Try shows it now. Esc closes.", DIM, 510, face=small)
        return img
