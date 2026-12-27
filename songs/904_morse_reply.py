"""A love note in Morse. LOVE FOR YOU is tapped out in warm rose along the front top rail, big dots
and dashes stepping from left to right, over and over, with everything else black. The line grows as
the song does: down the posts, then on round the cube. Each kick is the key going down, a hard arc
of rose sent out from the middle of the rail. The drop is the reply: I DO in gold along the bottom
rail, coming the other way, with gold arcs rising from it on the snares. The two talk over each
other, and where their arcs cross the frame turns white. In the breakdown only the note is left,
tapped slowly. After the second drop both messages swap rails and run at double speed."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love For You", "artist": "Kove", "bpm": 125.0, "seconds": 307}
SWATCHES = {"rose": "#ff2a5c", "gold": "#ffae00", "both": "#fff2e0", "ember": "#5a0618"}
MORSE = {"L": ".-..", "O": "---", "V": "...-", "E": ".", "F": "..-.", "R": ".-.", "Y": "-.--", "U": "..-",
         "I": "..", "D": "-.."}


def tape(words):
    """On and off units: a dot is one, a dash three, with proper Morse gaps."""
    out = []
    for word in words.split():
        for letter in word:
            for mark in MORSE[letter]:
                out += [1] * (3 if mark == "-" else 1) + [0]
            out += [0, 0]
        out += [0, 0]
    return np.array(out, np.float32)


def setup(cube):
    g = Place(cube)
    # One line of units: along the front rail left to right, then on down the posts or along the sides
    side = np.abs(g.x) > 0.72
    front = g.z > 0.72
    rail = front & ~side
    flat = np.where(front, (g.x + 1) / 2, 0)
    return {"hero": Hero("voice"), "score": Score(fade=True), "at": g,
            "rail": front, "side": side, "along": g.x.astype(np.float32), "bare": rail | front & (np.abs(g.y) > 0.72),
            "flat": flat, "note": tape("LOVE FOR YOU"), "reply": tape("I DO I DO"),
            "shade": np.where(g.z > 0.6, 1.0, np.where(g.z > -0.7, 0.75, 0.5)).astype(np.float32),
            "from_top": np.sqrt(g.x**2 + (g.y - 1) ** 2 + (0.8 * (g.z - 1)) ** 2).astype(np.float32),
            "from_low": np.sqrt(g.x**2 + (g.y + 1) ** 2 + (0.8 * (g.z - 1)) ** 2).astype(np.float32),
            "read": 0.0, "answer": 0.0, "top_arcs": [], "low_arcs": [], "work": 0.0, "press": 0.0,
            "grow": 0.0, "tap": 0.0, "talk": 0.0, "step": 0, "back": 0}


UNITS = 9.0  # marks across the front


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["top_arcs"].clear(), st["low_arcs"].clear()
        st.update(work=0.0, grow=0.0, talk=0.0, press=0.0, tap=0.0)
    alive = min(1.0, 3 * f.energy)
    playing = s.drive > 0.45
    phrase = f.track.phrase if f.track else None
    rising = bool(phrase and phrase.kind == "up" and f.energy > 0.2)  # going somewhere, even with the low end cut
    playing = playing or rising
    st["work"] += (float(playing) - st["work"]) * (1 - np.exp(-beats / 0.8))
    work = st["work"]
    storm = s.storm > 0.5 and s.since < 200
    talk = 1.0 if storm else 0.0
    st["talk"] += (talk - st["talk"]) * (1 - np.exp(-beats / (0.15 if talk else 3)))
    build = float(np.clip(1 - s.togo / 12, 0, 1))
    swap = storm and s.drops % 2 == 0
    st["press"] *= np.exp(-beats / 0.4)
    st["tap"] *= np.exp(-beats / 0.5)
    if h.note:
        st["tap"] = 1.0

    # The tape moves in steps, a unit at a time, with a quick snap between them
    rate = 4 if storm and s.drops % 2 == 0 else 2 if playing else 1  # units a beat
    st["read"] += beats * rate
    st["answer"] += beats * (rate if storm else 2)

    def snapped(v):
        whole = np.floor(v)
        return whole + min(1.0, (v - whole) / 0.35)

    read, answer = snapped(st["read"]), snapped(st["answer"])
    if s.drop:
        st["low_arcs"].append([0.0, 1.35])
        st["top_arcs"].append([0.0, 1.35])
        st["press"] = 1.0
    elif playing:
        if ear.beat:
            st["press"] = 1.0
            st["top_arcs"].append([0.0, 1.0])
        if ear.snap and (storm or ear.beats % 4 == 3):
            if not st["low_arcs"] or st["low_arcs"][-1][0] > 0.4:
                st["low_arcs"].append([0.0, 1.0 if storm else 0.6])
    # --- arcs, a hard rim that opens over the whole frame
    waves = []
    speed = 1.35 if storm else 1.0
    for arcs, gap in ((st["top_arcs"], st["from_top"]), (st["low_arcs"], st["from_low"])):
        total = np.zeros(g.n, np.float32)
        for arc in arcs:
            arc[0] += beats
            r = 0.15 + speed * arc[0]
            wide = (0.16 if storm else 0.13) * min(1.3, arc[1] + 0.1)
            total = np.maximum(total, (np.abs(gap - r) < wide) * np.float32(max(0.0, 1 - arc[0] / 1.7) * min(1.0, arc[1])))
        arcs[:] = [a for a in arcs if a[0] < 1.7][-4:]
        waves.append(total)
    if swap:
        waves.reverse()
    a, b = waves
    k = st["shade"] * alive * work * (1 - 0.85 * build) * (0.95 if storm else 0.6)
    rgb += (a * k)[:, None] * c["rose"].astype(np.float32)
    rgb += (b * k)[:, None] * c["gold"].astype(np.float32)
    rgb += (np.minimum(a, b) * k * 1.4)[:, None] * c["both"].astype(np.float32)
    rgb *= s.light

    # --- the tapes. A bare front rail at first, then the posts carry it on, then the sides
    st["grow"] = min(1.0, st["grow"] + beats / 32) if playing else max(0.0, st["grow"] - beats / 6)
    full = max(st["grow"], st["talk"]) * (1 - build)
    x = g.x
    top_y = np.where(st["side"], 1 - g.y, 0)  # how far down a post it has run
    low_y = np.where(st["side"], g.y + 1, 0)
    back = 1 - g.z
    drop_to = 0.30 + (0.68 * full if storm else 1.5 * full)

    def draw(mark, moved, sign, run, colour, light, side_on):
        # Marks enter at one end of the rail, cross it and run on along the posts and the sides
        spot = (x * sign + 1) / 2 * UNITS + (run + back) / 2 * UNITS * np.where(x * sign > 0, 1, -1)
        unit = np.floor(spot - moved).astype(int)
        part = (spot - moved) % 1.0
        on = mark[unit % len(mark)]
        nxt = mark[(unit + 1) % len(mark)]
        solid = on * ((part < 0.82) | (nxt > 0))
        here = (run < drop_to) & (back < 0.3 + side_on * 1.8)
        edge = run + np.where(st["side"], 0, 0)
        return (solid * here * light * st["shade"] * (edge < 2))[:, None].astype(np.float32) * colour

    line = s.hero_light * alive
    up, down = g.y > 0.72, g.y < -0.72
    top = up | st["side"]
    low = down | st["side"]
    beat = 0.62 + 0.38 * max(st["press"] * work, st["tap"] * (1 - 0.5 * work))
    ride = float(full > 0.5) if playing and not (storm and s.drops < 2) else 0.0
    one = draw(st["note"], read, 1, top_y if not swap else low_y, c["rose"], beat * line, ride)
    one *= (low if swap else top)[:, None]
    np.maximum(rgb, one, out=rgb)
    if st["talk"] > 0.02:
        crack = 0.55 + 0.45 * ear.crack
        two = draw(st["reply"], answer, -1, low_y if not swap else top_y, c["gold"], crack * line * st["talk"], ride)
        two *= (top if swap else low)[:, None]
        np.maximum(rgb, two, out=rgb)
    # A faint wire under the note, so the dark still has a line in it
    wire = up & st["rail"] & (~st["side"])
    rgb += (wire * 0.10 * line)[:, None].astype(np.float32) * c["rose"]
