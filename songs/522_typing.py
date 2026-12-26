"""A chat window on the front face: a thin blue bubble with three fat typing dots on its rails, and messages
that scroll up the two front posts, theirs white on the left and yours blue on the right, one for each bass
note. Behind it stands a dark house whose rooms switch off one at a time, each nearer than the last. When the
music has died away only the dots are left. Then the message lands: everything is blood red, the front door
swings open and slams, a white blade crosses the face on the snares, and somebody is in every room in turn.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Internet Friends", "artist": "Knife Party", "bpm": 128.0, "seconds": 301}
SWATCHES = {"you": "#0a62ff", "them": "#d6ecff", "window": "#ff9a2a", "blood": "#ff0610", "blade": "#ffffff"}
LINES = 6


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.6
    rail = front & (np.abs(y) > 0.6) & (np.abs(x) < 0.86) & ~at.post & ~at.corner
    spot = np.clip(np.round(x / 0.6), -1, 1)
    # Eight rooms: behind and beside, each with a floor below and above, numbered from the farthest
    room = np.where(z < -0.45, 0, np.where(z < 0.6, 4, 99)) + 2 * (x > 0) + (y > 0)
    panes = np.where(np.abs(y) > 0.8, (np.where(np.abs(x) > 0.8, z, x) * 3.0) % 1.0, (y * 3.0) % 1.0) < 0.55
    return {"hero": Hero("bass"), "score": Score(fade=False), "at": at, "front": front,
            "edge": front & (np.maximum(np.abs(x), np.abs(y)) > 0.93) & ~(at.corner & (x + y > -1.5)),
            "side": (at.post | at.corner) * np.where(front, 1.0, np.where(z > 0, 0.6, 0.0)),
            "left": x < 0, "rail": rail, "dot": (spot + 1).astype(int), "off": np.abs(x - 0.6 * spot).astype(np.float32),
            "room": np.minimum(room, 9).astype(int), "panes": panes & (z < 0.6),
            "swing": np.arctan2(1 - z, x + 1.02).astype(np.float32), "flat": np.abs(y) > 0.8,
            "size": np.array([[0.9, 0.0], [0.0, 0.6], [0.0, 1.0], [0.5, 0.0], [0.0, 0.8], [1.0, 0.0], [0.7, 0.0], [0.0, 0.5]]),
            "slide": 0.0, "sent": 9.0, "beat": 0, "big": np.zeros(3), "gone": 0.0, "cut": 9.0, "slant": 1,
            "quick": 0.0, "slow": 0.0, "peak": 1e-3, "heard": 0.0, "open": 999.0, "was": 0.0, 
            "latch": False, "red": 0.0, "low": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(quick=0.0, slow=0.0, heard=0.0, open=999.0, was=0.0, latch=False, red=0.0, gone=0.0, low=0.0)
    alive = min(1.0, 3 * f.energy)
    on = max(s.drive, s.storm)

    # --- a big step up in loudness is a message landing
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.1 * f.audio.level
    st["quick"] += (loud - st["quick"]) * (1 - np.exp(-beats / 0.8))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / (12 if st["heard"] > 12 else 2)))
    st["peak"] = max(st["peak"] * np.exp(-dt / 400), st["quick"], 1e-3)
    st["heard"] += beats * (alive > 0.3)
    st["open"] = min(999.0, st["open"] + beats)
    weight = min(1.0, st["quick"] / st["peak"])
    jump = st["heard"] > 16 and st["quick"] > 1.27 * st["slow"] and weight > 0.85 and (ear.beat or ear.kick)
    fresh = st["open"] > 24  # it may step up twice
    if (jump or s.drop) and (fresh or st["open"] > 5 and st["quick"] > 1.25 * st["was"]):
        st["open"], st["was"] = 0.0, st["quick"]
        st["latch"] = True
    st["low"] = st["low"] + beats if on < 0.4 else max(0.0, st["low"] - 2 * beats)
    if st["low"] > 6 and st["open"] > 12:
        st["latch"] = False
    st["red"] += (st["latch"] - st["red"]) * (1 - np.exp(-beats / (0.05 if st["latch"] else 3.0)))
    red, calm = st["red"], 1 - on
    power = alive * (0.35 + 0.65 * weight) * (1 + 0.8 * red * np.exp(-st["open"] / 12)) * (0.72 + 0.28 * red)
    scene = int(st["open"] // 32) % 3 if st["open"] < 990 else 0

    you = c["you"] + (c["blood"] - c["you"]) * red
    them = c["them"] + (c["blood"] - c["them"]) * red

    # --- the bubble: a thin outline with cut corners and its tail bottom left
    rgb += you * (st["edge"] * power * (0.13 + 0.62 * ear.thump * on))[:, None]
    if red > 0.05:  # as it lands every line of the window is red at once
        rgb += c["blood"] * (st["front"] * red * alive * 0.95 * np.exp(-st["open"] / 9))[:, None]

    # --- the messages: every bass note sends one and pushes the rest up a line
    st["sent"] += beats
    if (h.note and st["sent"] > 0.45 or st["sent"] > 2.2) and on > 0.3 and alive > 0.3:
        st["sent"], st["slide"] = 0.0, 1.0
        new = 0.45 + 0.55 * f.cube.rng.random()
        me = f.cube.rng.random() < 0.5
        row = [[new, new]] if red > 0.5 else [[0.0, new]] if me else [[new, 0.0]]
        st["size"] = np.concatenate((row, st["size"][:-1]))
    st["slide"] *= np.exp(-beats / 0.12)
    pos = g.up * LINES * 0.999 + st["slide"]
    line = np.minimum(pos.astype(int), 7)
    q = pos - line
    size = st["size"][line, np.where(st["left"], 0, 1)]
    text = (q > 0.12) * (q < 0.12 + 0.80 * size) * st["side"]
    newest = np.where(line == 0, 1.0, 0.0) * np.exp(-st["sent"] / 0.6)
    glow = power * (0.12 + 0.88 * on) * (0.42 + 0.35 * h.level * on + 0.6 * newest)
    rgb += np.where(st["left"][:, None], them, you) * (text * glow)[:, None]

    # --- somebody is typing. Three dots, top and bottom, swelling in turn
    if ear.beat:
        st["beat"] += 1
    slow = 1 if on > 0.35 else 2
    now = (st["beat"] // slow) % (3 if red > 0.5 else 4)  # three dots, then a pause
    want = np.where(np.arange(3) == now, 1.0, 0.0)
    if red > 0.5 and scene == 2:
        want = np.full(3, ear.thump)
    st["big"] += (want - st["big"]) * (1 - np.exp(-beats / 0.14))
    big = st["big"][st["dot"]]
    r = 0.075 + (0.12 + 0.05 * on + 0.04 * red) * big
    dots = np.clip((r - st["off"]) / 0.02, 0, 1) * st["rail"]
    rgb += (c["them"] + (c["blood"] * 0.8 + 0.2 - c["them"]) * red) * (
        dots * alive * (0.28 + 0.62 * big) * (0.75 + 0.25 * weight))[:, None]

    # --- the house. With the beat a room goes every three beats, without it every six, and it stays dark
    if red < 0.5:
        st["gone"] = (st["gone"] + beats / 3) % 9.5 if on > 0.4 else min(9.0, st["gone"] + beats / 6)
        k = st["room"] - st["gone"]
        lamp = np.where(k > 0, 1.0, 0.0) * (st["room"] < 9)
        doomed = (k > 0) * (k <= 1)
        flick = 1.0 + 0.9 * ear.crack * on * doomed
        rgb += c["window"] * (st["panes"] * lamp * flick * alive * (1 - red) * (0.38 + 0.25 * on * weight) * np.where(g.z < -0.45, 1.0, 0.8))[:, None]
    else:  # and now he goes from room to room, always towards you
        st["gone"] = 0.0
        here = st["room"] // 2 == st["beat"] % 4
        step = max(0.0, 1 - 0.8 * f.audio.beat)
        rgb += c["blood"] * (here * power * step * on * 0.75)[:, None]

    # --- the front door: its light falls across floor and ceiling as it swings, and slams on the fourth beat
    if red > 0.05:
        t = st["open"] % 4
        wide = 1.6 * (1 - np.exp(-1.5 * t)) if t < 3.5 else 1.6 * max(0.0, 1 - 6 * (t - 3.5))
        spill = np.clip((wide - st["swing"]) * 9, 0, 1) * st["flat"]
        leaf = np.clip(1.5 - np.abs(st["swing"] - wide) / 0.06, 0, 1) * st["flat"]
        share = (1.0, 0.55, 0.75)[scene]
        rgb += c["blood"] * (spill * ((g.x * 3 + g.z * 3) % 1.0 < 0.6) * power * red * on * share * (0.40 + 0.35 * ear.thump))[:, None]
        rgb += c["blade"] * (leaf * power * red * on * 0.7)[:, None]

    # --- the blade
    st["cut"] += beats
    if ear.snap and on > 0.5 and red > 0.5 and st["cut"] > 0.9:
        st["cut"], st["slant"] = 0.0, -st["slant"]
    if st["cut"] < 0.9 and red > 0.5:
        along = (g.x * st["slant"] - g.y) * 0.5
        tip = -1.2 + 2.6 * min(1.0, st["cut"] / 0.45)
        gash = np.clip((tip - along) * 12, 0, 1) * np.exp(-np.maximum(tip - along, 0) / 0.35) * st["front"]
        rgb *= (1 - 0.8 * gash * np.exp(-st["cut"] / 0.4))[:, None]
        rgb += c["blade"] * (gash * np.exp(-st["cut"] / 0.4) * alive * 1.1)[:, None]
