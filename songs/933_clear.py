"""A pulse trace in a dim ambulance, and the disco record that restarts the heart.

The wireframe is the heart monitor. A thin green line runs round one square of the cube, and each time it
meets a post the pulse spikes up it: weak bumps at first, full height once the drums are in. The heart is
twelve rose bars that swell out from the middle of the edges on every kick. The singer is a pair of
mint-white hands on every rail, reaching in from the corners to press on it, as far as she sings loud.
Every eight bars the trace changes squares and hangs its spikes the other way up, and a blue beacon turns.

When the beat goes the heart stops: one flat green line, and two paddles charging up the front posts. At the
drop both front posts slam white, the shock runs in along the rails from both sides and meets in the middle,
and it leaves a fat rose heart behind it, with the trace leaping round the top. Then clear, again, every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Last Night A DJ Saved My Life - Haji & Emanuel Radio Mix", "artist": "Seamus Haji/KayJay/Haji & Emanuel",
        "bpm": 128.02, "seconds": 195}
SWATCHES = {"trace": "#12ff5a", "rose": "#ff1f62", "blood": "#8f0428", "hands": "#c8ffe6", "steel": "#f4fbff",
            "beacon": "#0c3cff"}


def setup(cube):
    g = Place(cube)
    # Distance round the square, 0 to 4 edges: along the front, then right, back and left
    x, z = g.x, g.z
    side = np.argmax(np.stack((z, x, -z, -x)), axis=0)
    lap = np.choose(side, ((x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2, 3 + (z + 1) / 2))
    post = np.where(x > 0, np.where(z > 0, 1, 2), np.where(z > 0, 0, 3))
    rail = ~g.post & (g.up > 0.86) | ~g.post & (g.up < 0.14)
    upright = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": g, "lap": lap.astype(np.float32), "which": post,
            "rail": rail, "upright": upright, "front": z > 0.7,
            "arm": g.arm.astype(np.float32), "head": 0.0, "crossed": np.full(4, 9.0), "tall": np.full(4, 0.2),
            "kick": 0.0, "snare": 0.0, "beat": 0.0, "turn": 0.0, "clear": 99.0, "scene": 0, "charge": 0.0, "pump": 0.0}


def render(f, rgb):
    h, g, st, c = f.state["hero"], f.state["at"], f.state, f.colour
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["crossed"][:] = 9.0
        st["clear"], st["charge"], st["kick"] = 99.0, 0.0, 0.0
    alive = min(1.0, 4 * f.energy)
    drive, storm = s.drive, s.storm
    st["kick"] = 1.0 if s.ear.kick or s.ear.beat and drive > 0.5 else st["kick"] * np.exp(-beats / 0.38)
    st["snare"] = 1.0 if s.ear.snap else st["snare"] * np.exp(-beats / 0.3)
    st["pump"] += (drive - st["pump"]) * (1 - np.exp(-beats / 1.5))
    pump = st["pump"]
    up, rail, arm, upright = g.up, st["rail"], st["arm"], st["upright"]

    # Clear! On the drop, and again whenever the chorus moves on
    st["clear"] += beats
    if s.scene != st["scene"]:
        if storm > 0.6 and s.since > 8:
            st["clear"] = 0.0
        st["scene"] = s.scene
    if s.drop:
        st["clear"], st["charge"] = 0.0, 0.0
    clear = st["clear"]
    scene = s.scene % 4
    hang = storm > 0.5 or scene % 2 == 1  # the trace is on the top square, spikes down

    # --- the ambulance: one blue beacon turning, low light ----------------------------------------
    st["turn"] = (st["turn"] + beats / 8) % 1.0
    off = np.abs((g.around - st["turn"]) % 0.5 - 0.25)
    rgb += c["beacon"] * (((off < 0.021) & (g.up > 0.76)) * (0.42 - 0.12 * storm) * alive)[:, None]

    # --- the heart: hard-ended bars that swell from the middle of the edges ------------------------
    size = pump * (0.105 + 0.07 * storm + (0.25 + 0.07 * s.ear.rumble) * st["kick"])
    inner = arm - (1 - size)
    body = np.clip(inner * 26, 0, 1) * (pump > 0.05)
    rim = np.clip(1 - np.abs(inner - 0.05) * 14, 0, 1) * (pump > 0.05)
    # The ECG and the pulse belong to opposite squares. Reserve the back
    # for a narrow counterpulse every other eight, with air between beats.
    chest = st["front"] | ((g.z < -.74) & (s.ear.beats // 8 % 2 == 1))
    body *= chest
    rim *= chest
    warm = (0.45 + 0.30 * storm + 0.35 * st["kick"]) * alive
    rgb += (c["blood"] + (c["rose"] - c["blood"]) * min(1.0, 0.35 + 0.8 * storm + 0.3 * st["kick"])) * (body * warm)[:, None]
    rgb += c["rose"] * (rim * 0.7 * alive * pump)[:, None]

    # --- the shock -------------------------------------------------------------------------------
    if clear < 7:
        reach = clear * 1.05
        jag = 0.10 + 0.07 * np.sin(61 * arm + 40 * clear) * np.sin(23 * g.lane + 9 * clear)
        spark = (np.abs(arm - reach) < jag) * rail * (clear < 1.15)
        after = (arm < reach) * rail * np.exp(-clear / 2.6)
        rgb += c["rose"] * (after * 0.95)[:, None]
        rgb += c["steel"] * (spark * 1.2)[:, None]
    rgb *= s.light

    # --- the trace: thin and flat, and a spike whenever it meets a post ------------------------------
    pace = 1.0 if drive > 0.4 else 0.5
    was, st["head"] = st["head"], (st["head"] + beats * pace) % 4.0
    st["crossed"] += beats
    if int(was) != int(st["head"]):
        for i in (int(st["head"]) % 4, (int(st["head"]) + 2) % 4):  # two dots, half a lap apart
            st["crossed"][i] = 0.0
            st["tall"][i] = 0.07 + 0.12 * alive + pump * (0.42 + 0.36 * max(h.level, storm))
    rise = 1 - up if hang else up
    level = rise < (0.13 if storm < 0.5 else 0.16)
    behind = (st["head"] - st["lap"]) % 2.0
    tail = np.exp(-behind / (0.32 + 0.14 * storm)) * (behind < 0.58 + 0.26 * storm)
    line = level * tail * rail
    age, tall = st["crossed"][st["which"]], st["tall"][st["which"]]
    tip = tall * np.minimum(1.0, age / 0.2 + 0.1)
    spike = upright * (rise < tip) * (rise > tip - 0.39) * (age < 0.85) * np.exp(-age / 0.62)
    point = upright * (np.abs(rise - tip) < 0.05) * np.exp(-age / 0.6)
    dot = level * rail * (behind < 0.09)
    green = (0.75 + 0.35 * storm) * alive * (0.25 + 0.75 * s.hero_light)
    if s.togo < 1.2 and s.calm > 10:
        green *= 0.15
    if clear < 1:
        green *= clear
    rgb *= (1 - 0.75 * np.clip(spike + (level * rail) * 0.8, 0, 1))[:, None]
    rgb += c["trace"] * ((line * 0.8 + spike) * green)[:, None]
    rgb += c["steel"] * ((dot + point) * green)[:, None]

    # --- the singer's hands: from both ends of the rails on the heart's own square ----------------------
    press = 0.52 * h.level * min(1.0, 0.35 + h.shine)
    own = rail & ~level & (rise > 0.5) & (st["front"] | (g.x * (1 - 2 * (scene % 2)) > 0.88))
    hands = own * (arm < press) * (arm > press - 0.26) * (0.95 * st["front"] + 0.40 * ~st["front"])
    rgb += c["hands"] * (hands * alive * s.hero_light * (0.45 + 0.5 * h.level))[:, None]
    # and the claps snap a white bracket onto the front posts
    clamp = upright * st["front"] * (np.abs(up - 0.5) < 0.11) * st["snare"] * pump
    rgb += c["steel"] * (clamp * 0.8 * alive)[:, None]

    # --- paddles: charging up the front posts, then both at once ---------------------------------------
    want = min(1.0, s.calm / 20) if drive < 0.4 and s.opened > 8 else 0.0
    st["charge"] += (want - st["charge"]) * (1 - np.exp(-beats / 0.8))
    if st["charge"] > 0.02 and clear > 7:
        bars = upright * st["front"] * (np.abs(up - 0.5) < 0.42 * st["charge"])
        hum = 0.30 + 0.12 * np.sin(f.t * 5 * (1 + st["charge"]))
        rgb += c["steel"] * (bars * hum * s.light * alive)[:, None]
    if clear < 5:
        slam = np.exp(-max(0.0, clear - 0.5) / 0.9)
        rgb += c["steel"] * (upright * (st["front"] + 0.35 * ~st["front"]) * slam * 1.2)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
