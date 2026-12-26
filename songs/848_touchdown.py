"""A landing capsule under a parachute. Scalloped apricot canopy on the top rails, slack cords down the posts, and a
scorched copper band that sways as it sinks through thin air streaming upward, over a red glow that widens as the ground
nears. The canopy burns down to embers on the way. The moment the bass lands, so does he: a white and copper flash along
the whole bottom edge, and within a beat bright green has run up all four posts and shut across the top. Then the new
earth wakes: green rings from the landing spot, shoots climbing the posts, a copper sunrise with turning rays, and
wind through grass. When the drums leave, it lifts off and sinks again somewhere else."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "6412118_To_A_New_Earth_Gramatik_Remix", "artist": "", "bpm": 109.95, "seconds": 429}
SWATCHES = {"canopy": "#ff9a4a", "copper": "#ff4708", "soil": "#a01606", "leaf": "#38ff3c", "air": "#ffe6c4"}
TAU = 2 * np.pi


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(1)
    front = (z > 0) & (axis != 2)
    near = np.where(front, 1.0, np.where((axis == 2) & (y < 0), 0.4, 0.12)).astype(np.float32)
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False), "x": x, "y": y, "near": near,
            "front": front.astype(np.float32), "post": (axis == 1).astype(np.float32),
            "roof": ((axis != 1) & (y > 0)).astype(np.float32), "floor": ((axis != 1) & (y < 0)).astype(np.float32),
            "along": np.where(axis == 2, z, x), "lane": g.lane.astype(np.float32), "wide": np.where(front, 1.0, 0.45).astype(np.float32),
            "path": np.where(axis == 1, y + 1, np.where(y > 0, 3 - np.abs(np.where(axis == 2, z, x)), 0)).astype(np.float32),
            "bass": 0.0, "bed": 0.0, "deepest": 0.02,
            "spots": [(np.hypot(x - at, 1 - z) + y + 1).astype(np.float32) for at in (0.0, -0.8, 0.8)],
            "fast": 0.0, "slow": 0.0, "peak": 0.05, "heard": 0.0, "landed": False, "land": 99.0, "count": 0,
            "calm": 0.0, "alt": 1.0, "down": 0.0, "t": 0.0, "goal": 0.0, "flow": 0.0, "kick": 0.0, "snare": 0.0,
            "began": 0, "notes": [], "spot": 0, "puff": 9.0}


def render(f, rgb):
    st, col = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st.update(fast=0.0, slow=0.0, heard=0.0, bass=0.0, bed=0.0, landed=False, land=99.0, calm=0.0, alt=1.0, down=0.0)
    alive = min(1.0, 4 * f.energy)
    paint = {name: np.zeros(len(rgb), np.float32) for name in SWATCHES}

    def add(name, much):
        paint[name] += much

    # How loud it really is, to know the moment the ground arrives
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else 0.3 * f.audio.level
    st["heard"] += beats
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.35))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 5.0))
    st["peak"] = max(st["slow"], st["peak"] * np.exp(-dt / 300))
    st["land"] += beats
    # The bass landing is the ground: low notes several times stronger than they've been lately
    low_now = 0.0
    if wave is not None and len(wave) >= 64:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 8
        low_now = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
    st["bass"] += (low_now - st["bass"]) * (1 - np.exp(-dt / 0.06))
    st["deepest"] = max(st["bass"], st["deepest"] * np.exp(-dt / 300))
    hit = st["bass"] > 2.2 * st["bed"] and st["bass"] > 0.22 * st["deepest"] and st["heard"] > 12
    st["bed"] += (st["bass"] - st["bed"]) * (1 - np.exp(-dt / (0.3 if st["bass"] > st["bed"] else 4.0)))
    arrive = hit or (st["fast"] > 1.6 * st["slow"] and st["fast"] > 0.75 * st["peak"] and st["heard"] > 24 and ear.beat)
    if (arrive or s.drop) and st["land"] > 24:
        st["landed"], st["land"], st["began"], st["calm"] = True, 0.0, ear.beats, 0.0
        st["count"] += 1
    st["calm"] = st["calm"] + beats if st["fast"] < 0.42 * st["peak"] else 0.0
    if not st["landed"] and st["heard"] > 110 and st["fast"] > 0.85 * st["peak"] and s.drive > 0.9 and st["alt"] < 0.2:
        st["landed"], st["land"], st["began"] = True, 0.0, ear.beats  # it never got louder, but it's down
        st["count"] += 1
    if st["landed"] and st["calm"] > 10:
        st["landed"], st["alt"] = False, 1.0
    st["alt"] = max(0.08, st["alt"] - beats / 72)
    goal = 1.0 if st["landed"] else 0.0
    st["down"] += (goal - st["down"]) * (1 - np.exp(-beats / (0.08 if goal else 2.0)))

    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.45)
    st["puff"] = 0.0 if ear.beat else st["puff"] + beats
    st["goal"] += (0.5 if ear.beat else 0.0) + 0.2 * beats
    st["flow"] += (st["goal"] - st["flow"]) * (1 - np.exp(-beats / 0.15))
    st["t"] += beats
    kick, snare, low, t = st["kick"], st["snare"], ear.rumble, st["t"]
    x, y, near, post, front = st["x"], st["y"], st["near"], st["post"], st["front"]
    up, down = (1 - st["down"]) * alive, st["down"] * alive

    if up > 0.01:
        beat = up * s.drive  # drums under the canopy
        high = -0.85 + 1.6 * st["alt"]
        over = y - high - 0.20 * np.sin(TAU * t / 8) * x
        gore = np.abs(np.sin(np.pi * 2.5 * st["along"]))
        ember = 0.22 + 0.78 * float(np.clip((st["alt"] - 0.15) / 0.3, 0, 1))  # it burns away as the ground nears
        wide = st["wide"]
        add("canopy", ember * st["roof"] * near * (gore > 0.62 - 0.35 * kick * s.drive) * (np.abs(st["along"]) < 0.35 + 0.8 * st["alt"]) * (0.60 * up * (0.8 + 0.2 * np.sin(TAU * t / 8))))
        cord = post * near * (over > 0.1)
        add("canopy", cord * ((st["lane"] < 0.3) * 0.28 * up + (np.abs(over - 1.6 * st["puff"]) < 0.13) * 0.8 * beat))
        add("air", cord * (over < 0.55) * (st["lane"] > 0.6) * (0.7 * snare * beat))
        add("copper", post * wide * np.clip((0.30 + 0.08 * kick - np.abs(over)) * 25, 0, 1) * (1.15 * up))
        rush = (0.9 * y - t * (0.25 + 0.2 * st["lane"]) + 7 * st["lane"]) % 1.0
        add("air", post * near * (over < -0.15) * (rush < 0.14) * (0.45 * up))
        close = 1 - st["alt"]
        add("soil", st["floor"] * near * (np.abs(st["along"]) < 0.5 + 0.5 * close) * ((0.6 + 0.3 * close + 0.3 * kick * s.drive) * up))

    if down > 0.01:
        gone, n = st["land"], st["count"]
        away = st["spots"][(n - 1) % 3]
        act = int((ear.beats - st["began"]) // 32 + n - 1) % 4
        add("soil", st["floor"] * near * (down * (0.35 + 0.55 * low)))
        if act == 0:  # rings of green from where it came down
            ring = (away * 0.9 - st["flow"] * 0.9) % 1.0
            add("leaf", near * (ring > 0.70 - 0.16 * low) * (down * (0.45 + 0.55 * kick)))
            add("copper", near * (ring < 0.10 + 0.14 * snare) * (down * (0.3 + 0.6 * snare)))
        elif act == 1:  # shoots: a notch a beat up the posts, then in along the roof until they meet
            grown = ((ear.beats - st["began"]) % 8 + 2 + min(1.0, st["puff"] * 5)) * 0.33
            tall = np.where(st["roof"] > 0, 2 + 1 - np.abs(st["along"]), y + 1)
            stem = (tall < grown) * (1 - st["floor"])
            leaves = ((tall * 4 + 0.5 * (st["lane"] > 0.5)) % 1) < 0.45 + 0.25 * kick
            add("leaf", near * stem * leaves * (down * (0.5 + 0.45 * kick)))
            add("air", near * (np.abs(tall - grown) < 0.12) * (1 - st["floor"]) * down)
            add("canopy", near * stem * ~leaves * (0.9 * snare * down))
        elif act == 2:  # the sun comes up over it, and its rays go round a notch a beat
            rise = -1.2 + 1.5 * min(1.0, ((ear.beats - st["began"]) % 32) / 24)
            angle = np.arctan2(y - rise, x) / TAU
            ray = (angle * 9 - st["flow"]) % 1.0
            add("canopy", near * (ray < 0.30 + 0.15 * low) * (down * (0.4 + 0.6 * kick)))
            add("copper", near * (np.hypot(x, y - rise) < 1.02 + 0.10 * kick) * (y > -0.8) * (0.9 * down))
            add("leaf", st["floor"] * front * ((x * 4) % 1 < 0.2 + 0.6 * snare) * (0.8 * down))
        else:  # wind in the grass, and the empty capsule bouncing along on the kicks
            blade = (st["along"] * 1.4 + 0.6 * y - st["flow"]) % 1.0
            add("leaf", near * (blade < 0.28 + 0.16 * low) * (down * (0.45 + 0.45 * kick)))
            hop = np.hypot(x - 0.9 * np.sin(TAU * t / 16), y + 1 - 0.6 * min(1.0, 2 * st["puff"]) * (1 - min(1.0, st["puff"])))
            add("copper", front * (hop < 0.30) * (1.2 * down))
            add("air", st["roof"] * near * (blade > 0.8) * (0.9 * snare * down))
        if gone < 9:  # touchdown: the whole ground flashes, and green shuts round the frame inside a beat
            hold = min(1.0, 9 - gone)
            for sheet in paint.values():
                sheet *= 1 - hold
            wide = st["wide"]
            grown = st["path"] < 3.3 * gone
            gaps = (st["path"] * 2.0 - st["flow"]) % 1.0 < 0.92 - 0.38 * min(1.0, gone / 2) + 0.15 * kick
            add("leaf", grown * gaps * (1 - st["floor"]) * wide * (hold * (0.95 + 0.25 * kick)))
            add("air", (np.abs(st["path"] - 3.3 * gone) < 0.16) * (1 - st["floor"]) * wide * hold)
            add("air", st["floor"] * wide * (1.3 * np.exp(-gone / 0.45)))
            add("copper", st["floor"] * wide * (hold * (0.75 + 0.55 * kick)))

    # The hero: aloft each chord glints on the capsule's cords, on the ground each one is a flower
    if h.note:
        st["spot"] = (st["spot"] + 3) % 8
        st["notes"] = st["notes"][-3:] + [[0.0, st["spot"], 0.2 + 0.25 * h.pitch]]
    for note in st["notes"]:
        note[0] += beats
        glow = np.exp(-note[0] / 0.6)
        if glow < 0.05:
            continue
        if st["down"] > 0.5:
            at = (note[1] + 0.5) / 4 - 1
            mark = front * (np.abs(x - at) < note[2] * 0.6) * (np.abs(y) > 0.8)
        else:
            mark = front * post * (np.abs(y - 1 + 2 * note[0]) < note[2] * 0.6)
        add("air", mark * (1.1 * glow * alive * (0.5 + 0.5 * h.level)))
    rgb += np.stack(list(paint.values()), 1) @ np.stack([col[name] for name in paint])
