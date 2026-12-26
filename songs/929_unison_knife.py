"""Seven voices almost in tune, then a knife.

Seven thin sheets of cold turquoise slide across the cube at nearly the same speed. Where two pass
through each other they beat and flare pale, like detuned saws. Each note of the synth wakes one of
them. The build pulls all seven together until they're nearly one line.

At the drop they are one line: a white blade across the whole front. Every beat it swings to a new
angle, the wedge it cuts through stays lit behind it, and one side falls into blue slices. Then it
falls like a guillotine, then two blades work as scissors. The growl of the bass saws teeth into every cut. The second
drop swaps the order and draws blood: every other cut is red.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Unison - Knife Party Remix", "artist": "Porter Robinson", "bpm": 110.0, "seconds": 298}
SWATCHES = {"turquoise": "#00c8c0", "deep": "#0050b8", "steel": "#eafcff", "blood": "#ff0a1e"}
SWINGS = np.array([0.62, -0.95, 1.15, -0.55, 0.8, -1.25, 0.5, 1.05])  # radians, one for each beat


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("lead", 320, 900), "bass": Hero("bass"), "score": Score(), "at": at,
        "x": at.x.astype(np.float32), "y": at.y.astype(np.float32), "z": at.z.astype(np.float32),
        "lean": (0.97 * at.y + 0.17 * at.x + 0.10 * at.z).astype(np.float32),
        "near": np.where(at.z > -0.7, 1.0, 0.6).astype(np.float32),
        "slide": 0.0, "tune": 1.0, "wake": np.zeros(7), "voice": 0,
        "angle": 0.35, "old": -0.5, "to": 0.35, "cut": 9.0, "cuts": 0, "saw": 0.0, "snap": 0.0, "kick": 0.0,
        "floor": 0, "sure": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    x, y, z, near = st["x"], st["y"], st["z"], st["near"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st["cut"], st["tune"] = 9.0, 1.0
    alive = min(1.0, 3 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    sure = bool(s.drops and song and song.phrase.kind == "chorus" and f.energy > 0.2)   # a chorus that thins out is still one
    st["sure"] += (sure - st["sure"]) * (1 - float(np.exp(-beats / 0.3)))
    knife = max(float(np.clip((s.storm - 0.6) / 0.25, 0, 1)), min(1.0, 1.02 * st["sure"]))
    fell = float(np.exp(-beats / 0.45))
    st["kick"] = max(st["kick"] * fell, float(ear.kick or ear.beat) * s.drive)
    st["snap"] = max(st["snap"] * fell, float(ear.snap))

    # --- seven lines ------------------------------------------------------------------
    if knife < 0.99:
        # 1 is out of tune, 0 is unison. The last eight bars pull them together.
        goal = float(np.clip(s.togo / 30, 0.05, 1)) if s.togo < 90 else 1.0
        st["tune"] += (goal - st["tune"]) * (1 - np.exp(-beats / 1.5))
        tune = st["tune"]
        st["slide"] += way * beats * (0.05 + 0.035 * s.drive + 0.06 * st["kick"] + 0.10 * (1 - tune))
        st["wake"] *= np.exp(-beats / 0.9)
        if h.note:
            st["voice"] = (st["voice"] + 3) % 7
            st["wake"][st["voice"]] = 1.0
        elif h.on:
            st["wake"][st["voice"]] = max(st["wake"][st["voice"]], 0.85)
        many = np.zeros_like(x)
        wide = 0.040 + 0.025 * st["kick"] + 0.02 * (1 - tune)
        for i in range(7):
            off = i - 3
            # each has its own speed, so they drift through each other and never settle
            place = 0.98 * np.sin(st["slide"] * (1 + 0.045 * off * tune) * 2.2 + off * 0.85 * tune)
            thick = wide * (1 + 0.9 * st["wake"][i])
            line = np.clip((float(thick) - np.abs(st["lean"] - float(place + 0.02 * off))) * 40 + 0.5, 0, 1)
            many += line * float(0.42 + 0.75 * st["wake"][i])
        flare = np.clip(many - 0.85, 0, 1)
        power = float(alive * (1 - knife)) * near
        rgb += (c["turquoise"] * (np.minimum(many, 1.0) * power)[:, None]
                + c["steel"] * (flare * 0.8 * power)[:, None])
        # the snare ticks the corners of the line-up, blue and low
        if st["snap"] > 0.05:
            tick = f.cube.corners & (np.abs(y) > 0.7)
            rgb[tick] += c["deep"] * float(0.55 * st["snap"] * s.drive * alive * (1 - knife) * min(1, s.togo / 4))

    # --- one knife ----------------------------------------------------------------------
    if knife > 0.01:
        second = s.drops >= 2
        scene = ((1, 0, 2, 0) if second else (0, 1, 0, 2))[s.scene % 4]
        st["cut"] += beats
        if s.drop or ear.beat and st["cut"] > 0.4:
            st["cut"], st["old"] = 0.0, st["to"]
            st["cuts"] += 1
            st["to"] = st["to"] + way * float(SWINGS[st["cuts"] % 8])
            st["floor"] = (st["floor"] + 1) % 4
        quick = 1 - (1 - min(1.0, st["cut"] / 0.28)) ** 3
        glow = float(0.55 + 0.45 * np.exp(-st["cut"] / 0.5))
        red = second and st["cuts"] % 2 == 0
        flesh = c["blood"] if red else c["turquoise"]
        st["saw"] += way * beats * (0.5 + 2.0 * bass.level)
        bite = float(np.clip(bass.level * 1.3 - 0.2, 0, 1))
        if scene == 0:
            # it swings about a point in front, and the wedge it went through is open
            px, py = 0.22 * np.sin(st["cuts"] * 2.4), 0.22 * np.cos(st["cuts"] * 1.7)
            u, v = x - float(px), y - float(py) + 0.10 * z
            now = st["old"] + (st["to"] - st["old"]) * quick
            a = v * float(np.cos(now)) - u * float(np.sin(now))
            b = v * float(np.cos(st["old"])) - u * float(np.sin(st["old"]))
            along = u * float(np.cos(now)) + v * float(np.sin(now))
            opened, blade = (a * b) < 0, np.abs(a)
            away = a * (1 if st["cuts"] % 2 else -1)
        elif scene == 1:
            # a guillotine: four falls to a bar, each leaves its slab, and slabs shift apart
            top = 1.05 - 0.52 * st["floor"]
            edge = top - 0.52 * quick
            opened = (y < top - 0.04) & (y > edge)
            blade, along = np.abs(y - float(edge) + 0.12 * x), x
            away = y - float(edge)
        else:
            # scissors: two blades close on each beat and snap shut on the snare
            wide = 0.12 + 0.75 * float(np.clip(1 - st["cut"] / 0.8, 0, 1)) + 0.25 * st["snap"]
            tilt = st["to"] * 0.5
            u, v = x * float(np.cos(tilt)) + y * float(np.sin(tilt)), y * float(np.cos(tilt)) - x * float(np.sin(tilt))
            a, b = v - float(wide) * u, v + float(wide) * u
            opened, blade, along = (a * b) < 0, np.minimum(np.abs(a), np.abs(b)), u
            away = np.abs(v) - float(wide) * np.abs(u)
        # one side of the cut falls into slices that shift apart, and the bass opens the gaps
        away = away - float(0.10 * quick + 0.08 * bite)
        slices = (away > 0) & ((away * 2.4 % 1.0) < 0.80 - 0.30 * bite)
        shade = c["blood"] * 0.55 if second and st["cuts"] % 4 == 1 else c["deep"] * 0.85 + c["turquoise"] * 0.15
        rgb += shade * (slices * ~opened * near * float(knife * alive * (0.70 + 0.30 * st["kick"])))[:, None]
        # the bass saws teeth into what was cut
        teeth = ((along * 2.5 + float(st["saw"])) % 1.0) < 1 - 0.40 * bite
        rgb += flesh * (opened * teeth * near * float(knife * alive * glow * (0.9 + 0.2 * bass.level)))[:, None]
        edge = np.clip((0.075 + 0.05 * float(st["kick"]) - blade) * 40 + 0.5, 0, 1) * float(knife * alive)
        rgb *= (1 - edge)[:, None]
        rgb += c["steel"] * (edge * near * 1.15)[:, None]
        # a sharp chip of light at the front corners on the snare
        if st["snap"] > 0.05:
            chip = f.cube.corners & (z > 0.6) & ((x * y > 0) == (st["cuts"] % 2 == 0))
            rgb[chip] = np.maximum(rgb[chip], c["steel"] * float(st["snap"] * knife * alive))
    rgb *= max(s.light, 0.8 * s.hero_light) if knife < 0.5 else 1.0
