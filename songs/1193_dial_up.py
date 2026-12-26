"""A picture arriving down a phone line in 1996. A white scan line paints a face across the front of the
cube a row at a time, in chunky teal and salmon blocks, stopping to squeal between rows, while two noisy
zigzags on the back posts argue about speed and somebody lifts the kitchen extension and wipes out half.
The drop is broadband: the blocks rain down and stack up at once, the face winks, and a body slides out
behind it. Later it sharpens like a loading photo, pours down the wire, and on every second drop it calls
a friend on the next side of the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dial - Up", "artist": "Lenny Kiser", "bpm": 125, "seconds": 299}
SWATCHES = {"teal": "#00c9b8", "salmon": "#ff5a48", "line": "#f2ffff", "ink": "#083a66", "butter": "#ffc04a"}
KNOBS = {"squeal": Knob(1.0, 0, 1.5), "picture": Knob(0.9, 0.2, 1.2)}
PADS = {"pick up": Pad("fire", "salmon"), "wink": Pad("fire", "teal")}
N = 14  # the picture is this many blocks each way


def portrait(rng):
    """Teal hat with a salmon band, pink cheeks, a butter smile, and blocks lost on the way."""
    teal, salmon, ink, butter = (np.array(v, np.float32) for v in
                                 ((0, .72, .66), (1, .28, .20), (.02, .13, .30), (1, .62, .16)))
    img = np.zeros((N, N, 3), np.float32)
    img[:2] = teal
    img[1, ::3] = salmon                      # the hat band
    img[2:5] = ink
    img[2:4, :2] = img[2:4, -2:] = butter     # an eye in each top corner
    img[5:9] = salmon
    img[9:11] = teal
    img[11:] = salmon
    img[12, 2:-2] = butter                    # the mouth
    img[13, 2:-2] = teal
    return img * rng.choice([0.25, 0.7, 1.0, 1.0], (N, N, 1)).astype(np.float32)


def setup(cube):
    at, rng = Place(cube), cube.rng
    img = portrait(rng)
    screens = []
    for near, across in ((at.z, at.x), (at.x, -at.z)):  # the front, and the side next to it
        idx = np.flatnonzero(near > 0.76)
        col = np.clip((across[idx] + 1) / 2 * N, 0, N - 1e-3)
        row = np.clip((1 - at.y[idx]) / 2 * N, 0, N - 1e-3)
        screens.append({"idx": idx, "col": col, "row": row, "c": col.astype(int), "r": row.astype(int)})
    # The same picture at 2, 4 and 7 blocks across, for when it's still loading. Each block takes one colour.
    rough = []
    for size in (2, 4, 7):
        pick = (np.arange(N) * size // N * N / size + N / size / 2).astype(int)
        rough.append(np.maximum(img[pick][:, pick], 0.12))
    depth = np.flatnonzero((np.abs(at.x) > 0.7) & (np.abs(at.y) > 0.7) & (np.abs(at.z) < 0.78))
    back = [np.flatnonzero(at.post & (at.z < -0.6) & (at.x * way > 0)) for way in (-1, 1)]
    zig = [8.0 * at.y[i] + 16 * np.abs((at.x[i] + 1.3 * at.z[i]) * 2.6 % 1 - 0.5) for i in back]
    far = np.flatnonzero(at.z < -0.76)
    far_c = np.clip((at.x[far] + 1) / 2 * N, 0, N - 1e-3).astype(int)
    far_r = np.clip((1 - at.y[far]) / 2 * N, 0, N - 1e-3).astype(int)
    return {"hero": Hero("lead", 380, 1400), "score": Score(), "at": at, "img": img, "rough": rough,
            "screens": screens, "depth": depth, "back": back, "zig": zig, "zigs": [0.0, 0.0],
            "far": far, "far_r": far_r, "far_c": far_c, "jit": rng.random(N).astype(np.float32),
            "row": 0.0, "lost": np.zeros((N, N), np.float32), "slices": [], "shut": 0.0, "scan": 0.0,
            "scan_row": 3.0, "talk": 0, "lift": 9.0, "slip": 0.0, "ghost": [], "beats": 0, "packets": 0.0, "fuzz": rng.random((64, N, N))}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["row"], st["slices"], st["scan"], st["lift"] = 0.0, [], 0.0, 9.0
        st["lost"][:], st["slip"], st["ghost"] = 0, 0.0, []
    alive = min(1.0, 5 * f.energy)
    storm = s.storm > 0.4 and s.drops > 0
    second = s.drops > 0 and s.drops % 2 == 0
    if s.drop:
        st["lost"][:], st["slices"], st["row"] = 0, [], 0.0
    if ear.beat:
        st["beats"] += 1
        st["talk"] ^= 1
        # Somebody picks up the kitchen extension, every eight bars of waiting
        if not storm and st["beats"] % 24 == 16:
            st["lift"] = 0.0
    if f.pad["pick up"].pressed:
        st["lift"] = 0.0
    if st["lift"] == 0.0:
        side = int(f.cube.rng.integers(2)) * (N // 2)
        st["lost"][:, side:side + N // 2] = 1.0
    st["lift"] += step
    st["lost"] *= np.exp(-step / 7.0) if storm else 1.0
    fuzz = st["fuzz"][int(f.t * 7) % 64]

    pic = np.zeros((N, N, 3), np.float32)
    a, b = st["screens"]
    scene = s.scene % 4 if storm else -1

    if not storm:
        # --- Dialling. One row at a time, with a stop to squeal after each.
        st["row"] += step * alive / 1.8
        if st["row"] >= N + 2:
            st["row"] = 0.0
            st["lost"][:] = 0
        done = int(st["row"])
        head = min(1.0, (st["row"] - done) * 1.8) * N
        pic[:done] = st["img"][:done] * 0.62
        if done < N:
            pic[done, :int(head)] = st["img"][done, :int(head)]
            st["lost"][done, :int(head)] = 0  # what is sent again comes back
        gone = st["lost"] > 0.5
        pic[gone] = 0
        if st["lift"] < 1.5:
            pic[gone & (fuzz > 0.72)] = c["ink"] * 1.6
        # below the scan line there's only line noise, a few dim blocks that change on the beat
        hiss = st["fuzz"][st["beats"] % 64] > 0.80
        hiss[:done + 1] = False
        pic[hiss] = c["ink"]
        rgb[a["idx"]] += pic[a["r"], a["c"]] * (alive * k["picture"])
        if done < N:  # the scan line itself, white, thinner than a block
            on = (np.abs(a["row"] - done - 0.5) < 0.36) & (a["col"] < head) & (a["col"] > head - 5)
            rgb[a["idx"]] += c["line"] * (on * alive * 0.9)[:, None]
        # Two modems arguing, one a beat, one jumpier than the other
        for i, (idx, zig) in enumerate(zip(st["back"], st["zig"])):
            mine = st["talk"] == i
            st["zigs"][i] += step * (2.2 + 5 * i) * (1 if i else -1) * (0.25 + mine)
            wave = (zig + st["zigs"][i]) % 4 < 0.9
            rgb[idx] += c["salmon" if i else "teal"] * (wave * alive * (0.75 * mine + 0.10))[:, None]
    else:
        turn = st["talk"] if second else 0
        speak, listen = (b, a) if turn else (a, b)
        punch = 0.72 + 0.28 * ear.thump
        t = s.since
        if t < 3.0:
            # --- Broadband. Blocks rain down every column and stack from the bottom up.
            floor = N - t / 2.6 * N
            for scr in ((a, b) if second else (a,)):
                r, col = scr["row"], scr["c"]
                landed = scr["r"] >= floor
                rain = (r / 4 - 2.4 * t + st["jit"][col]) % 1 < 0.42
                tone = st["img"][scr["r"], scr["c"]]
                rgb[scr["idx"]] += tone * (landed * 1.0)[:, None]
                falls = np.where((col % 2 == 0)[:, None], c["teal"], c["salmon"])
                rgb[scr["idx"]] += falls * (~landed * rain * 1.0)[:, None]
                rgb[scr["idx"]] += c["line"] * ((np.abs(r - floor) < 0.35) * 0.9)[:, None]
        else:
            if scene in (0, 3):
                pic = st["img"].copy()
            elif scene == 1:   # sharpens over a bar, like a photo loading
                grain = ear.beats % 4
                pic = (st["rough"][grain] if grain < 3 else st["img"]).copy()
            else:              # pours in two rows a beat and is wiped each two bars
                st["packets"] += step
                full = int(st["packets"] * 2 % 16)
                pic[:full] = st["img"][:full]
                if full < N:
                    pic[full] = c["line"]
            if second:
                pic = pic[:, :, [1, 0, 2]] * (1.0, 0.75, 1.0)  # the friend's colours: magenta and green
            pic = np.maximum(pic - st["lost"][:, :, None], 0)
            # On the clap the line slips: every other band of rows jumps sideways and springs back
            if ear.snap:
                st["slip"] = 1.0
            st["slip"] *= np.exp(-step / 0.3)
            jump = int(round(4 * st["slip"]))
            if jump:
                bands = np.arange(N) // 3 % 2 == 0
                pic[bands] = np.roll(pic[bands], jump, axis=1)
                pic[~bands] = np.roll(pic[~bands], -jump, axis=1)
            # The wink: an eye shuts to one thin row
            if (ear.beat and ear.beats % 8 == 7) or f.pad["wink"].pressed:
                st["shut"] = 1.0
            st["shut"] = max(0.0, st["shut"] - step / 1.1)
            if st["shut"] > 0:
                pic[:5, -4:] = 0
                pic[3, -4:] = c["butter"]
            if scene == 3 and not second:  # one half here, the other half at the far end
                pic[:, (N // 2 if turn or ear.beats % 2 else 0):][:, :N // 2] = 0
            rgb[speak["idx"]] += pic[speak["r"], speak["c"]] * (punch * k["picture"])
            # The far end gets the same picture a beat late, dimmer, in every other pair of rows
            if ear.beat:
                st["ghost"] = st["ghost"][-1:] + [pic.copy()]
            if st["ghost"]:
                far = st["far"]
                late = st["ghost"][0][st["far_r"], st["far_c"]]
                rgb[far] += late * ((st["far_r"] // 2 + ear.beats) % 2 * 0.6)[:, None]
            if second:  # the one listening keeps just an eye open
                rgb[listen["idx"]] += (pic * 0.9)[listen["r"], listen["c"]] * (
                    (listen["r"] >= 2) & (listen["r"] < 4))[:, None]
        # --- The body: a slice of the picture slides away down the four long rails on each kick
        if ear.beat and t > 2.2 or s.drop:
            st["slices"] = st["slices"][-3:] + [[0.0, ear.beats % 2]]
        z = at.z[st["depth"]]
        for one in st["slices"]:
            one[0] += step
            gone = one[0] / (1.0 if scene == 2 else 1.6)
            if gone < 1.25:
                place = 0.85 - 1.8 * gone
                fill = (z > place) & (z < place + 0.55)
                rgb[st["depth"]] += c["teal" if one[1] else "salmon"] * (fill * 0.95)[:, None]
                if place < -0.72 and scene in (0, 3):  # and it lands on the back
                    far = st["far"]
                    ring = (np.abs(at.y[far]) < 0.72) if one[1] else (np.abs(at.y[far]) > 0.72)
                    rgb[far] += c["teal" if one[1] else "salmon"] * (ring * 0.55)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- The squeal, last: every tone is a white row right across the picture, as high as it sounds
    if h.note:
        st["scan"], st["scan_row"] = 1.0, float(np.round((1 - np.clip(h.pitch, 0, 1)) * (N - 1)))
    st["scan"] = max(st["scan"] * np.exp(-step / 0.35), 0.8 * h.level * h.on * (st["scan"] > 0.05))
    if st["scan"] > 0.04:
        scr = b if storm and second and st["talk"] else a
        # it stutters sideways as it's held
        teeth = (scr["col"] * 0.5 + int(f.t / s.span * 4) * 0.5) % 2 < 1.55
        on = (np.abs(scr["row"] - st["scan_row"] - 0.5) < 0.5) & teeth
        rgb[scr["idx"]] *= (1 - 0.9 * on)[:, None]
        rgb[scr["idx"]] += c["line"] * (on * st["scan"] * k["squeal"] * alive * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
