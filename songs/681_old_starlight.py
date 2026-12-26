"""Old starlight: seven far-off stars, one in each corner but the eye, all flash at the same instant, and their
light travels in along the frame as thin blue-white dashes that arrive hours apart, dragging a red tail for their
age. The gaps close bar by bar, and at the drop every star lands on the same beat: dashes from the whole sky meet
in one corner, which bursts down its three edges. The riff is a star near by: a white corner with long hard spikes.
You always stand at the front: the light is caught in a front corner, each ray splashing blue there as it arrives,
and the four front stars are pulsars, two and two, that throw out blue spikes with the kick and red ones on the snare.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Zdarlight", "artist": "Digitalism", "bpm": 123.98, "seconds": 340}
SWATCHES = {"star": "#f2f8ff", "blue": "#3f8cff", "old": "#ff1230", "deep": "#1a1fd0"}
KNOBS = {"dash": Knob(1.0, 0.5, 2.5), "red shift": Knob(1.0, 0.0, 1.6)}
PADS = {"land": Pad("fire", "star"), "align": Pad("hold", "blue")}
AXES = (4, 2, 1)  # corner numbers differ by one of these along x, y, z
EYES = (7, 1, 5, 3)  # where the light is seen from: a front corner, a new one each time
LATE = np.array([0.0, 2.2, -1.5, 3.3, -2.7, 1.2, -3.6])  # beats each star is out of step
TRIP = 2.0  # beats for light to cross one edge


def setup(cube):
    at = Place(cube)
    c01 = np.array(cube.xyz01, np.float32)
    corner = np.array(cube.corner_xyz) > 0
    skies = []
    for e, eye in enumerate(EYES):
        far = np.abs(c01 - corner[eye].astype(np.float32))  # 0 at the eye, along each axis
        roads = []
        for k, star in enumerate(x for x in range(8) if x != eye):
            diff = [j for j in range(3) if (star ^ eye) & AXES[j]]
            turn = (k + e) % len(diff)
            diff = diff[turn:] + diff[:turn]
            idx, away = [], []
            here = star
            for n, j in enumerate(diff):
                pixels, along = cube.route(here, here ^ AXES[j])
                idx.append(pixels), away.append(len(diff) - n - along)
                here ^= AXES[j]
            roads.append((np.concatenate(idx), np.concatenate(away).astype(np.float32), float(len(diff)), star))
        skies.append((roads, far.sum(axis=1).astype(np.float32)))
    spikes = []
    for a in range(8):
        parts = [cube.route(a, a ^ b) for b in AXES]
        spikes.append((np.concatenate([p for p, _ in parts]), np.concatenate([v for _, v in parts]).astype(np.float32)))
    return {"hero": Hero("lead", 480, 1450), "score": Score(), "at": at, "skies": skies, "spikes": spikes,
            "grain": at.grain, "clock": 0.0, "gap": 1.0, "burst": 0.0, "wide": 0.0, "eye": 0, "near": 5, "nova": 0.0,
            "size": 0.6, "step": 0, "old": 1.0, "seen": 0.0, "bar": 0, "tick": 0, "pulse": 0.0, "echo": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = dt / s.span
    if f.discontinuity:
        st.update(burst=0.0, nova=0.0, wide=0.0)

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))
        return st[name]

    alive = min(1.0, 4 * f.energy)
    going = s.drive > 0.5
    chorus = s.drops > 0 and going and s.storm > 0.45
    # How far out of step the stars are. It closes bar by bar, faster when a drop is near
    if s.drop or f.pad["land"].pressed:
        st["gap"], st["clock"], st["burst"], st["wide"] = 0.0, 0.0, 1.0, 1.0
    elif chorus or f.pad["align"].held:
        st["gap"] = max(0.0, st["gap"] - beats / 16)
    elif s.togo < 32:
        st["gap"] = min(st["gap"], s.togo / 32)
    elif s.calm > 2:
        ease("gap", 1.0, 6.0)
    else:
        st["gap"] = max(0.35, st["gap"] - beats / 100)

    # The clock holds to the beat: 8 beats from flash to flash, 4 in the chorus, 2 late in it
    act = (s.scene + max(0, s.drops - 1)) % 4 if chorus else -1
    loop = (4.0, 2.0, 4.0, 2.0)[act] if chorus else 8.0
    before = st["clock"]
    way = 0 if f.freeze else 1
    clock = before + beats * way
    if ear.beat and way:
        near = np.round(clock)
        clock += (near - clock) * 0.5 if abs(near - clock) < 0.35 else 0
    st["clock"] = clock
    landed = np.floor(clock / loop) > np.floor(before / loop) or s.drop
    if landed:
        st["bar"] += 1
        if st["gap"] < 0.2:
            st["burst"] = 1.0
        if st["bar"] % (4 if chorus else 2) == 0:
            st["eye"] = (st["eye"] + 1) % len(EYES)
    st["burst"] *= np.exp(-beats / 0.8)
    st["wide"] *= np.exp(-beats / 2.5)
    ease("old", 0.45 if chorus else 1.0, 2.0)

    # --- the pulsars: two front stars across from each other on one kick, the other two on the next
    if ear.beat:
        st["tick"], st["pulse"] = st["tick"] + 1, 1.0
    if ear.snap:
        st["echo"] = 1.0
    st["pulse"] *= np.exp(-beats / 0.55)
    st["echo"] *= np.exp(-beats / 0.4)
    tight = float(np.clip(s.togo / 16, 0.15, 1))  # they shrink to points as a drop comes near
    beat_on = s.drive * alive * tight
    pair = ((7, 1), (3, 5))[st["tick"] % 2]
    for star in (1, 3, 5, 7):
        mine = star in pair
        much = (st["pulse"] if mine else st["echo"]) * beat_on
        if much > 0.05:
            pix, along = st["spikes"][star]
            reach = (0.16 + (0.34 if chorus else 0.24) * much) * f.size
            ray = ((along < reach) * min(1.0, 1.3 * much) * (0.75 if mine else 0.6)).astype(np.float32)
            tint = c["blue"] if mine else c["old"]
            rgb[pix] = np.maximum(rgb[pix], ray[:, None] * tint.astype(np.float32))

    # --- light on its way in. One eye, or two that face each other
    eyes = [st["eye"]] if act not in (2, 3) else [st["eye"], (st["eye"] + 1) % len(EYES)]
    dash = f.knob["dash"] * f.size * (0.17 + 0.05 * going + 0.10 * st["wide"])
    tail = 0.14 + 0.38 * st["old"] * f.knob["red shift"]
    speed = 1 / TRIP if not chorus else 1.0
    power = alive * (0.65 + 0.35 * going) * (1 - 0.45 * h.shine)
    head_col, tail_col = c["star"] * 0.55 + c["blue"] * 0.45, c["old"]
    few = 7 if s.drops else int(np.clip(4 + s.opened // 10, 4, 7))  # the sky fills up star by star
    if not going and s.drops:
        few = 5
    lane = loop * speed  # edges between one dash and the next on the same road
    if going and lane > 3:
        lane /= 2
    for sky in eyes:
        roads = st["skies"][sky][0]
        for k, (idx, away, long, star) in enumerate(roads[::-1][:few]):
            phase = clock - st["gap"] * LATE[k]
            left = (-phase % loop) * speed  # edges still to go before it lands
            d = (away - np.float32(left)) % np.float32(lane)  # behind the head is further away
            line = d < dash
            red = np.where(line | (d >= dash + tail), 0, 1 - (d - dash) / tail) * 0.75 * st["old"]
            lit = np.flatnonzero(line | (red > 0.02))
            shade = line[lit, None] * head_col + red[lit, None] * tail_col
            rgb[idx[lit]] = np.maximum(rgb[idx[lit]], (shade * power).astype(np.float32))
            if going:  # it splashes where it lands
                splash = np.exp(-((-left) % lane) / speed / 0.5) * alive * tight
                if splash > 0.1:
                    pix, along = st["spikes"][EYES[sky]]
                    on = pix[along < 0.12 + 0.30 * splash]
                    rgb[on] = np.maximum(rgb[on], (head_col * 0.8 * splash).astype(np.float32))
        # every star flashes together, long before its light gets here
        flash = max(0.0, 1 - (clock % loop) / 0.6) * (0.8 if not going else 0.45)
        if flash > 0.02:
            for idx, away, long, star in roads[::-1][:few]:
                pix, along = st["spikes"][star]
                on = pix[along < 0.07]
                rgb[on] = np.maximum(rgb[on], (c["blue"] * flash * alive).astype(np.float32))
        # landing: the eye bursts, a hard front that runs back up its edges
        b = st["burst"]
        if b > 0.03 and (chorus or s.since < 8):
            away = st["skies"][sky][1]
            reach = 0.22 + 0.72 * b / len(eyes) ** 0.5
            blaze = (away < reach) * (1.0 * b) + ((away >= reach) & (away < reach + 0.05)) * min(1.0, 2 * b)
            if st["wide"] > 0.05:  # the first landing of a drop also sends one thin ring back out to the stars
                front = 3.3 * (1 - st["wide"])
                blaze = np.maximum(blaze, (np.abs(away - front) < 0.09) * min(1.0, 1.6 * st["wide"]))
            tint = c["blue"] * 0.75 + c["star"] * 0.25
            rgb += (blaze * alive * (1 - 0.35 * h.shine))[:, None].astype(np.float32) * tint

    # --- between landings, in a breakdown: a deep sky, one speck in a hundred, twinkling slowly
    ease("seen", (1 - s.drive) * alive if s.calm > 3 else 0.0, 3.0)
    if st["seen"] > 0.03:
        speck = (st["grain"] < 0.025 + 0.06 * (g.z > 0.5)) * np.square(np.sin(np.pi * (st["grain"] * 4000 + clock / 16)))
        rgb += (speck * 0.7 * st["seen"])[:, None].astype(np.float32) * c["deep"] * 1.4
    rgb *= s.light

    # --- the riff: a star close by. A new corner for every phrase of four notes, spikes as long as the note is loud
    if h.note:
        st["step"] += 1
        st["nova"], st["size"] = 1.0, 0.35 + 0.35 * h.pitch
        n = st["step"] // 4
        first = EYES[(n * 3 + 1) % len(EYES)]
        st["near"] = first ^ AXES[n % 2] if st["step"] % 2 else first  # always on the front
    st["nova"] = max(st["nova"] * np.exp(-beats / 0.45), 0.55 * h.level * h.shine)
    if st["nova"] > 0.03:
        pix, along = st["spikes"][st["near"]]
        reach = st["size"] * (0.35 + 0.65 * st["nova"])
        ray = (along < reach) * np.clip(1.15 - 0.6 * along / reach, 0, 1) * min(1.0, 1.4 * st["nova"])
        ray = (ray * s.hero_light)[:, None].astype(np.float32)
        rgb[pix] = rgb[pix] * (1 - ray) + ray * c["star"]
