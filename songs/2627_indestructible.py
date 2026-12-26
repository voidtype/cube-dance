"""The flight recorder: the one part that never breaks. A squat blaze-orange box sits across the foot of the front face
on a black sea, and slabs of cold slate wreckage come down on it. Every snare one of them hits the lid and snaps in
half. The box just pings, a thin white ring climbing the posts with the singer, brighter after every hit it takes.

Before the drop there's only its ember left. Then the whole fuselage lands: ribs all over the frame, bursting away
from the box along the edges with every kick, red hot near it and slate far out, and the box still there, pinging
double time. Later the wreckage closes in from both sides like a press, and then the sea goes over it all and the
pings swell into sonar. Nothing here ever puts the box out."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Indestructible (Disrupta Remix)", "artist": "Andy C Becky Hill Disrupta", "bpm": 174, "seconds": 226}
SWATCHES = {"blaze": "#ff5200", "hot": "#ff1c00", "tape": "#fff6e6", "slate": "#5f86a6", "ice": "#d6ecff",
            "sea": "#0430a0", "foam": "#1c9ad0"}
LID = -0.40


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    out = np.abs(x) + (y + 1) + (1 - z)  # how far along the frame from the box: 0 under it, 5 at the back of the roof
    dist = np.linalg.norm(cube.xyz - np.array([0, -1.3, 1.3], np.float32), axis=1)
    return {
        "hero": Hero("voice"), "score": Score(), "at": at, "out": out.astype(np.float32), "dist": dist.astype(np.float32),
        "deep": z > 0.30, "tape": ((np.abs(np.abs(x) - 0.42) < 0.09) | (np.abs(y + 0.62) < 0.05)).astype(np.float32),
        "side": np.abs(x), "ribs": np.zeros(cube.n, np.float32), "low": y < -0.8,
        "slab": 0.0, "halves": [], "hits": 0, "hurt": 0.0, "bump": 0.0, "pings": [], "ping_wait": 9.0, "shocks": [],
        "flow": 0.0, "tide": 0.0, "press": 0.0, "loud": 0.0, "tilt": 0.12, "land": 9.0,
    }


def _wreck(f, rgb, s, song, size, room):
    """Slabs coming down on the lid. The snare is the moment one hits."""
    c, at, beats = f.colour, s["at"], f.dt / song.span
    s["slab"] += beats / 2
    if song.ear.snap and s["slab"] > 0.35 and room > 0.3:
        s["halves"] = s["halves"][-2:] + [[0.0, s["tilt"]]]
        s["slab"], s["tilt"], s["hurt"] = 0.0, -s["tilt"], 1.0
        s["hits"] += 1
    fall = min(1.0, s["slab"]) ** 2
    y = 1.05 - (1.05 - LID - 0.24) * fall
    if room > 0.02:
        whole = np.abs(at.y - y - s["tilt"] * (1 - fall) * at.x) < 0.17
        rgb += c["slate"] * (whole * (0.25 + 0.55 * fall) * size * room * (np.abs(at.y) < 0.80 + 0.4 * (at.z > 0.8)))[:, None]
    for half in s["halves"]:
        half[0] += beats
    s["halves"] = [half for half in s["halves"] if half[0] < 1.8]
    for age, tilt in s["halves"]:
        # Two pieces: each jumps, tips over outwards and slides away towards the back
        y = LID + 0.20 + 0.75 * age * (1.8 - age)
        lean = at.y - y + (0.9 * age + tilt) * (s["side"] - 0.75)
        piece = (np.abs(lean) < 0.16) & (s["side"] > 0.10 + 0.40 * age) & (at.z < 1.4 - 0.8 * age) & (at.z > 0.6 - 1.2 * age)
        fade = (1 - age / 1.8) ** 0.6
        rgb += (c["slate"] + (c["ice"] - c["slate"]) * np.exp(-age / 0.25)) * (piece * fade * size)[:, None]


def render(f, rgb):
    s, c, at = f.state, f.colour, f.state["at"]
    voice = s["hero"]
    song = s["score"].follow(f, voice)
    ear, beats = song.ear, f.dt / song.span
    if f.discontinuity:
        for name in ("halves", "pings", "shocks"):
            s[name].clear()
        s.update(slab=0.0, hits=0, hurt=0.0, bump=0.0, ping_wait=9.0, press=0.0, loud=0.0, land=9.0)
    alive = min(1.0, 3 * f.energy)
    room = float(np.clip((song.togo - 0.4) / 7, 0, 1))  # all but the box is taken away before a drop
    s["loud"] += (max(song.drive, song.since < 20) - s["loud"]) * (1 - np.exp(-beats / (0.1 if song.since < 1 else 1.5)))
    loud = s["loud"]
    s["hurt"] *= np.exp(-beats / 0.5)
    s["bump"] = 1.0 if ear.kick else s["bump"] * np.exp(-beats / 0.45)
    s["land"] += beats
    if song.drop:
        s.update(land=0.0, slab=0.0, hits=s["hits"] + 4)
        s["shocks"].clear(), s["halves"].clear()
    scene = (song.scene + (song.drops > 3) + 2 * (song.drops % 2 == 0)) % 3 if song.drops else 0
    if song.since < 14:
        scene = 0

    # --- the black sea -----------------------------------------------------------------
    s["tide"] += beats * (0.10 + 0.25 * ear.rumble)
    under = scene == 2 and loud > 0.5
    height = -0.80 + 0.18 * ear.rumble + (0.9 * loud * (0.4 + 0.6 * ear.rumble) if under else 0)
    wave = 0.16 * np.sin(2.6 * at.x + 7 * s["tide"]) + 0.11 * np.sin(3.9 * at.z - 5 * s["tide"])
    depth = height + wave - at.y
    stripes = (at.x * 1.3 - at.z * 1.9 + 3 * s["tide"] + 0.6 * at.y) % 1.0 < 0.55
    rgb += c["sea"] * ((depth > 0) * stripes * (0.40 + 0.35 * ear.rumble) * alive * (0.4 + 0.6 * room))[:, None]
    rgb += c["foam"] * ((np.abs(depth) < 0.045) * (0.30 + 0.5 * ear.air) * alive * room)[:, None]

    # --- the fuselage and its ribs -------------------------------------------------------
    s["flow"] += beats * (0.30 + 0.9 * loud * ear.rumble)
    if ear.kick and loud > 0.4 and scene != 2:
        s["shocks"] = s["shocks"][-2:] + [0.0]
    s["shocks"] = [age + beats * 3.4 for age in s["shocks"] if age < 5.5]
    rib = (s["out"] * 3.2 - s["flow"]) % 1.0 < 0.40
    near = np.clip(1 - s["out"] / 3.2, 0, 1)
    if s["land"] < 6:
        # It lands whole, from the roof down in half a beat, and then the ribs fly
        down = at.y > 1.1 - 4.4 * s["land"]
        fly = np.clip(1 - (s["land"] - 1) / 5, 0, 1) ** 1.5
        rgb += c["ice"] * (rib * down * (0.75 * fly))[:, None]
    if loud > 0.05 and scene != 2:
        push = np.zeros(at.n, np.float32)
        for age in s["shocks"]:
            push = np.maximum(push, np.clip(1 - np.abs(s["out"] - age + 0.45) / 0.55, 0, 1) * np.exp(-age / 4))
        heat = near[:, None]
        tone = c["hot"] * heat + c["slate"] * (1 - heat)
        power = (0.95 * push + 0.42 * ear.rumble * near) * loud * alive * room
        rgb += tone * (rib * power)[:, None]
    else:  # a cold wreck standing in the dark, breathing with the singer
        rgb += c["slate"] * (rib * (s["out"] > 1.2) * (0.05 + 0.32 * voice.level) * alive * room * (1 - loud))[:, None]
    if scene == 1 and loud > 0.05:
        # Wreckage from both sides at once, shut like a press by the snare
        s["press"] = 1.0 if ear.snap else s["press"] * np.exp(-beats / 0.9)
        gap = 0.28 + 0.60 * (1 - s["press"])
        jaw = (np.abs(s["side"] - gap - 0.13) < 0.13) & (np.abs(at.y) > 0.8)
        jaw = jaw | (s["side"] > 0.8) & (np.abs(at.y - 0.9 + 1.0 * s["press"]) < 0.16)
        rgb += (c["slate"] + (c["ice"] - c["slate"]) * s["press"] ** 2) * (jaw * 0.9 * loud * room)[:, None]
    if scene != 1 or loud < 0.5:
        _wreck(f, rgb, s, song, 0.95 * alive * (0.6 if under else 1.0), room)

    # --- the pings ---------------------------------------------------------------------
    s["ping_wait"] += beats
    quick = 1.0 if song.since < 32 else 2.0 if loud > 0.5 else 4.0
    if s["ping_wait"] > quick - 0.1 and (ear.beat or s["ping_wait"] > quick + 0.4) or voice.note and s["ping_wait"] > quick / 2:
        s["ping_wait"] = 0.0
        s["pings"] = s["pings"][-3:] + [0.0]
    pace = 1.0 if loud > 0.5 else 0.55
    s["pings"] = [age + beats * pace for age in s["pings"] if age < 1.7]
    grit = 0.45 + 0.55 * min(1.0, s["hits"] / 24)
    rgb *= song.light * (1 - 0.35 * loud * bool(s["pings"]) * at.post)[:, None]
    for age in s["pings"]:
        if under:  # sonar: the ring leaves the posts and swells through the water
            shell = np.abs(s["dist"] - 0.5 - 2.4 * age) < 0.13
            rgb += c["ice"] * (shell * (1.05 - 0.6 * age) * song.hero_light)[:, None]
        else:
            y = LID + 1.35 * age
            ring = (np.abs(at.y - y) < 0.055) & (at.y < 0.95) | (age > 0.96) & (at.y > 0.93) & (at.z > 0.8)
            fade = 1.0 if age < 1 else max(0.0, 1 - (age - 1) / 0.6)
            rgb += c["ice"] * (ring * grit * fade * alive * song.hero_light)[:, None]

    # --- the box, last, so nothing can cover it ---------------------------------------------
    whole = 0.35 + 0.65 * room
    lid = -1.05 + (LID + 1.05 + 0.10 * s["bump"] * loud - 0.05 * s["hurt"]) * whole
    body = s["deep"] & (at.y < lid) & (at.z > 0.30 + 0.5 * (1 - room)) & (s["side"] < 0.35 + 0.8 * room)
    shine = max(0.30, alive) * (0.46 + 0.22 * voice.level + 0.30 * s["bump"] * loud) * (0.45 + 0.55 * room)
    rgb[body] = c["blaze"] * shine
    rgb += c["tape"] * (body * s["tape"] * (0.30 + 0.70 * s["hurt"] + 0.3 * voice.level) * (0.3 + 0.7 * room))[:, None]
    rim = body & (at.y > lid - 0.07)
    rgb += c["tape"] * (rim * s["hurt"])[:, None]
