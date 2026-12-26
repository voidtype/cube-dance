"""A very smart man riding a horse that isn't there. A canary-yellow dinner jacket with a black bow tie bobs at saddle
height on the two front posts, white hoofprints gallop along the floor under nothing at all, and a sky-blue rope is
whirled round the roof. When the music stops, everything stops dead, mid-air. When it lands the rope snaps tight and
there's the horse: half the cube wide, turquoise, in sunglasses, hopping sideways from one side to the other on the
beat while its hooves clatter. The jacket is thrown to whichever side the horse isn't. The synth hook kicks the
jacket up the posts, higher for higher notes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gangnam Style (강남스타일)", "artist": "PSY", "bpm": 132.0, "seconds": 220}
SWATCHES = {"canary": "#ffd000", "sky": "#2f9dff", "horse": "#00dcb4", "white": "#ffffff", "glint": "#ff2f86"}
HOOVES = np.array([-0.62, -0.22, 0.22, 0.62])


def setup(cube):
    at = Place(cube)
    rail = ~at.post & ~at.corner
    front = at.z > 0.7
    # How far each light is from each hoof, along whichever floor rail it's on
    along = np.where(np.abs(at.z) > 0.7, at.x, at.z)
    hoof = np.abs(along[:, None] - HOOVES[None]) < 0.115
    hoof &= (rail & (at.y < 0))[:, None]
    lens = rail & (at.y > 0) & front
    return {"hero": Hero("lead", 480, 1300), "score": Score(), "at": at, "rail": rail, "front": front, "hoof": hoof,
            "roof": at.y > 0.7, "lens": lens, "ride": 0.0, "gait": -1, "steps": np.zeros(4), "beats": 0, "jump": 0.0,
            "height": 0.5, "whirl": 0.0, "cx": 0.62, "side": 1, "lean": 0.0, "crack": 0.0, "hit": 0.0, "land": 0.0,
            "horse": 0.0, "still": 0.0, "rested": False}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(beats=0, land=0.0, still=0.0, rested=False, horse=0.0)
        st["steps"][:] = 0
    drive, alive = s.drive, min(1.0, 3 * f.energy)
    busy = float(np.clip((drive - 0.25) / 0.4, 0, 1))
    # The gag: a beat with no weight in it freezes the lot in mid-air
    quiet = ear.drive < 0.35 and ear.rumble < 0.35
    st["still"] = st["still"] + step if quiet else 0.0
    st["rested"] = st["rested"] or s.calm > 3
    arrive = s.drop or st["rested"] and busy > 0.7 and ear.beat
    if arrive:
        st["rested"] = False
        st["beats"], st["land"], st["horse"] = 0, 1.0, 1.0
    elif ear.beat:
        st["beats"] += 1
    n = st["beats"]
    going = 0.0 if s.togo < 1.2 else 0.12 if st["still"] > 0.8 else 1.0
    hush = float(np.clip(s.togo / 6, 0, 1))
    st["land"] *= np.exp(-step / 1.2)
    if ear.beat:
        st["hit"] = 1.0
        st["side"] = -st["side"]
    if ear.snap:
        st["crack"] = 1.0
    st["hit"] *= np.exp(-step / 0.4)
    st["crack"] *= np.exp(-step / 0.35)

    act = n // 32 % 4                         # horse, jacket, horse with two ropes, big jacket
    mounted = busy > 0.4 and (s.since < 32 or act in (0, 2)) and (s.drops > 0 or st["horse"] > 0.02)
    st["horse"] += (float(mounted) - st["horse"]) * (1 - np.exp(-step / 0.25))
    horse, man = st["horse"], 1 - st["horse"]

    # Hooves: da-da-dum, twice as fast when the drums are in
    st["ride"] += step * going * (4 if busy > 0.5 else 2)
    if int(st["ride"]) != st["gait"]:
        st["gait"] = int(st["ride"])
        if st["gait"] % 4 != 3:
            st["steps"][st["gait"] % 4 + (st["gait"] // 4 % 2)] = 1.0
    st["steps"] *= np.exp(-step * going / 0.42)
    prints = st["hoof"] @ st["steps"]
    rgb += c["white"] * (prints * (0.45 + 0.6 * st["front"]) * (0.4 + 0.6 * busy))[:, None]

    # The rope: one arc round the roof with a bright knot, a second one opposite when it's busy
    st["whirl"] += step * going * (0.25 + 0.25 * busy)
    two = 2 if busy > 0.5 else 1
    behind = (st["whirl"] - g.around) * two % 1.0 / two      # laps since the knot went by
    arc = np.clip(1 - behind / (0.13 + 0.05 * man), 0, 1)
    knot = behind < 0.035
    rope = st["roof"] & ~g.post & (st["front"] | ~g.corner)
    rgb += c["sky"] * (rope * arc ** 0.7 * (0.9 * man + 0.25 * horse) * (0.4 + 0.6 * busy))[:, None]
    rgb += c["white"] * (rope * knot * man * 0.8)[:, None]

    # The horse: a slab over the front half that hops sideways on every beat
    st["cx"] += (0.54 * st["side"] - st["cx"]) * (1 - np.exp(-step / 0.065))
    if horse > 0.02:
        off = np.abs(g.x - st["cx"])
        flank = (off < 0.60) & (g.z > 0.1)
        ribs = 0.62 + 0.38 * (np.sin(6.283 * (1.6 * g.z + 1.2 * g.y + 0.25 * st["ride"])) > 0)
        trot = np.where(g.up < 0.42, 0.45 + 0.75 * (((g.up * 5).astype(int) + st["gait"]) % 2), 1.0)
        rgb += c["horse"] * (flank * ribs * np.where(g.post, trot, 1.0) * horse * (0.95 + 0.5 * st["hit"]))[:, None]
        # Its tail flicks on the snare: the back post on the same side
        tail = g.post & (g.z < 0) & (g.x * st["cx"] > 0) & (g.up > 1 - 0.9 * st["crack"])
        rgb += c["horse"] * (tail * st["crack"] * horse * 0.9)[:, None]
        # Sunglasses: two black lenses, a white bridge and a glint sliding over them
        eye = np.abs(off - 0.25)
        shades = st["lens"] & (off < 0.46)
        rgb[shades & (eye < 0.17)] *= 0.05
        rim = shades & (eye > 0.15) & (eye < 0.20)
        glint = shades & (eye < 0.17) & (np.abs((g.x - st["cx"]) - 0.9 + 1.8 * (0.25 * st["ride"] % 1.0)) < 0.10)
        rgb += c["white"] * (rim * horse * 0.9)[:, None]
        rgb += c["glint"] * (glint * horse * 1.2)[:, None]
        # The rope snaps tight: a blue rein from the horse to the far side
        rein = st["front"] & st["rail"] & (off > 0.64)
        thrum = 0.45 + 0.55 * np.sin(6.283 * (3 * g.x + 2 * st["ride"])) ** 2
        rgb += c["sky"] * (rein * horse * thrum * (0.45 + 0.5 * st["hit"]))[:, None]
        rgb += c["white"] * (rope * (np.abs(off - 1.6 * (1 - st["land"])) < 0.12) * st["land"])[:, None]
        # A second rope goes round the back rail in the later ride
        if act == 2:
            rgb += c["sky"] * (rope * (g.z < 0) * arc * 0.8 * horse)[:, None]

    rgb *= (0.3 + 0.7 * hush) * s.light * (0.2 + 0.8 * alive)

    # The jacket. The hook throws it up the posts, and it comes down with the saddle.
    if h.note:
        st["jump"] = 0.10 + 0.20 * h.pitch
    st["jump"] *= np.exp(-step * max(going, 0.15) / 0.45)
    bob = 0.055 * np.sin(6.283 * st["ride"] / (4 if busy > 0.5 else 2))
    mid = 0.46 + bob + st["jump"]
    big = 0.17 + 0.07 * (act == 3) * busy
    # Elbows out: the two sides see-saw, and on the horse only the far side has it
    tilt = 0.06 * st["side"] * busy * man * np.sign(g.x)
    coat = np.abs(g.up - mid - tilt)
    worn = g.post & st["front"] & (coat < big)
    where = 1.0 - horse * (g.x * st["cx"] > 0)
    tie = coat < 0.032
    cloth = np.where(tie, 0.0, 0.70 + 0.5 * h.shine * h.level)
    rgb *= np.where(worn & (where > 0.5), 0.0, 1.0)[:, None]
    show = where * s.hero_light * (0.25 + 0.75 * alive)
    rgb += c["canary"] * (worn * cloth * show)[:, None]
    lapel = worn & ~tie & (coat < 0.062)
    rgb += c["white"] * (lapel * show * 0.8)[:, None]
    # Square shoulders: the hook also lights the top corners, wider with the note
    pads = st["lens"] & (np.abs(g.x) > 1 - 0.75 * h.level) | g.corner & st["front"] & (g.y > 0)
    rgb += c["canary"] * (pads * h.shine * h.level * man * s.hero_light * alive)[:, None]
    # The backs of the sleeves follow on the far posts, dimmer
    back = g.post & ~st["front"] & (coat < big * 0.8) & ~tie
    rgb += c["canary"] * (back * 0.35 * man * show * busy)[:, None]
