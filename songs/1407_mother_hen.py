"""Rain on a mother hen. Silver needles come straight down all four posts and break on two russet wings, one
tilted lower than the other. Between them the front floor is warm and dry, and six yellow chicks shuffle about
in it: each note makes one of them hop up bright. Thunder presses the wings lower.
At the drop the rain turns sideways and tears round the cube, the wings beat right up the front posts and over
the top in barred feathers, and the chicks glow through them. In the second drop the chicks take to the wing."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sheltered Storm", "artist": "Technimatic", "bpm": 174, "seconds": 271}
SWATCHES = {"silver": "#b9d2e6", "russet": "#c43a08", "straw": "#ffc814", "slate": "#24486b", "bolt": "#f2fbff"}
KNOBS = {"rain": Knob(1.0, 0.2, 1.5)}
PADS = {"thunder": Pad("fire", "bolt"), "wings": Pad("hold", "russet")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    side = np.argmax(np.stack((z, x, -z, -x)), axis=0)
    u = np.choose(side, ((x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2, 3 + (z + 1) / 2)).astype(np.float32)
    h = ((y + 1) / 2).astype(np.float32)
    front = (z > 0.6).astype(np.float32)
    post = ((np.abs(x) > 0.68) & (np.abs(z) > 0.68)).astype(np.float32)
    return {
        "lead": Hero("lead", 330, 950), "score": Score(), "u": u, "h": h, "x": x.astype(np.float32),
        "front": front, "post": post, "floor": ((h < 0.16) * (1 - post)).astype(np.float32),
        "roof": ((h > 0.84) * (1 - post)).astype(np.float32), "left": x < 0,
        "lane": g.lane.astype(np.float32), "pace": (0.8 + 0.5 * g.lane).astype(np.float32),
        # feathers: from the wing's root at the post's foot, up, then in along the top to the middle
        "wing": np.where((h > 0.84) & (post < 0.5), 1 + (1 - np.abs(x)) * 0.7, h).astype(np.float32),
        "nest": np.flatnonzero((h < 0.16) & (post < 0.5) & (z > 0.6)),
        "wings": [np.flatnonzero((post > 0.5) & (z > 0.6) & (x < 0)), np.flatnonzero((post > 0.5) & (z > 0.6) & (x > 0))],
        "fall": 0.0, "blow": 0.0, "dip": 0.0, "flap": 0.0, "wind": 0.0, "crack": 0.0, "hit": 0,
        "chick": np.linspace(0.24, 0.76, 6), "hop": np.zeros(6), "next": 0, "warm": 0.0,
        "bolt": 9.0, "bolt_at": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    lead = st["lead"]
    s = st["score"].follow(f, lead)
    ear, u, h, front, post = s.ear, st["u"], st["h"], st["front"], st["post"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["hop"][:] = 0
        st.update(dip=0.0, flap=0.0, bolt=9.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive * alive
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) * alive
    storm = max(storm, float(f.pad["wings"].held))
    hold = float(np.clip(s.togo / 14, 0.2, 1)) if s.since > 4 else 1.0  # the rain thins before the drop
    second, scene = s.drops >= 2, s.scene % 4

    # --- what the sounds do
    thunder = ear.kick or s.drop or f.pad["thunder"].pressed
    st["dip"] = 1.0 if thunder else st["dip"] * np.exp(-beats / 0.7)
    st["hit"] += int(thunder)
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.55)
    st["bolt"] += beats
    if f.pad["thunder"].pressed or s.drop or ear.snap and storm > 0.5 and scene in (1, 3) and st["bolt"] > 3:
        st["bolt"], st["bolt_at"] = 0.0, st["bolt_at"] + 1
    hop = st["hop"]
    hop *= np.exp(-beats / 0.8)
    if lead.note or ear.snap and drive > 0.5:
        hop[st["next"] % 6] = 1.0
        st["next"] += 5 if st["next"] % 4 == 3 else 1  # they don't quite go in order
    st["warm"] += (lead.level - st["warm"]) * (1 - np.exp(-beats / 0.8))
    st["fall"] += beats * (0.16 + 0.24 * drive + 0.10 * ear.air) * alive
    st["blow"] += beats * (0.22 + 0.16 * ear.rumble) * (-1 if scene == 2 else 1)
    st["wind"] += (storm - st["wind"]) * (1 - np.exp(-beats / 0.4))

    # --- the wings: where each one's tip is, and its feathers
    tilt = np.where(st["left"], 0.07, -0.07) * (1 - storm)
    beat_up = st["dip"] if hold == 1 else 0.3
    folded = 0.44 + tilt - 0.15 * st["dip"] * drive
    if scene == 2 and storm > 0.5:  # one wing, then the other
        up = np.where(st["left"], st["hit"] % 2 == 0, st["hit"] % 2 == 1)
        spread = 0.50 + 1.15 * beat_up * up
    else:
        spread = 0.66 + 1.02 * beat_up
    tip = folded + (spread - folded) * storm
    w = st["wing"]
    under = np.clip((tip - w) * 25, 0, 1) * (post + st["roof"]) * front
    bars = (w * 7 - 0.35 * np.abs(st["x"])) % 1  # rows of feathers
    feather = np.where(bars < 0.62, 1.0, 0.0) * (0.45 + 0.35 * st["warm"] + 0.45 * st["dip"] * max(drive, storm))
    ends = np.clip(1 - np.abs(tip - 0.03 - w) / 0.04, 0, 1) * (post + st["roof"]) * front
    russet = under * feather
    straw = 0.55 * ends

    # --- the rain
    drop = (h + st["fall"] * st["pace"] + st["lane"] * 7) * 2.2 % 1
    length = (0.26 + 0.16 * drive) * hold
    needle = np.clip((length - drop) * 20, 0, 1) * post * (1 - storm)
    dim = np.where(front > 0, 0.85, 0.4 * (st["lane"] < 0.55))
    silver = needle * (1 - under) * dim * (0.45 + 0.35 * drive + 0.4 * st["crack"] * drive)
    # it breaks on the wings
    silver += np.clip(1 - np.abs(w - tip - 0.05) / 0.05, 0, 1) * post * front * st["crack"] * (1 - storm)
    # the cloud above, lit from inside by thunder
    cloud = ((st["x"] * 2.3 + st["fall"] * 0.6 + st["lane"]) % 1 < 0.40 * hold) * st["roof"]
    slate = cloud * (1 - storm) * dim * (0.55 + 0.9 * st["dip"] * drive)
    if storm > 0.01:
        # sideways: long streaks tear round the square, leaning on the posts
        gust = (u * 1.5 - st["blow"] * (0.8 + 0.5 * st["pace"]) - 0.35 * h * (-1 if scene == 2 else 1) + st["lane"] * 3) % 1
        streak = np.clip((0.30 + 0.12 * st["crack"] - gust) * 14, 0, 1) * (0.35 + 0.65 * np.clip(gust * 4, 0, 1))
        behind = np.where(front > 0, 1.0 * st["roof"], 1.0 * (st["lane"] < 0.75))
        silver += streak * behind * storm * (1 - np.minimum(1, under)) * (0.75 + 0.6 * st["crack"])
        slate += streak * behind * storm * 0.35

    # --- the dry place and the six in it
    nest = st["floor"] * front
    russet += nest * (0.03 + 0.05 * st["warm"])
    ground, flanks = st["nest"], st["wings"]
    along, heights = u[ground], [h[k] for k in flanks]
    big = 0.024 + 0.006 * storm
    for i in range(6):
        shuffle = 0.022 * np.sin(2 * np.pi * (ear.beats / 4 + i * 0.37)) * drive + 0.012 * np.sin(1.3 * f.t + 2 * i)
        at = st["chick"][i] + shuffle
        j = float(hop[i])
        glow = 0.42 + 0.95 * j
        straw[ground] += np.clip((big + 0.012 * j - np.abs(along - at)) / 0.008, 0, 1) * glow * (0.6 + 0.4 * hold)
        if storm > 0.3:  # and through the feathers, three on each side
            high = 0.22 + 0.24 * (i % 3)
            if second:
                high = (high + ear.beats * 0.06) % 0.9
            straw[flanks[i // 3]] += np.clip((0.045 + 0.03 * j - np.abs(heights[i // 3] - high)) / 0.02, 0, 1) * storm * glow
    if second and storm > 0.3 and scene != 1:  # up along the top as well
        at = (np.arange(3) / 3 + ear.beats / 12) % 1
        away = np.abs(np.subtract.outer(u, at.astype(np.float32))).min(axis=1)
        straw += np.clip((0.045 - away) / 0.015, 0, 1) * st["roof"] * front * storm * (0.6 + 0.7 * st["crack"])

    # --- lightning: down one front post and along to the other
    if st["bolt"] < 1.2:
        way = u if st["bolt_at"] % 2 else 1 - u
        path = np.where(st["roof"] > 0, way, 0) * front
        edge = np.clip((st["bolt"] * 5 - path) * 8, 0, 1) * st["roof"] * front
        zig = np.sin(40 * u + 3 * st["bolt_at"]) > -0.4
        bolt = edge * zig * np.exp(-st["bolt"] / 0.45)
        russet *= 1 - 0.8 * bolt
        rgb += c["bolt"] * (bolt * 1.2 * alive)[:, None]

    silver *= f.knob["rain"]
    calm = alive * (0.6 + 0.4 * hold)
    for name, light in (("silver", silver), ("russet", russet * (1.1 + 0.5 * storm)), ("slate", slate)):
        rgb += c[name] * (np.minimum(light, 1.5) * calm)[:, None]
    rgb *= s.light
    # the chicks go on top, and are the last to go dark
    straw = np.minimum(straw, 1.5)
    rgb *= (1 - 0.8 * np.minimum(1, straw))[:, None]
    rgb += c["straw"] * (straw * alive * s.hero_light)[:, None]
    f.light("thunder", c["bolt"], 0.2 + 0.8 * st["dip"])
    f.light("wings", c["russet"], 0.3 + 0.7 * storm)
