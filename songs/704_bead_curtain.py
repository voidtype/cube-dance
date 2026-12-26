"""A bead curtain in a doorway. Strings of big amber and sea-glass beads hang nearly dark across the front and round the
sides. A hand nobody sees trails across with her voice, lets a slit of coral light through where it is, and the swing
passes from string to string: each is a real pendulum pulled by its neighbours, and only what swings is bright. The kick
is a push, with a whip running down the posts, and the snare a clatter that turns the beads clear as they knock.
The drop is somebody running through: the strings are thrown wide, bunched against the posts, and the coral room behind
fills the doorway. While the song is at full power people keep coming: through the middle, round both ends, one walking
across, and one side then the other, and every kick shoves the curtain open again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Touch (Netsky remix)", "artist": "New Zealand Shapeshifter", "bpm": 174.0, "seconds": 317}
SWATCHES = {"amber": "#ff8a10", "sea": "#1fd6a0", "room": "#ff2f4a", "clear": "#fff1d0"}
N = 7          # strings to a side
GAP = 2.6 / (N - 1)
BEAD = 0.40     # metres from one bead to the next


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    face = np.where(z > 0.95, 0, np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 1, 3), 2))
    u = np.choose(face, [x, -z, -x, z]).astype(np.float32)  # across each side, left to right
    # each light knows the string it hangs nearest to, on every side of the cube
    where = np.clip((u + 1.3) / GAP, 0, N - 1)
    hang = 1.3 - y  # metres down the string
    posts = at.post | at.corner
    return {"hero": Hero("voice"), "score": Score(), "at": at, "u": u, "y": y, "hang": hang.astype(np.float32),
            "left": np.floor(where).astype(int).clip(0, N - 2), "part": (where % 1).astype(np.float32),
            "string": np.rint(where).astype(int), "posts": posts, "rail": ~posts, "front": face == 0,
            "low": (y < 0) & ~posts, "dim": np.where(face == 0, 1.0, 0.42).astype(np.float32),
            "at0": np.linspace(-1.3, 1.3, N), "x": np.zeros(N), "v": np.zeros(N), "bright": np.zeros(N),
            "hand": -1.2, "way": 1.0, "clatter": 0.0, "whip": [], "wide": 0.0, "mid": 0.0, "walk": 0.0, "kicks": 0, "loud": 0.0}


def add(rgb, tone, amount):
    rgb += tone * amount[:, None]


def swing(st, beats):
    """Pendulums that pull on their neighbours, in small steps so they never blow up."""
    x, v = st["x"], st["v"]
    left = min(beats, 0.5)
    while left > 1e-6:
        step = min(left, 0.04)
        pull = np.zeros(N)
        pull[1:] += x[:-1] - x[1:]
        pull[:-1] += x[1:] - x[:-1]
        v += step * (-5.5 * x + 7.0 * pull - 0.55 * v)
        x += step * v
        left -= step
    np.clip(x, -1.1, 1.1, out=x)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, u, front, dim = s.ear, st["u"], st["front"], st["dim"]
    beats = f.dt / s.span
    if s.span > 0.5:  # some decks count this one at half speed
        beats *= 2
    if f.discontinuity:
        st["x"][:] = st["v"][:] = st["bright"][:] = 0
        st["whip"].clear()
        st["loud"] = st["wide"] = 0.0
    alive = min(1.0, 3 * f.energy)
    drive = s.drive
    # full power is what counts, but the curtain isn't thrown right open before the first drop
    busy = drive if s.drops or s.opened > 400 else 0.35 * drive * (s.opened > 24)
    st["loud"] += (busy - st["loud"]) * (1 - np.exp(-beats / 4))
    if s.since < 2:
        st["loud"] = 1.0
    storm = st["loud"]
    scene = s.scene % 4
    at0, v = st["at0"], st["v"]

    # The hand: it trails across with her voice, and turns back at the end
    st["hand"] += st["way"] * beats * (0.10 + 0.42 * h.level) * (0.4 + 0.6 * alive)
    if abs(st["hand"]) > 1.25:
        st["hand"] = 1.25 * np.sign(st["hand"])
        st["way"] = -np.sign(st["hand"])
    near = np.exp(-np.square((at0 - st["hand"]) / 0.30))
    v += near * st["way"] * beats * 2.6 * h.level * alive
    if h.note:
        v += near * st["way"] * 0.9
        st["bright"] = np.maximum(st["bright"], near)
    if ear.kick and drive > 0.3:
        push = 1.5 + 0.7 * storm
        if storm > 0.4 and scene == 1:      # two people, one at each end
            v += push * (np.exp(-np.square((at0 + 0.75) / 0.4)) - np.exp(-np.square((at0 - 0.75) / 0.4)))
        elif storm > 0.4 and scene == 2:    # the whole curtain sways, one way and then the other
            v += push * 0.8 * (1 if ear.beats % 2 else -1)
        elif storm > 0.4:                   # through the middle
            v += push * np.sign(at0) * np.exp(-np.abs(at0) / 0.7)
        else:
            v += push * near * st["way"]
        st["whip"] = st["whip"][-2:] + [0.0]
    if ear.snap and drive > 0.3:
        st["clatter"] = 1.0
        v += 0.7 * np.where(np.arange(N) % 2, 1, -1)
    st["clatter"] *= np.exp(-beats / 0.45)
    if s.drop:
        v[:] = 5.0 * np.sign(at0) * np.exp(-np.abs(at0) / 1.4)
        st["bright"][:] = 1.0
        st["clatter"] = 1.0
    swing(st, beats)
    st["bright"] *= np.exp(-beats / 1.1)
    x = st["x"]
    lively = np.clip(0.55 * np.abs(v) + 0.5 * np.abs(x), 0, 1)

    # --- the opening: where it is, how wide, and the coral room seen through it
    if ear.kick and drive > 0.3:
        st["kicks"] += 1
    st["walk"] += beats / 8
    if storm > 0.4 and s.since > 6:
        mid = (0.0, 0.0, 1.0 * (1 - 4 * abs(st["walk"] % 1 - 0.5)), 0.68 * (1 if st["kicks"] % 2 else -1))[scene]
        aim = storm * ((0.42, 0.40, 0.40, 0.45)[scene] + (0.50, 0.45, 0.30, 0.35)[scene] * ear.thump)
    elif s.since <= 6:
        mid, aim = 0.0, 1.05
    else:
        mid, aim = st["hand"], 0.30 * h.level * h.shine * alive
    st["mid"] += (mid - st["mid"]) * (1 - np.exp(-beats / 0.12))
    st["wide"] += (aim - st["wide"]) * (1 - np.exp(-beats / (0.07 if aim > st["wide"] else 0.40)))
    wide = max(st["wide"], 1e-3)
    ends = scene == 1 and storm > 0.4 and s.since > 6
    apart = 1.35 - np.abs(u) if ends else np.abs(u - st["mid"])
    inside = apart < wide
    heat = 0.42 + 0.33 * storm + 0.35 * np.exp(-s.since / 5) + 0.2 * h.level
    add(rgb, c["room"], inside * (st["rail"] | (storm > 0.4)) * (min(1.0, heat) * alive * min(1.0, 6 * wide) * dim))
    edge = np.abs(apart - wide - 0.05) < 0.05
    add(rgb, c["clear"], edge * st["rail"] * (min(1.0, 2 * wide) * (0.35 + 0.5 * ear.thump) * alive * dim))
    # everything outside is bunched up against the posts
    bunch = np.maximum(apart - wide, 0) * 1.6 / (1.6 - min(wide, 1.1))
    drawn = np.sign(u) * (1.35 - bunch) if ends else st["mid"] + np.sign(u - st["mid"]) * bunch

    # --- strings crossing the top and bottom rails: the top hardly moves, the foot swings wide
    shift = x[st["left"]] * (1 - st["part"]) + x[st["left"] + 1] * st["part"]
    lean = np.where(st["low"], 1.0, 0.45)
    off = np.abs((drawn - shift * lean + 1.3) / GAP % 1 - 0.5)          # 0.5 on a string
    beads = np.clip((off - 0.27) * 12, 0, 1) * st["rail"] * ~inside
    glint = lively[st["string"]]
    lit = st["bright"][st["string"]]
    base = 0.05 + 0.04 * drive + (0.22 + 0.14 * ear.thump) * max(0.0, storm - 0.35) / 0.65
    level = (base + 0.9 * glint * glint + 0.6 * lit) * alive * dim
    odd = st["string"] % 2 == 0
    add(rgb, c["amber"], beads * odd * level)
    add(rgb, c["sea"], beads * ~odd * level)

    # --- the strings at each post: beads one above another, lifted as the string swings, with a whip running down
    end = np.where(u < 0, 0, N - 1)
    lift = 0.55 * x[end] * np.where(u < 0, 1, -1) * st["hang"] / 2.6
    row = (st["hang"] + lift) / BEAD
    count = np.floor(row).astype(int)
    round_ = np.clip((0.34 - np.abs(row % 1 - 0.5)) * 14, 0, 1) * (st["posts"] & ~(inside & (storm > 0.4)))
    whip = np.zeros_like(u)
    st["whip"] = [w + beats for w in st["whip"] if w < 2.2]
    for w in st["whip"]:
        whip = np.maximum(whip, np.clip(1 - np.abs(st["hang"] - 1.5 * w) / 0.36, 0, 1))
    pole = (base * 0.8 + 0.5 * lively[end] + 0.35 * st["bright"][end] + 0.75 * whip * (0.4 + 0.6 * drive)) * alive * dim
    amber = count % 2 == 0
    add(rgb, c["amber"], round_ * amber * pole)
    add(rgb, c["sea"], round_ * ~amber * pole)

    # --- the clatter: every other bead knocks and shows clear for a moment
    if st["clatter"] > 0.03:
        k = ear.beats % 2
        knock = np.where(st["rail"], beads * (st["string"] % 2 == k), round_ * (count % 2 == k))
        add(rgb, c["clear"], knock * (st["clatter"] * (0.55 + 0.35 * storm) * alive) * dim)

    if s.togo < 8:
        rgb *= 0.3 + 0.7 * s.togo / 8
    rgb *= s.light

    # --- the hand: whatever it touches shines through
    touch = np.clip(1.5 - np.abs(np.abs(u - st["hand"]) - wide) / 0.12, 0, 1) * front * st["rail"]
    here = (0.25 + 0.85 * h.level) * min(1.0, h.shine + 0.25) * alive * s.hero_light * (1 - 0.6 * storm)
    add(rgb, c["clear"], touch * (0.35 + 0.65 * np.clip(beads * 2, 0, 1)) * here)
    side = np.clip((abs(st["hand"]) - 0.95) * 5, 0, 1)
    if side > 0:  # at the end of the rail it runs down that post's own string
        add(rgb, c["clear"], round_ * (front & (u * st["hand"] > 0)) * (0.8 * side * here))
