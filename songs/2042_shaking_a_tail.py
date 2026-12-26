"""Shaking a tail. A mustard dot strolls the kerb a step a beat and turns right at every corner; a slate
dot two edges back makes every turn with it. Each vocal stab throws up a right-angle sign at the corner.
In the breakdown the fog comes down: the tail closes in and swings a torch across the frame. At the drop
the leader bolts straight up a post and runs the roof, while the follower is left circling below, stopping
to check behind. Then come four decoys all turning right at once, giant right angles with a slate echo two
beats late, and at last the leader following the follower.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside

API = 1
SONG = {"title": "That's Right (Edit)", "artist": "Dam Swindle", "bpm": 120.0, "seconds": 275}
SWATCHES = {"mustard": "#ffb000", "slate": "#3f78c8", "sodium": "#ff4a08", "paper": "#fff0b8"}
KNOBS = {"tail": Knob(1.0, 0.3, 2.0), "torch": Knob(0.8, 0, 1.2)}
PADS = {"sign": Pad("fire", "mustard")}

LOW, TOP = (0, 1, 5, 4), (2, 3, 7, 6)          # both squares, going round the same way
SIDES = ((0, 1, 3, 2), (1, 5, 7, 3), (5, 4, 6, 7), (4, 0, 2, 6))  # each wall, always turning right


def setup(cube):
    return {"hero": Hero("voice", 340, 1400), "score": Score(), "at": Place(cube),
            "clock": 0.0, "late": False, "lead": 0.0, "gap": 2.0, "look": 0.0, "sign": 0.0, "signs": 0, "climb": 0,
            "step": 0.0, "torch": np.zeros(3), "xyz": np.asarray(cube.xyz, np.float32)}


def stride(u, steps):
    """A walk: quick on the beat, then the foot is down."""
    k = np.floor(u * steps)
    v = u * steps - k
    return (k + min(1.0, v * 2.2) ** 0.6) / steps


def snake(f, rgb, path, head, length, tone, stripes=0):
    """A lit length of road behind ``head`` (in edges), with a hard front. Stripes make it footprints."""
    n = len(path)
    for leg in range(int(np.floor(head - length)), int(np.floor(head)) + 1):
        idx, along = f.cube.route(path[leg % n], path[(leg + 1) % n])
        back = head - leg - along
        lit = (back >= 0) * np.clip(1 - back / length, 0, 1)
        if stripes:
            lit = lit * ((along * stripes) % 1.0 < 0.42)
        rgb[idx] += lit[:, None] * tone


def dot(f, rgb, path, u, tone, size=0.16):
    n, leg = len(path), int(np.floor(u))
    for j in (leg - 1, leg, leg + 1):
        off = u - j
        if -size < off < 1 + size:
            idx, along = f.cube.route(path[j % n], path[(j + 1) % n])
            rgb[idx] = np.maximum(rgb[idx], np.clip((size / 2 - np.abs(along - off)) * 40, 0, 1)[:, None] * tone)


def angle(f, rgb, a, b, d, reach, tone):
    """A right angle: two arms growing out of corner ``b``, towards ``a`` and ``d``."""
    for other in (a, d):
        idx, along = f.cube.route(b, other)
        rgb[idx] = np.maximum(rgb[idx], np.clip((reach - along) * 30, 0, 1)[:, None] * tone)


def spot(path, u):
    k = int(np.floor(u))
    return path[k % len(path)], path[(k + 1) % len(path)], u - k


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, span = s.ear, f.dt, s.span
    if f.discontinuity:
        st.update(gap=2.0, sign=0.0)
    if s.drop:     # the last act has its own drop, also when the song is mixed in halfway
        st["late"] = s.drops > 1 or bool(f.track and f.track.duration and (f.track.elapsed or 0) > 0.5 * f.track.duration)
    alive = min(1.0, 3 * f.energy)
    beats = 0 if f.freeze else dt / span
    st["clock"] += beats + ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 5 * dt)
    clock = st["clock"]
    thump = ear.thump
    storm = s.storm > 0.55
    calm = s.calm > 6 and not storm
    pace = 1 / 8 if calm else 1 / 4
    way = -1 if f.reverse else 1
    st["lead"] += way * beats * pace
    want = 0.75 if calm else 2.0
    st["gap"] += (want - st["gap"]) * (1 - np.exp(-dt / (8 * span if calm else span)))
    lead = stride(st["lead"], 4)
    tail = stride(st["lead"] - st["gap"], 4)
    note = h.note or f.pad["sign"].pressed
    if note:
        st["sign"], st["signs"] = 1.0, st["signs"] + 1
    st["sign"] *= np.exp(-dt / ((0.9 if h.on else 0.4) * span))
    if s.drop:
        st["climb"] = int(np.floor(st["lead"] + 0.5)) % 4
        st["lead"] = float(st["climb"])
    mustard, slate, sodium, paper = c["mustard"], c["slate"], c["sodium"], c["paper"]
    act = min(3, s.opened // 32)
    xyz = st["xyz"]

    if not storm:
        # Lamps on the roof corners come on as the leader walks under them
        for j in range(4):
            near = max(0.0, 1 - abs((lead - j + 2) % 4 - 2) / 0.6)
            if near > 0:
                rgb[f.cube.corner[TOP[j]]] += sodium * (near * (0.35 + 0.35 * thump) * alive)
                if act >= 1:
                    idx, along = f.cube.route(LOW[j], TOP[j])
                    rgb[idx] += sodium * (((along * 9 - clock) % 1 < 0.3) * near * 0.45 * alive)[:, None]
        snake(f, rgb, LOW, lead, 1.1 * f.knob["tail"], mustard * 0.55 * alive, 6)
        snake(f, rgb, LOW, tail, 0.7, slate * 0.5 * alive, 6)
        if act >= 2 and not calm:   # both of them mirrored in the shop windows, one storey up
            snake(f, rgb, TOP, lead + 2, 0.45, mustard * 0.4 * alive * thump)
        if calm:
            # The torch: one hard beam from the follower, sweeping past the leader and back
            a, b, v = spot(LOW, tail)
            here = f.cube.corner_xyz[a] * (1 - v) + f.cube.corner_xyz[b] * v
            off = xyz - here
            yaw = np.arctan2(-here[2], -here[0]) + 0.75 * np.sin(clock * np.pi / 8)
            aim = np.array([np.cos(yaw), 0.55 + 0.45 * np.sin(clock * np.pi / 16), np.sin(yaw)], np.float32)
            aim /= np.linalg.norm(aim)
            far = off @ aim
            wide = np.sqrt(np.maximum((off * off).sum(1) - far * far, 0))
            beam = (far > 0.3) * np.clip((0.30 * far - wide) * 14, 0, 1)
            rgb += (beam * (0.45 + 0.35 * ear.voice) * f.knob["torch"] * alive)[:, None] * slate
    else:
        kind = (s.scene + 2 * st["late"]) % 4
        up = np.clip(s.since, 0, 1)
        fast = clock                       # an edge a beat
        # Left behind: he circles, and every other beat turns his head to check
        st["look"] += ((1 if int(clock) % 4 < 2 else -1) - st["look"]) * min(1.0, 14 * dt)
        slow = st["lead"] * 1.0 - 2
        if s.since < 2:
            # One post the first time. The second time he goes up two at once, and which was he?
            for j in ((st["climb"],) if not st["late"] else (st["climb"], (st["climb"] + 2) % 4)):
                idx, along = f.cube.route(LOW[j], TOP[j])
                rgb[idx] += (np.clip((up * 1.1 - along) * 25, 0, 1) * np.clip(2.2 - s.since, 0, 1))[:, None] * mustard
                burst = np.clip(s.since - 0.8, 0, 1.2)
                if burst > 0:
                    angle(f, rgb, TOP[j - 1], TOP[j], TOP[(j + 1) % 4], burst, mustard * (2.2 - s.since) / 1.4)
        elif kind == 0:
            head = np.floor(fast) + min(1.0, (fast % 1) * 1.5) ** 0.7
            for half in (0, 2):     # him and his reflection, each kicking tiles down the post he turns at
                snake(f, rgb, TOP, head + half, (1.5 if half == 0 else 0.8) * f.knob["tail"], mustard * 0.95)
                dot(f, rgb, TOP, head + half, paper, 0.2)
                post = (int(head) + half) % 4
                idx, along = f.cube.route(TOP[post], LOW[post])
                rgb[idx] += (np.clip((0.85 * (1 - fast % 1) - along) * 25, 0, 1) * 0.9)[:, None] * sodium
        elif kind == 1:
            head = np.floor(fast) + min(1.0, (fast % 1) * 1.7) ** 0.6
            for side in SIDES:
                snake(f, rgb, side, head, 0.55 * f.knob["tail"], mustard * 0.7)
                dot(f, rgb, side, head, paper * 0.9, 0.2)
        elif kind == 2:
            for late, tone in ((2, slate * 0.75), (0, mustard)):
                n = int(np.floor(fast)) - late
                side = SIDES[(n // 4) % 4]
                j = n % 4
                reach = min(1.0, 0.25 + (fast % 1) * 2.5) * (1 if late else 1.0)
                for flip in (0, 7):    # and the same turn at the far corner of the cube
                    angle(f, rgb, side[j - 1] ^ flip, side[j] ^ flip, side[(j + 1) % 4] ^ flip, reach,
                          tone * (1 - 0.3 * (fast % 1)))
        else:
            head = stride(st["lead"] * 2, 2)
            snake(f, rgb, LOW, head, 0.8, mustard * 0.9)
            snake(f, rgb, TOP, 2 - head, 0.8, mustard * 0.5) if st["late"] else None
            snake(f, rgb, LOW, head + 1.25, 0.35, slate)
            for j in range(4):
                idx, along = f.cube.route(LOW[j], TOP[j])
                hit = np.clip(1 - abs((head + 0.3 - j + 2) % 4 - 2) / 0.8, 0, 1)
                rgb[idx] += (((along * 5 - 2 * clock) % 1 < 0.4) * hit * 0.7)[:, None] * sodium
        if kind != 3 and s.since >= 0:
            u = stride(slow, 2)
            dot(f, rgb, LOW, u, slate * 1.3, 0.2)
            a, b, v = spot(LOW, u)
            here = f.cube.corner_xyz[a] * (1 - v) + f.cube.corner_xyz[b] * v
            ahead = f.cube.corner_xyz[b] - f.cube.corner_xyz[a]
            if kind != 2:
                side = (xyz - here) @ (ahead / 2.6) * st["look"]
                low = np.clip((0.12 + 0.28 * side - (xyz[:, 1] + 1.3)) * 14, 0, 1)
                near = np.abs((xyz - here) @ np.cross(ahead / 2.6, (0, 1, 0))) < 0.35
                rgb += ((side > 0.15) * low * near * 0.6 * f.knob["torch"])[:, None] * slate

    rgb *= s.light * (1 - 0.35 * h.shine)
    # The hero: a right-angle sign at the corner he is coming to
    glow = st["sign"] * s.hero_light * alive
    if glow > 0.04:
        k = int(np.floor(st["lead"])) + 1
        ring = LOW
        if storm:
            k, ring = st["signs"], TOP if st["signs"] % 2 else LOW
        a, b, d = ring[(k - 1) % 4], ring[k % 4], ring[(k + 1) % 4]
        reach = 0.22 + 0.33 * min(1.0, h.level) + 0.1 * storm
        angle(f, rgb, a, b, d, reach, (mustard * 0.6 + paper * 0.4) * glow)
    if not storm:
        dot(f, rgb, LOW, tail, slate * 1.2 * alive * s.hero_light, 0.15)
        dot(f, rgb, LOW, lead, (mustard * 0.8 + paper * 0.3) * alive * s.hero_light, 0.17)
    f.light("sign", mustard, 0.3 + 0.7 * st["sign"])
