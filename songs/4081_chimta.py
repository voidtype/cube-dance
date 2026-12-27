"""A chimta opens over the dancers. Each lead attack pinches a pair of gold
jingles together, high calls above and low replies below. Vermilion heels drive
the jaws wide at the drop and peacock tassels whip out of the hinges. Only
loose, ringing brass remains in the break. The return turns the instrument
on end and sets the two pairs playing against one another. For the last drop
the whole cube is one brass bell, struck by every kick."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Punjabi", "artist": "Timmy Trumpet/Dimatik", "bpm": 149.92, "seconds": 210}
SWATCHES = {"brass": "#ffb000", "glint": "#ffe07a", "heel": "#e06a00", "silk": "#0a6cff"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Each piece has a centre line and two ends. Corners belong to the hinges.
    cross = ~g.post & ~g.corner & (np.abs(x) < np.abs(z))
    groups = []
    for mask, axis, half, near in ((cross, x, y, z), (g.post, y, x, z),
                                    (~cross & ~g.post & ~g.corner, z, x, y)):
        i = np.flatnonzero(mask)
        u = axis[i].astype(np.float32)
        u /= np.max(np.abs(u))
        groups.append((i, u, np.abs(u), (half[i] > 0), near[i] > 0, g.lane[i] > .58,
                       np.where(near[i] > 0, 1., .33).astype(np.float32)))
    joints = np.flatnonzero(g.corner)
    return dict(score=Score(), horn=Hero("lead", 300, 855), groups=groups,
                joints=joints, diag=cube.diagonals[joints], high=y[joints] > 0,
                close=z[joints] > 0, slope=x[joints]*y[joints] > 0,
                start=0, time=0., kick=4., bell=4., clap=4., low=0., hand=0,
                ring=np.full(2, 9.), key=np.array([.27, .66]), count=0)


def last_drop(f, drops):
    """Is this the final run of choruses, or anything after it?"""
    t = f.track
    if t is None or not t.phrases or t.elapsed is None:
        return drops >= 5
    start, before = None, None
    for p in t.phrases:
        if p.kind == "chorus" and before != "chorus":
            start = p.time
        before = p.kind
    return start is not None and start > 60 and t.elapsed >= start - .05


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["horn"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(kick=4., bell=4., clap=4., time=0., hand=0, start=0, count=0, low=0.)
        st["ring"][:] = 9
    if s.drop:
        st["start"] = e.beats
        st["ring"][:] = 0
        st["count"] = 0
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["clap"] = 0. if e.snap or s.drop else st["clap"] + dt
    if e.snap:
        st["hand"] ^= 1
    st["low"] += (e.rumble - st["low"]) * (1 - np.exp(-dt * 9))
    if last_drop(f, s.drops):
        # Nothing but the kick: every light at once, one colour, dark in between.
        # A double kick rings the bell once: never more than three flashes a second.
        st["bell"] = 0. if st["kick"] == 0. and st["bell"] > .8 else st["bell"] + dt
        hit = min(1., 3.6*f.energy) * np.exp(-max(0., st["bell"] - .12) / .24)
        if hit > .02:
            rgb[:] = c["brass"] * hit
        return
    beat = e.beats - st["start"]
    eight = (beat // 8) % 4
    turn = (s.scene + s.drops // 2) % 3
    upright = (turn == 1) ^ (eight == 2)
    impact = min(1., max(0., (10 - s.since) * .5))
    # Keep the weight of the chorus through the little gaps between drum fills.
    chorus = f.track and f.track.phrase and f.track.phrase.kind == "chorus"
    floor = .66 * min(1., f.energy * 2) if chorus and s.drops and s.calm < 8 else 0.
    drive = max(s.drive, impact, floor)
    taut = min(1., max(0., s.togo * .125))
    gain = min(1., 3.6*f.energy)
    base = gain * s.light * (.28 + .72 * taut) * (.77 + .23 * impact)
    lead = gain * s.hero_light * (.61 + .39 * taut)
    k, a, bass = st["kick"], st["clap"], st["low"]
    st["ring"] += dt
    if h.note:
        # The pitch chooses which hand squeezes. Repeated calls alternate
        # when the second player joins in.
        which = int(h.pitch > .44) if eight < 2 else st["count"] % 2
        st["count"] += 1
        st["ring"][which] = 0.
        st["key"][which] = h.pitch
    hat = e.air * max(0., 1 - 5 * abs(f.audio.beat - .5))
    # Four squares of lacing are the hinges. A hat strikes just the cross.
    active = (st["slope"] == bool(st["hand"])) & st["close"]
    feet = ~st["high"] if eight < 2 else ~st["slope"]
    hinges = active & (st["diag"] | (a < .24))
    heel = feet * (st["close"] | st["diag"]) * drive * (.19 + .78 * e.thump)
    chime = hinges * (.35 + .65 * e.crack) * (.42 + .58 * drive)
    chime += (st["high"] & st["diag"]) * hat
    if impact:
        chime += st["close"] * (~st["diag"]) * impact * .61
    for j in range(3):
        rgb[st["joints"], j] = base * (heel * c["heel"][j] + chime * c["brass"][j])

    for m, (ix, u, d, hand, near, thread, back) in enumerate(st["groups"]):
        if m == 2:
            # Footfalls wave back along the side beams, answered by high hats.
            from_front = (1 - u) * .5
            foot = (np.abs(from_front - 1.35*k) < .145 + .13*impact) & ~near
            off = (np.abs(from_front - .43) < .27) & near & thread
            tap = foot.astype(np.float32) * max(0., 1 - k) * drive
            tick = off.astype(np.float32) * hat
            for j in range(3):
                rgb[ix,j] = base * (c["heel"][j]*tap + c["glint"][j]*tick)
            continue

        main = m == int(upright)
        # Bass twists the two ends against one another. The kick compresses
        # the red end stops into the gap, alternating feet every eight.
        reverse = (hand != (u > 0)) if eight % 2 else hand
        reach = .045 + drive * (.07 + .21*bass) + .074*impact
        reach = reach * np.where(reverse, 1., .58).astype(np.float32)
        lip = 1 - d
        stops = (lip < reach) & (near | thread)
        stamp = max(0., 1 - 1.22*k)
        if m == 0:
            step = (np.abs(lip - .89 * stamp) < .16) & (~hand | (eight == 3))
        else:
            step = (np.abs(u + .87 - 1.42 * min(k, 1.)) < .24)
        red = stops.astype(np.float32) * (.33 + .54*bass + .29*impact) * drive
        red += step * stamp * drive
        red[~near & ~thread] = 0
        # A clap unfurls silk from two opposite hinges, exposing a split tail.
        direction = np.where(hand == st["hand"], u, -u)
        if eight & 1:
            direction = -direction
        curl = 1. - direction - min(2., a * 2.22)
        ribbon = ((np.abs(curl) < .23) | ((curl < -.38) & (curl > -.55) & thread))
        silk = ribbon.astype(np.float32) * max(0., 1 - .84*a) * (.32 + .81*drive)
        if impact and not main:
            silk += ((d > .41) & (d < .78) & thread) * (.63*impact)
        if not main:
            silk += (np.abs(d - (.23 + .43*bass)) < .085) * (.34 + .56*bass) * drive
        silk[~near & ~thread] = 0

        brass, glint = np.zeros_like(u), np.zeros_like(u)
        if main or eight in (1, 3) or impact:
            for side in (0, 1):
                age = float(st["ring"][side])
                pitch = float(st["key"][side])
                open_at = .21 + .49*pitch
                if age < .16:
                    spread = open_at * age / .16
                else:
                    spread = open_at + .13*np.sin(21*age)*np.exp(-2*age)
                if s.since < .6:
                    spread = .12 + 1.16*s.since
                if age > 2:
                    spread += .11*np.sin(st["time"]*1.57 + np.pi*side)
                strength = max(0., 1 - age/1.45)
                width = .105 + .088*strength + .046*impact
                dist = np.abs(d - float(spread))
                discs = (dist < width) & (hand == side) & (near | (thread & (drive > .5)))
                if not main:
                    discs &= near
                    if impact and s.since > .6:
                        discs &= (hand == ((beat // 2) % 2))
                brass[discs] = (.45 + .74*strength + .24*h.shine) * (1 if main else .63)
                glint[discs & (dist < .045)] = .25 + .75*strength
        # Cutting away the lower layer keeps the brass legible against the moving silk.
        ground = base * back
        ground[brass > 0] = 0
        metal = lead * back
        for j in range(3):
            rgb[ix,j] = (red*c["heel"][j] + silk*c["silk"][j])*ground + (
                brass*c["brass"][j] + glint*c["glint"][j])*metal
