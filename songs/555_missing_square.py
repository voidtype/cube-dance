"""Move It. Eleven chunky sliding tiles and a conspicuously vacant twelfth seat.
The bass shoves a train of tiles into the hole, with a red enamel stop on the leading
tile. The kick rams the tray forward, the snare rattles the upper catches. In the
break only the numbers remain. The drop clicks the picture into order for one beat,
then scrambles it again. On the rematch the colours solve in opposing pairs."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Move It", "artist": "Reso", "bpm": 172.0, "seconds": 306}
SWATCHES = {"cobalt": "#2906ff", "sulphur": "#dbff00", "stop": "#ff2806",
            "chrome": "#cabfff", "violet": "#8400fa"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.T
    # A corner is a tile in its own right. Each beam has two more seats.
    face = np.flatnonzero(z >= .999)
    u, v = x[face], y[face]
    pos = np.where(abs(u) > abs(v), np.where(u > 0, 4.5 - 1.04*v, 10.5 + 1.04*v),
                   np.where(v > 0, 1.5 + 1.04*u, 7.5 - 1.04*u))
    pos = np.where(g.corner[face], np.where(v > 0, np.where(u < 0, 0, 3),
                                          np.where(u > 0, 6, 9)) + .9 * (u*np.sign(v)-v*np.sign(u)), pos)
    # Clockwise from the upper left. Keep the depth of a tile dark behind its bevel.
    bevel = ~g.corner[face] | (z[face] > 1.28)
    rail = np.flatnonzero(cube.rails & (abs(z) < .999))
    lock = np.flatnonzero(g.corner & (z < 0))
    rear = np.flatnonzero(g.post & (z < 0))
    return dict(score=Score(), bass=Hero("bass", 64, 245), riff=Hero("lead", 332, 930),
                face=face, pos=pos, bevel=bevel, rail=rail, depth=(z[rail]+1)/2,
                upper=y[rail]>0, right=x[rail]>0, lock=lock, high=y[lock]>0,
                cross=cube.diagonals[lock], rear=rear, height=y[rear], hand=x[rear]>0,
                tiles=np.array([2, 1, 2, 0, 1, 2, 2, 1, 1, 2, 1, 2]), hole=3,
                slide=2., count=0, punch=3., catch=3., sign=1, size=1, turn=0,
                pick=1, fill=0., bright=0., pin=0., air=0.)


def draw(rgb, index, amount, tint):
    lit = np.flatnonzero(amount > .01)
    if lit.size:
        rgb[index[lit]] += tint * amount[lit, None].astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    bass, h = st["bass"], st["riff"]
    s = st["score"].follow(f, bass)
    e, dt = s.ear, f.dt/s.span
    h.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        st.update(slide=2., count=0, punch=3., catch=3., hole=3, turn=0, air=0.,
                  tiles=np.array([2, 1, 2, 0, 1, 2, 2, 1, 1, 2, 1, 2]), pin=0., bright=0., fill=0.)
    for name in ("slide", "punch", "catch"):
        st[name] += dt
    if e.kick:
        st["punch"] = 0.
    if e.snap:
        st["catch"] = 0.
        st["turn"] ^= 1
    if h.note:
        st["pick"] = int(h.pitch * 11.99)
        st["pin"] = 1.
    st["pin"] *= np.exp(-dt/.42)
    st["fill"] += (e.rumble - st["fill"]) * (1 - np.exp(-dt/.18))
    st["bright"] += (bass.level - st["bright"]) * (1 - np.exp(-dt/.15))
    st["air"] += (e.air - st["air"]) * (1 - np.exp(-dt/.23))
    second = s.drops > 1
    if f.track and f.track.phrase:
        second |= any(p.kind == "down" and p.time < f.track.phrase.time for p in getattr(f.track, "phrases", ()))
    solved = s.since < 1
    big = np.clip((12 - s.since)/4, 0, 1)
    go = max(big, s.drive)
    beat = int(s.since + .05) if s.drops else e.beats
    row = (beat // 8) % 4
    if s.drop:
        st["tiles"][:] = ([2,1,1,2,2,2,2,1,1,2,2,2] if second else [1,2,1,2,1,2,1,2,1,2,1,2])
        st.update(hole=0 if second else 7, slide=2., count=0, punch=0., catch=0.)
    tiles = st["tiles"]
    # Store the board at rest. Until the clunk, sample its moving part one seat behind.
    if not solved:
        tiles[st["hole"]] = 0
        if st["slide"] >= .35 and (bass.note or (e.kick and st["slide"] > .72)
                                     or (go < .4 and h.note and st["slide"] > 1.)):
            count = st["count"]
            sign = (1,1,-1,1,-1,-1,1,-1)[count % 8] * (-1 if row & 1 else 1)
            size = min(5, 1 + int(3.6*bass.pitch) + (row >= 2) + (s.scene % 3 == 1))
            seats = (st["hole"] + sign * np.arange(size+1)) % 12
            tiles[seats[:-1]] = tiles[seats[1:]]
            tiles[seats[-1]] = 0
            st.update(hole=seats[-1], sign=sign, size=size, slide=0., count=count+1)
    t = min(1., st["slide"]/.34)
    recoil = (1-t)**2 * (1-2.7*t)
    pos = st["pos"]
    face = st["face"]
    dist = (st["sign"]*(st["hole"]-pos) + .5) % 12 - .5
    moving = (dist < st["size"]+.5) & (dist >= -.5) & ~np.bool_(solved)
    sample = pos - st["sign"]*recoil*moving
    seat = np.floor(sample+.5).astype(int)
    label = tiles[seat % 12]
    label[moving & (dist + recoil > st["size"] + .5)] = 0
    offset = sample - seat
    centre = abs(offset)
    lead = moving & (centre < .43) & ((seat % 12) == (st["hole"]-st["sign"]*st["size"]) % 12)
    # In the breakdown, the heavy tiles shrink down to their registration marks.
    # A bank of four seats retracts into the tray in the rests. The next
    # eight beats draw it out on the opposite side, one rumble at a time.
    bank = (seat + 3*row + 6*(s.scene % 2)) % 12
    small = (bank < (4 if go > .45 else 8)) & ~moving
    cut = .133 + .135*go + .045*st["bright"] + .117*big
    cut = np.where(small, cut*(.22 + .56*go + .22*big), cut)
    visible = st["bevel"] | solved | (big > .7)
    solid = (centre < cut) & visible
    tone = (.38 + .4*go + .27*big) * (1 - .28*st["pin"])
    active = (label != 0) & (visible | (centre < .045))
    draw(rgb, face, solid * (label == 1) * tone, c["cobalt"])
    draw(rgb, face, solid * (label == 2) * tone * .85, c["sulphur"])
    # A double score on every third slab. Lead notes punch chrome pins into a pair.
    etch = (abs(centre - .12) < .035) & ((seat + row) % 3 == 0)
    pin = ((seat-st["pick"]) % (6 if go > .45 else 12) == 0) & active
    draw(rgb, face, etch * active * (.32+.4*st["air"]), c["chrome"])
    draw(rgb, face, pin * (centre < .44) * max(st["pin"], .65*h.level), c["chrome"])
    stop = ((seat % 12) == (st["hole"] + st["sign"]) % 12) & (offset*st["sign"] < -.11)
    if not solved:
        rim = (stop | (lead & (offset*st["sign"] < -.05))) & active & (centre < .43)
        rgb[face[rim]] *= .14
        draw(rgb, face, rim * (.75 + .32*(1-t) + .25*bass.level), c["stop"])
    # The two plungers drive the underside towards the audience. On the return,
    # catches on the roof shoot backwards and a red cap hits the other end.
    if go > .25:
        z, up = st["depth"], st["upper"]
        k, a = min(1., st["punch"]/.86), min(1., st["catch"]/.72)
        lo = z - (1.25*(1-(1-k)**2)-.14)
        hi = 1-z - (1.35*a-.12) + .14*(st["right"] != st["turn"])
        drive = go*(.73+.25*big)
        draw(rgb, st["rail"], ~up * (abs(lo)<.35) * (1-k**3) * drive, c["stop"])
        draw(rgb, st["rail"], up * (abs(hi)<.32) * (1-a*a) * drive, c["chrome"])
        stops = np.where(st["high"], (1-a)**2, (1-k)**2)
        draw(rgb, st["lock"], st["cross"] * np.maximum(stops,big*.77) * drive, c["sulphur"])
        # Opposing blocks grip the bass from the back, seen through the open tray.
        height = st["height"] * np.where(st["hand"] ^ bool(row & 1), 1., -1.)
        grab = abs(height - .82 + 1.45*st["fill"])
        draw(rgb, st["rear"], (grab < .12+.27*st["bright"]+.32*big) * drive, c["violet"])
        # Front impact strips cross the seams but never the empty seat.
        kick = (pos > 5.55) & (pos < 9.45) & (abs(pos-7.5) < 2.1*(1-k))
        clap = (pos > -.4) & (pos < 3.45) & (abs(pos-1.5) > 1.7*a)
        draw(rgb, face, kick * active * drive * (1-k)*(.23 if solved else .9), c["stop"])
        draw(rgb, face, clap * active * drive * (1-a)*(.17 if solved else .75), c["chrome"])
    rgb *= min(1., 3.3*f.energy) * s.light * (.26+.74*min(1., s.togo/8)) * (1+.2*big)
