"""Melisma. A single apricot bead sings on the front left upright, curling a
peach ribbon around the truss as its pitch turns back. In the bridge it floats
back there alone. The first chorus sets five beads singing in canon. The next
turns the answering voices upside down. Every eighth bar they converge.
Under the run, deep violet cups flex with the bass, the kick plucks them
outwards and the snare sends two great wings up from the ends of the phrase.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Melisma", "artist": "Kove", "bpm": 174, "seconds": 234}
SWATCHES = {"vowel": "#ffb665", "tip": "#fff2c4", "loop": "#f83181",
            "cup": "#5413eb", "wing": "#e98dff", "pluck": "#9764ff"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    voices = []
    # The fifth stave runs across the brow. The echoes on the back are fainter.
    for edge in [2, 0, 10, 4, 6]:
        i = np.flatnonzero((g.edge == edge) & ((z > .5) | (cube.edges & (g.lane < .58))))
        u = (x if edge == 10 else y)[i]
        across = (z[i] if edge == 10 else x[i])
        lane = np.where(across > across.mean(), 1., -1.).astype(np.float32)
        voices.append((i, u, lane))
    floor = np.flatnonzero(np.isin(g.edge, [1, 7, 11]) & (z > .16))
    roof = np.flatnonzero(np.isin(g.edge, [3, 9, 10]) & (z > .18))
    def rim(ids):
        a, b = np.abs(x[ids]-.5), np.abs(z[ids]-.5)
        return .5-np.minimum(a, b)
    return dict(h=Hero("voice", 510, 1190), score=Score(), voices=voices,
                floor=floor, rim=rim(floor), front=z[floor] > .5, right=x[floor] > .5,
                roof=roof, arc=rim(roof), side=x[roof] > .5, depth=z[roof],
                pitch=np.full(145, .5, np.float32), volume=np.zeros(145, np.float32),
                pos=.5, breath=0., stroke=9., wing=9., time=0., swap=0, beat=0,
                bass=0., vibrato=0., choir=0.)


def put(rgb, i, tint, level):
    j = np.flatnonzero(level > .011)
    rgb[i[j]] += level[j, None] * tint


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["h"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(pos=.5, breath=0., stroke=9., wing=9., time=0., swap=0,
                 beat=0, bass=0., vibrato=0., choir=0.)
        a["pitch"].fill(.5)
        a["volume"].fill(0.)
    if s.drop:
        a.update(time=0., beat=0, choir=1.)
    elif e.beat:
        a["beat"] += 1
    a["time"] += db
    b = a["beat"]
    answer, reverse = (b//8)%2, (b//16)%2
    burst = max(0., min(1., (12-s.since)/3))
    solo = (not s.drops and b < 8) or (f.track and f.track.phrase and f.track.phrase.kind == "bridge")
    go = 0. if solo else max(burst, s.drive)
    forte = s.since >= 64 and s.storm > .65
    alive = min(1., 4*f.energy)
    choir = 0. if solo else max(go, s.storm)
    a["choir"] += (choir-a["choir"])*(1-np.exp(-db/.7))
    choir = a["choir"]
    a["stroke"] = 0. if e.kick or s.drop else a["stroke"]+db
    a["wing"] += db
    if e.snap or s.drop:
        a["swap"] ^= 1
        a["wing"] = 0.
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-db/.18))
    bass = a["bass"]
    # A short pitch memory measured in beats. A held note moves across the
    # four strips of its truss, a new syllable winds the ribbon tight again.
    a["breath"] = 0. if h.note else a["breath"]+db
    a["vibrato"] += db*(4.8+4*h.shine)
    if h.on:
        dest = .105+.79*h.pitch
    else:
        dest = .48+.28*np.sin(.54*a["time"])
    a["pos"] += (dest-a["pos"])*(1-np.exp(-db/(.105 if h.on else 1.65)))
    p, v = a["pitch"], a["volume"]
    if db > 0:
        # Fractional delay line. Capture the motion even between deck beats.
        n = 24*db
        grid = np.arange(145)
        for line, now in ((p, a["pos"]), (v, max(h.level, 1. if h.note else 0.))):
            line[:] = np.interp(grid-n, grid, line, left=now)
    # A violet bowl on each side of the floor. Off-centre kicks ring the far lip.
    i, r = a["floor"], a["rim"]
    scale = np.where(a["front"], 1., .50).astype(np.float32)
    width = .048 + .125*bass + .038*burst + .07*forte
    radius = .16+.10*np.sin(.785*a["time"])*np.where(a["right"], 1, -1 if answer else 1)
    bowl = np.clip((width-np.abs(r-radius))*32, 0, 1)
    put(rgb, i, c["cup"], bowl*scale*go*(.46+.48*bass))
    u = a["stroke"]
    if u < 1.1:
        gap = (.5-r if reverse else r)-.71*u
        wave = np.clip(1-np.abs(gap+.05)*7.8, 0, 1)
        put(rgb, i, c["pluck"], wave*scale*go)
    # A snare splits the upper rail, fans out into depth and turns down the posts.
    j, r, z = a["roof"], a["arc"], a["depth"]
    t = a["wing"]
    if t < 1.4:
        spread = .5-r+.68*(1-z)
        flare = np.clip(1.55-np.abs(spread-t*1.14)*8.8, 0, 1)
        bright = np.where((a["side"] == a["swap"]) | (z > .7), 1., .33)
        put(rgb, j, c["wing"], flare*bright*go*(1-.45*t))
    if choir > .3 and (answer or forte):
        lace = np.abs(r-.35+.11*np.sin(3.14*a["time"]))
        put(rgb, j, c["loop"], (lace < .043+.023*burst)*choir*(.28+e.air))
    # Closing the gap between echoes makes the five voices resolve in unison.
    converge = min(1., max(0., (31.6-b%32-f.audio.beat)/3.5))
    unfold = min(1., s.since/3)
    canon = min(converge, unfold)
    for k, (idx, y, lane) in enumerate(a["voices"]):
        volume = 1. if k == 0 else choir*(1. if k < 3 else .57)
        if volume < .21 or (k >= 3 and not (s.drops or forte)):
            continue
        order = (0, 2, 1, 4, 3)[k] if answer else k
        delay = int(24*order*canon)
        pos = p[delay]
        mirror = (s.drops >= 2 and k in (1, 3)) ^ (reverse and k == 2)
        if mirror:
            pos += (1-2*pos)*canon
        # An ornamental bend across the face of the post, never off its ends.
        phase = a["vibrato"]-1.5*order
        curl = np.sin(phase)*(.035+.065*choir)*lane
        pos += .045*np.sin(phase*.5)*choir
        size = .055+.039*v[delay]+.027*burst+.019*forte
        gap = np.abs(y-pos-curl)
        if k != 2:
            if u < .94:
                lift = np.clip(1.22-7.4*np.abs(y-.92*u), 0, 1)
                put(rgb, idx, c["cup"], lift*go*volume)
            if t < 1.15 and (k == a["swap"] or reverse):
                put(rgb, idx, c["wing"], (np.abs(y-1.14+t) < .11)*go*volume*(1-.6*t))
        # Each turn leaves two thinner loops behind the pearl.
        for lag in ((8, 19) if k == 0 or forte else (8,)):
            old = p[delay+lag]
            if mirror:
                old += (1-2*old)*canon
            loop = np.abs(y-old-lane*(.13 if lag == 8 else -.14)*np.cos(phase*.51-lag))
            put(rgb, idx, c["loop"], (loop < .032+.012*choir)*volume*(.56 if lag == 8 else .34))
        pearl = np.clip(1.36-gap/size, 0, 1)
        power = volume*(.61+.41*v[delay]+.22*burst+.24*max(0., 1-3*a["breath"]-k))
        rgb[idx] *= (1-.87*pearl[:, None])
        put(rgb, idx, c["vowel"], pearl*power)
        put(rgb, idx, c["tip"], (gap < .024+.02*v[delay])*volume*(.33+.36*v[delay]))
    rgb *= alive*min(1., .24+.095*s.togo)*s.hero_light
