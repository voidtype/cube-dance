"""A dun lyrebird imitates a camera shutter, an amber car alarm and a growling saw.
Its silver plumes pick out the calls while the front repeats the back exactly one bar late.
At the first drop it takes the lead. The fan tips out over the crowd, then splits into
two shaking lyres on the returns. In the break only the bird and its reflection remain."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Emulation - Original Mix", "artist": "Mefjus", "bpm": 172, "seconds": 306}
SWATCHES = {"dun": "#d86932", "alarm": "#ffb000", "saw": "#ff3905",
            "quill": "#4774a9", "tin": "#b5ddff", "eye": "#fff9de"}


def setup(cube):
    x, y, z = cube.xyz01.T
    # A continuous path up one post, over the lintel, and down the other.
    faces = []
    for front in (True, False):
        i = np.concatenate([cube.paths[k + int(front)] for k in (0, 2, 4, 6)] +
                           [cube.corner[k + int(front)] for k in (0, 2, 4, 6)])
        u = np.where(cube.posts, np.where(x < .5, y, 3-y),
                     np.where(y > .5, 1+x, np.where(x < .5, -x, 4-x)))
        faces.append((i, u[i], cube.diagonals[i], cube.rng.random(cube.n)[i]))
    roof = np.concatenate([cube.paths[10], cube.paths[11]])
    return dict(score=Score(), call=Hero("lead", 315, 755), low=Hero("bass", 50, 225),
                faces=faces, roof=(roof, z[roof], x[roof]), tape=[], time=0., kick=9.,
                snap=9., foot=0, eye=0, note=9., side=1, pitch=.5, chain=0., count=0)


def paint(rgb, i, mask, colour, power):
    j = i[mask]
    for k in range(3):
        rgb[j, k] += colour[k]*power


def render(f, rgb):
    st, c = f.state, f.colour
    h, low = st["call"], st["low"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    low.hear(f.audio, e, f.dt, s.span)
    if f.discontinuity:
        st.update(time=0., tape=[], kick=9., snap=9., note=9., chain=0., count=0)
    st["time"] += dt
    t = st["time"]
    if s.drop:
        st["count"] = e.beats
    block = (e.beats-st["count"]) // 8
    scene = (s.scene + s.drops) % 4
    go = max(s.drive, .95*max(0., min(1., (13-s.since)/3)))
    spread = max(0., min(1., (12-s.since)/3))
    for key, hit in (("kick", e.kick), ("snap", e.snap), ("note", h.note)):
        st[key] = 0. if hit else st[key]+dt
    if e.kick:
        st["foot"] ^= 1
    if e.snap:
        st["eye"] ^= 1
    if h.note:
        st["side"] *= -1
        st["pitch"] = h.pitch
    if low.note:
        st["chain"] += .104
    st["chain"] += dt*(.12 + .74*low.pitch + .3*e.rumble) * (1 if block%2 else -1)
    # Tape the geometry and dynamics, not the pixels. The deck can change speed
    # during an impression without changing its four-beat delay.
    now = (t, st["kick"], st["snap"], st["foot"], st["eye"], st["chain"],
           low.level, e.rumble, go, scene, block)
    tape = st["tape"]
    if dt > 0 or not tape:
        tape.append(now)
    while len(tape)>1 and tape[1][0] <= t-4:
        tape.pop(0)
    old = tape[0] if t>=4 else now
    leads = s.drops > 0 and s.calm < 6
    alive = min(1., f.energy*3)
    build = min(1., .25 + .085*max(0., s.togo))
    for front, (i, u, lace, grain) in zip((True, False), st["faces"]):
        live = front == leads
        _, kick, snap, foot, eye, phase, growl, weight, drive, act, phrase = now if live else old
        gain = (1 if front else (.37 if leads else .55))*(.85+.15*drive)
        if not front and leads and (phrase%4 == 3 or s.since < 2):
            gain *= .34
        # Double siren bursts spread up and away from the foot, swapping sides.
        d = u if foot ^ (phrase//2%2) else 3-u
        if kick < .92:
            centre = .10+.89*kick
            pair = (np.abs(d-centre)<.12) | (np.abs(d-centre+.43)<.09)
            if spread or (act in (1,3) and phrase%2 and drive > .5):
                pair |= np.abs(3-d-centre) < .11
            paint(rgb,i,pair,c["alarm"], gain*(1.-.78*kick)*(.37+.49*drive))
        # Camera iris opens in two blades, from a different elbow on each snap.
        if snap < .76:
            r = np.abs(u-(1 if eye ^ (phrase%2) else 2))
            shutter = np.abs(r-.98*snap)<.142
            paint(rgb,i,shutter,c["eye"],gain*(1-snap)*(.44+.37*drive))
        # Chain teeth cut out of a red bar. The bass changes both throw and speed.
        reach = .09 + (.18+.53*max(growl,weight))*drive
        v = u if (phrase//2+act)%2 else 3-u
        if spread or (act==3 and phrase%2):
            v = np.minimum(u,3-u)
        teeth = (v + phase + .048*(grain-.5)) % (.24 if act<2 else .32)
        cut = (v < reach) & (v > -.32) & (teeth < .089+.046*growl)
        paint(rgb,i,cut,c["saw"],gain*(.30+.65*max(growl,weight))*(.6+.4*drive))
        if front:
            paint(rgb,i,(np.abs(u)<.20)&~lace,c["dun"],.68)
            paint(rgb,i,(np.abs(u)<.09)&lace,c["eye"],.42+.47*h.level)
    # The two outside feathers pitch forward over the side rails. Air rattles
    # their detached tips, leaving clean gaps between the barbs.
    i, z, x = st["roof"]
    lean = .18 + .63*(1-min(1.,s.since/3)) if s.since<3 else .20+.20*np.sin(t*1.57)
    shaft = z + .06*np.sin(19*t+6*x)*e.air
    tips = ((shaft-lean)%.31 < .113) & (z > .86-.33*go-.52*spread)
    paint(rgb,i,tips,c["tin"],(.24+.43*e.air+.12*spread)*(.6+.4*go))
    rgb *= alive*s.light*build*(1-.23*h.shine)
    # The bird's long curled tail. A new call flips its hooked tip across the arch.
    i,u,lace,grain = st["faces"][0]
    bend = .11*np.sin(1.57*t) + .048*go*np.sin(18*t)
    middle = 1.5 + st["side"]*(.76-.59*st["pitch"]) + bend
    folded = s.drops>=2 and go>.45 and block%2 or block%4==3 or spread>0
    d = np.abs(u-middle)
    if folded:
        d = np.minimum(d,np.abs(3-u-middle))
    width = .31+.17*go+.29*spread
    fan = (d<width) & ((d+.09*st["note"])%.19 < .085)
    paint(rgb,i,fan,c["quill"],(.56+.28*go)*alive*build*s.light)
    hit = max(h.level, max(0.,1-2.8*st["note"]))
    tip = (d < .09+.09*hit) | ((d > width-.054) & (d<width))
    paint(rgb,i,tip,c["tin"],(.33+.66*hit+.18*spread)*s.hero_light*alive)
    if spread:
        paint(rgb,i,lace,c["eye"],spread*(.65+.28*e.thump)*alive)
    # Leave a perched silhouette as the last sound goes away.
    if alive < .6:
        paint(rgb,i,np.abs(u)<.18,c["dun"],(.6-alive)*.54*s.light)
    # Roll off highlights where the shutter and feather cross.
    np.minimum(rgb, .88, out=rgb)
