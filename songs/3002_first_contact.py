"""Are We Alone. The receiver prints blue snow down its screen, past one amber desk lamp.
A tone leaves successively lower points on the rods of the front aerial. At lock the
points join into a sloping green stroke, bending round the header and foot. The far
aerial sends each mark back inverted. The big breaks trade sender and receiver,
then the two start speaking over one another in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Are We Alone", "artist": "Document One", "bpm": 172.0, "seconds": 257}
SWATCHES = {"snow": "#6c95cb", "desk": "#ff990e", "signal": "#68ff05",
            "answer": "#00ce74", "point": "#e2ffbc"}
KNOBS = {"scan": Knob(1, .35, 2), "bandwidth": Knob(1, .55, 1.6)}
PADS = {"call": Pad("fire", "point"), "duplex": Pad("toggle", "answer")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unfold two halves of the screen. Positive distances run down from roof centre.
    u = np.where(cube.posts, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    front = (z>.76) & (cube.posts | cube.corners | (abs(x)<abs(z)))
    back = (z<-.76) & (cube.posts | cube.corners | (abs(x)<abs(z)))
    screen = np.flatnonzero(front | back)
    side = np.flatnonzero(~(front | back))
    # Cache four directions of travel, including the shear across a post.
    paths = {}
    shear = (abs(z)-.88)*.96 + (abs(x)-.88)*cube.posts*.74
    for right in (False,True):
        for answer in (False,True):
            for pair in (False,True):
                mask = ((x>0)==(right ^ answer))
                mask &= (back | (front & pair)) if answer else front
                idx = np.flatnonzero(mask)
                paths[right,answer,pair] = (idx, (4-u[idx] if answer else u[idx])-shear[idx],
                                            np.where(back[idx],.62,1.).astype(np.float32))
    return dict(paths=paths, score=Score(), hero=Hero("lead", 295, 780), g=g, u=u[screen],
                screen=screen, side=side, rear=back[screen], right=x[screen]>0,
                lamp=np.flatnonzero(g.gaps[:,1]<.117),
                noise=cube.rng.random((12,cube.n)).astype(np.float32),
                scan=0., k=9., sn=9., dots=[], n=0, lock=0, start=0,
                fresh=True, bass=0., rest=0., armed=False)


def put(rgb, i, tone, v):
    j = np.flatnonzero(v>.012)
    if j.size:
        q = i[j]
        value = v[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[q,channel] += tone[channel]*value


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",295,780), k=9., sn=9., dots=[], n=0, lock=0,
                 start=0, fresh=True, bass=0., rest=0., armed=False)
    h, g = a["hero"], a["g"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if a["fresh"] and f.track and f.track.phrase:
        a["fresh"] = False
        if f.track.phrase.kind != "chorus" and any(
                p.kind=="chorus" and p.time<(f.track.elapsed or 0) for p in f.track.phrases):
            a.update(lock=1, start=-32)
    a["scan"] += b*f.knob["scan"]*(.48+.52*s.drive)
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.16))
    a["k"] = 0 if e.kick or s.drop else a["k"]+b
    a["sn"] = 0 if e.snap else a["sn"]+b
    # The second long break has no chorus marker. Reacquire after the bass returns.
    a["rest"] = a["rest"]+b if s.drive<.38 else 0.
    if a["rest"]>14 and a["lock"]:
        a["armed"] = True
    if s.drop or (a["armed"] and e.beat and s.drive>.78):
        a.update(start=e.beats, lock=a["lock"]+1, armed=False, n=0, dots=[])
    n = e.beats-a["start"]
    locked = a["lock"]>0 and not a["armed"]
    surge = float(locked and n<9)
    go = max(s.drive,surge)
    flip = bool((n//8+a["lock"])%2)
    act = (n//32+a["lock"])%4
    both = f.pad["duplex"].active or (locked and (n//16%2 or a["lock"]>1))
    gain = min(1.,.16+3*f.energy)
    width = f.knob["bandwidth"]
    i, u, rear = a["screen"], a["u"], a["rear"]
    lead = (a["right"]==flip) ^ rear
    # A raster return down the posts, skewed across the rails. Its grain renews
    # behind the scan, so individual pixels persist instead of flickering white.
    scan = a["scan"]
    row = (g.y + .34*g.x + .15*g.z)*2.45 + scan
    line = row-np.floor(row)
    snow = a["noise"][int(scan*2)%12]
    texture = (snow < (.133+.07*e.air+.044*go))*(.21+.17*go)*np.clip(1.5-2.25*line,0,1)
    if locked:
        texture[i] *= (~lead)*.56*(1-surge)
    put(rgb,np.arange(g.n),c["snow"],texture*np.where(g.z>0,1.,.69))
    rgb[a["lamp"]] += c["desk"]*(.40+.26*e.voice)*(1-.84*surge)

    # Kick stamps a pair of outward brackets into the bottom row. The snare
    # erases the top row from the outside in and leaves two sharp return bars.
    k, sn = a["k"], a["sn"]
    d = np.where(u>2,4-u,u)
    power = np.where(rear,.08,1.)*(.25+.75*go)
    foot = (u>2)*(np.abs(d-.17-1.15*min(1,k))<.23)*max(0,1-k*.86)
    crown = (u<2)*(np.abs(d-1.18+min(1,sn)*1.24)<.21)*max(0,1-sn)
    put(rgb,i,c["desk"] if not locked else c["signal"],foot*power*.92)
    put(rgb,i,c["snow"],crown*power*1.12)
    j = a["side"]
    z = g.z[j]
    low = a["bass"]
    delay = np.abs(z-.56*np.sin(scan*1.42+g.x[j]*2))
    put(rgb,j,c["answer"] if locked else c["snow"],
        (delay<.12+.26*low)*(.26+.42*low)*go)
    put(rgb,j,c["snow"],(np.abs(z+.85-1.75*sn)<.19)*(g.y[j]>0)*power.max()*.8)

    # Carrier. The mark shears across the four strips from one side of
    # a post to the other. A second, contrary mark grows on the far side.
    v = np.where(rear,4-u,u) if act!=3 else np.where(a["right"],u,4-u)
    if locked:
        phase = .5+.5*np.sin(scan*(.83 if act%2 else 1.47))
        center = .85+2.30*phase
        length = (.42+.50*low+.26*e.thump)*width
        bar = (np.abs(v-center)<length)
        if surge:
            bar = (v < 3.68) & (v > .32) & (~rear | (v < .55+n*.56))
        gaps = (np.cos(v*8+scan*2)>.18) if act==2 and not surge else 1.
        put(rgb,i,c["signal"],bar*lead*~rear*gaps*(.57+.23*low+.17*surge)*go)
        put(rgb,i,c["answer"],bar*lead*rear*(.38+.26*surge)*go)
        if both and not surge:
            put(rgb,i,c["answer"],(abs(4-v-center)<length*.68)*~lead*go*.63)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))

    # Every new tone burns a point into the phosphor. Keep its position for
    # the answering aerial even when the next eight beats swap the two.
    if h.note or f.pad["call"].pressed or s.drop:
        a["n"] += 1
        at = .49+.40*(a["n"]%8)+.23*(h.pitch-.5)
        a["dots"] = a["dots"][-4:]+[[0.,at,flip]]
    for dot in a["dots"]:
        age, where, right = dot
        dot[0] += b
        for reply in range(1+int(locked or bool(both))):
            lag = age-.65*reply
            if lag<0 or lag> (2.7 if locked else 4.):
                continue
            idx, loc, depth = a["paths"][right,reply,bool(both)]
            r = abs(loc-where)
            ink = np.exp(-lag/(1.0 if locked else 1.65))
            mark = (r<(.103+.085*np.exp(-lag))*width)*depth
            put(rgb,idx,c["point"] if lag<.5 else c["signal"],mark*(ink*s.hero_light))
    a["dots"] = [q for q in a["dots"] if q[0]<5]
    rgb *= gain
