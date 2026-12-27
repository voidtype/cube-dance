"""What I've Always Waited For. Two broken halves of one friendship necklace hang
apart on the front. A sung note sets a stone on one half, its mate answers on the other.
The kicks tug the lower links, snares send a glint out from the clasp. As the halves
approach, their jagged tips fit together. On impact the enamels run through each
other, round and round. Next time each side unfolds into a necklace of its own."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "What I've Always Waited For", "artist": "Nu:Logic", "bpm": 174.0, "seconds": 348}
SWATCHES = {"lagoon": "#00d5cd", "coral": "#ff4352", "pearl": "#fff2ce", "gold": "#ffa234"}
KNOBS = {"links": Knob(1., .55, 1.45), "swing": Knob(1., 0., 2.)}
PADS = {"clasp": Pad("fire", "pearl"), "twins": Pad("toggle", "lagoon")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unroll the left and right half separately. The clasp and pendant
    # sit at 0 and 2. Keep the lacing at a corner together as a single link.
    def chain(a, b, normal):
        r = np.maximum(abs(a), abs(b)) + .0001
        u = np.where(abs(a) > abs(b), 1 - .5*b/r,
                     np.where(b > 0, .5*abs(a)/r, 2 - .5*abs(a)/r))
        i = np.flatnonzero((normal > .82) | ((normal < -.82) & (r>.955) & ~cube.diagonals))
        return i, u[i], np.sign(a[i]), normal[i], (r[i] > .96), cube.diagonals[i]
    return dict(hero=Hero("voice", 310, 860), score=Score(), face=chain(x,y,z),
                sides=chain(z,y,x), depth=np.flatnonzero(cube.rails & (abs(z)<.8)),
                x=x, y=y, z=z, turn=0., t=0., kick=9., snap=9., join=99.,
                last=0, stones=[], hand=1, start=0, bass=0.)


def tint(rgb, i, mask, dye):
    j = np.flatnonzero(mask > .012)
    if j.size:
        rgb[i[j]] += mask[j,None] * dye


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(stones=[], kick=9., snap=9., join=99., turn=0., start=0,
                 hero=Hero("voice",310,860), last=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    t = v["t"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.28))
    bass = v["bass"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["clasp"].pressed:
        v.update(join=0., start=e.beats, turn=0.)
        if s.drop:
            v["last"] = s.drops
            if f.track and f.track.phrase:
                v["last"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
    else:
        v["join"] += b
    age = v["join"]
    hit = min(1.,max(0.,(10-age)/2))
    n = e.beats-v["start"]
    act, swap, flip = n//32%4, n//8%2, n//16%2
    go = max(s.drive, hit)
    joined = age < 10 or (s.drops and s.storm>.52 and s.calm<5 and s.togo>12)
    twins = f.pad["twins"].active or (joined and (v["last"]%2==0) != (act==2))
    k, snap = v["kick"], v["snap"]
    swing = f.knob["swing"]
    v["turn"] += b*(.082+.21*bass+.09*hit)*(-1 if flip else 1)*swing
    tension = min(1.,max(0.,1-s.togo/32))
    gap = 0. if joined else (.50-.24*go+.09*np.sin(t*.42))*(1-.91*tension)
    # The chain shortens on a kick, then pays out again under the weight of the stone.
    tug = .26*np.exp(-k*2.4)*np.cos(5*k)*go
    if h.note:
        v["hand"] *= -1
        v["stones"] = v["stones"][-1:] + [[0., .42+1.16*(1-h.pitch), v["hand"]]]
    for stone in v["stones"]:
        stone[0] += b
    v["stones"] = [stone for stone in v["stones"] if stone[0]<1.55]

    # The two tails of chain over the shoulder, drawn towards the crowd by the bass.
    i = v["depth"]
    d = v["z"][i]
    top = v["y"][i]>0
    links = np.abs(np.sin((d-.85*bass-.13*t)*11)) < .56
    run = np.abs(d+.69-1.55*min(1.,k*1.6))
    tint(rgb,i,links*(d>.32-1.25*bass)*(.18+.42*go)*(1-.8*twins), c["lagoon"])
    tint(rgb,i,(run<.29)*(~top)*max(0.,1-k)*go, c["coral"])
    tint(rgb,i,links*top*e.air*go*(.5+.5*swap),c["gold"])

    def necklace(group, side):
        i, u, sign, normal, rim, lace = group
        front = normal>0 if not side else sign>0
        weight = np.where(front,1.,.20+.39*go).astype(np.float32)
        if side:
            weight *= .8
        else:
            weight *= np.where(front,1.,.17 if twins or go<.35 else .8)
        pos = sign*u
        shift = v["turn"] if joined else .1*swing*np.sin(t*.47)
        if side:
            shift = -shift*np.sign(normal)
        if act==1:
            shift = shift + .32*np.sin(t*.76)*np.sign(normal)
        if act==3:
            shift = shift + .27*sign*e.crack
        q = pos-shift-sign*tug*(u*.5)
        red = np.sin(q*np.pi*.5) > 0 if joined else sign>0
        if swap:
            red = ~red
        # Raised rims, hollow centres. The inlay runs along the inside rods only.
        count = (6,5,7,4)[act]
        tooth = q*count
        link = np.abs(tooth-np.rint(tooth))
        width = (.115+.052*go+.036*bass+.076*hit)*f.knob["links"]
        end = np.minimum(u,2-u)-gap
        active = (end>=0) & ((link<width) | (rim & (link> .422)) | (lace & (go>.45) & (red == bool(flip))))
        power = (.50+.26*go+.30*hit)*weight*active
        if side:
            power *= (.6+.4*(normal*sign>0))
        tint(rgb,i,power*red,c["coral"])
        tint(rgb,i,power*~red,c["lagoon"])
        # The two chipped ends and the moving line where the metals fuse.
        seam = abs(np.sin(q*1.571)) if joined else abs(end)*2
        if side or not twins:
            tint(rgb,i,(seam<.09+.075*bass)*weight*(.65+.21*hit),c["gold"])
        if snap<1.25:
            glint = abs((u if swap else 2-u)-1.82*snap)
            tint(rgb,i,(glint<.116)*weight*go*(1-.66*snap)*(end>0),c["pearl"])
        if age<2.4:
            ring = abs(np.minimum(u,2-u)-.62*age)
            tint(rgb,i,(ring<.23)*weight*(1-age/2.4),c["pearl"])
        if not side:
            # The latest stone gets a dark bezel, then its mate echoes it.
            for dt, at, hand in v["stones"]:
                lag = dt-.37*(sign!=hand)*(not joined)
                r = abs(u-at-.085*np.sin(3*lag)*swing)
                a = np.clip(1-lag/1.46,0,1)*(lag>=0)*front
                j = np.flatnonzero((r<.20)&(a>.03))
                rgb[i[j]] *= (1-.92*a[j,None])
                tint(rgb,i,a*(r<.137),c["gold"])
                tint(rgb,i,a*(r<.074),c["pearl"])
    if twins:
        necklace(v["sides"],True)
    necklace(v["face"],False)
    rgb *= (.24+.76*min(1.,s.togo/8))*s.light*min(1.,.35+f.energy*3.5)
