"""Angel Echoes in a belfry. Six little handbells sing the chopped voice along
the front lintel. Between rows the ringers exchange places in adjacent pairs.
The pink bell walks to the end, hesitates and walks home. Each stroke falls
through the ropes and rings again at the sill. On the first drop all six
ropes unfurl together. The second peal rings upwards, the third in contrary
motion and the last has the two rows meeting halfway up the tower."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Angel Echoes [Logistics Remix]", "artist": "Four Tet", "bpm": 174.0, "seconds": 294}
SWATCHES = {"rose": "#ff287d", "brass": "#ffbb36", "sage": "#62cd9e",
            "milk": "#fff3d7", "copper": "#f46826", "dove": "#939cde"}
KNOBS = {"swing": Knob(1., 0., 1.6), "rope length": Knob(1., .4, 1.55)}
PADS = {"peal": Pad("fire", "brass"), "pull pink": Pad("hold", "rose")}


def setup(cube):
    # Plain hunt on six. Entry [r,b] gives the seat occupied by bell b.
    rows = [np.arange(6)]
    for n in range(12):
        p = rows[-1]
        rows.append(np.clip(p + 1 - 2*((p+n) % 2), 0, 5))
    x, y, z = (cube.xyz/1.3).T
    beams = []
    for m in (cube.rails & (y>0), cube.rails & (y<0)):
        i = np.flatnonzero(m)
        side = abs(x[i]) > abs(z[i])
        u = np.where(side, z[i], x[i])
        beams.append((i, 3*u/abs(u).max()+2.5, side, z[i] > .78))
    i = np.flatnonzero(cube.posts)
    down = .5-.5*y[i]/abs(y[i]).max()
    twist = (abs(x[i])-abs(z[i]))*2.7
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), voice=Hero("voice", 380, 925), seats=np.array(rows),
                beams=beams, posts=(i,down,twist,x[i]>0,z[i]>0), trim=(j,x[j]*y[j]>0,y[j]>0,z[j]>0),
                row=0, step=-1, age=9., pitch=.4, sound=np.full(6,20.), kick=9., snap=9.,
                pull=9., time=0., low=0., start=0, answer=0, exchange=1.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(row=0, step=-1, age=9., kick=9., snap=9., pull=9., exchange=1., start=0,
                 voice=Hero("voice",380,925))
        v["sound"][:] = 20.
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    v["time"] += db
    v["sound"] += db
    v["age"] += db
    v["exchange"] = min(1.,v["exchange"]+db*1.75)
    if s.drop:
        v.update(start=e.beats, step=-1)
    n = e.beats-v["start"]
    if e.snap:
        v["answer"] ^= 1
    v["snap"] = 0. if e.snap else v["snap"]+db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["pull"] = 0. if s.drop or f.pad["peal"].pressed else v["pull"]+db
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.32))
    low = float(v["low"])
    peal = min(1., max(0., (9-v["pull"])*.66))
    go = max(s.drive,peal)
    build = min(1.,max(.0,s.togo/8))
    mode = (max(0,s.drops-1)+s.scene)%4
    ink = min(1.,.17+3*f.energy)
    palette = np.array([c[k] for k in ("rose","brass","sage","milk","copper","dove")])
    # A pitch change in a joined vowel also gets its own clapper.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["age"]>.36) or s.drop:
        v.update(age=0.,pitch=h.pitch,step=v["step"]+1)
        if v["step"] == 6:
            v.update(row=(v["row"]+1)%12,step=0,exchange=0.)
        seat = 5-v["step"] if n//8%2 else v["step"]
        v["sound"][np.argmin(abs(v["seats"][v["row"]]-seat))] = 0.
    if f.pad["pull pink"].held:
        v["sound"][0] = 0.
    r = v["row"]
    t = .5-.5*np.cos(np.pi*v["exchange"])
    pos = (1-t)*v["seats"][(r-1)%12]+t*v["seats"][r]
    ring = np.exp(-v["sound"]/.91)
    swing = np.sin(6*v["sound"])*ring*.23*f.knob["swing"]
    # At either end of the ropes, six flared mouths and their reflected strokes.
    for floor, (i,u,side,front) in enumerate(v["beams"]):
        q = 5-u if floor else u
        if mode == 2:
            q = np.where(side,5-q,q)
        seats = np.clip(np.rint(q),0,5).astype(int)
        bell = np.argsort(pos)[seats]
        delta = abs(q-pos[bell]-swing[bell])
        strike = np.exp(-np.maximum(0,v["sound"]-1.45)/.8)*(v["sound"]>=1.45) if floor else ring
        hot = strike[bell]
        if floor:
            # Two heavy clappers swing in and strike the cellar bells.
            hammer = abs(abs(u-2.5)-2.75*min(1.,v["kick"]*1.6))
            hit = (hammer<.48)*max(0.,1.-v["kick"])*go
            size = .115+.117*low+.05*peal
            base = (.23+.48*low)*(.48+.52*go)
        else:
            size = .195+.045*peal+.07*hot+.12*(bell==0)
            hit = (abs(q-5*v["snap"])<.84)*max(0.,1-v["snap"]*.8)*go
            base = .54+.19*peal
        # Only the bell being struck and its neighbour sound down the sides.
        chorus = (abs(u-pos[0])<.75) | (hot>.34) | ((u>2.5)==bool(n//8%2)) & (peal>.2)
        weight = np.where(front,1.,side*chorus*(.26+.48*go))
        body = (delta<size)*weight*(base+.56*hot+.23*(bell==0))
        rgb[i] += palette[bell]*(body*s.hero_light)[:,None]
        rgb[i] += (c["brass"] if floor else c["milk"])*(hit*weight*s.light)[:,None]
        rgb[i] += c["milk"]*((delta<.14)*hot*weight*s.hero_light)[:,None]

    # Fold the older rows over the posts. Opposite strands cross on the
    # inside and outside rods. A stroke travels the full drop in 1.45 beats.
    i,down,twist,right,front = v["posts"]
    u = 1-down if mode==1 else np.where(right,1-down,down) if mode==2 else down
    if mode==3:
        u = 1-abs(2*down-1)
    d = 6*u + twist*np.cos(v["time"]*1.6+down*8)*f.knob["swing"]
    drop = v["pull"]
    flow = d-v["time"]*(.36+.42*go)*(-1 if n//16%2 else 1)
    cell = np.rint(flow).astype(int)
    bell = np.argsort(v["seats"][r])[np.where(right,5-cell%6,cell%6)]
    width = (.104+.081*low+.048*peal)*f.knob["rope length"]
    rope = (abs(flow-cell)<width)*(.35+.35*go+.28*peal)
    reach = min(1.,.38+.4*go+.45*low) if drop>2 else min(1.,.2+drop)
    rope *= (u < reach)*np.where(front,1.,.11+.24*go+.23*peal)
    rgb[i] += palette[bell]*(rope*s.light)[:,None]
    lag = v["sound"][:,None]-1.45*np.linspace(0.,1.,72)
    which = np.argmin(abs(lag),axis=0)
    index = np.clip((u*71).astype(int),0,71)
    b = which[index]
    echo = np.clip(1.45-abs(v["sound"][b]-u*1.45)*10,0,1)
    echo *= np.where(front,1.,.08+.22*peal)*np.where((pos[b]>2.5)==right,1.,.25+.5*peal)
    rgb[i] += palette[b]*(echo*s.hero_light)[:,None]
    whack = (abs(u-1+v["snap"]*1.32)<.116)*go*np.where(front,.7,.08)
    rgb[i] += c["milk"]*(whack*s.light)[:,None]
    if drop<2.:
        blush = (abs(u-drop)<.29)*np.where(front,1.,.6)
        rgb[i] = rgb[i]*(1-blush[:,None])+c["rose"]*blush[:,None]
    # Catch alternating pairs of knots. The snare tugs the upper pair,
    # the kick the lower. Only their crossed laces shine through a rest.
    j,diag,upper,near = v["trim"]
    picked = diag==bool(v["answer"])
    beat = np.where(upper,e.crack,e.thump)
    knot = (picked | (f.cube.diagonals[j] & (peal>.3)))*(.12+.42*beat+.18*low)*go
    knot *= np.where(near,1.,.06+.30*peal)
    rgb[j] += np.where(upper[:,None],c["rose"],c["brass"])*(knot*s.light)[:,None]
    rgb *= ink*(.25+.75*build)*(1+.2*peal)
