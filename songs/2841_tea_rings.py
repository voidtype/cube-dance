"""Yesterdays left on a walnut desk. A cup leaves a different wet circle every phrase,
and a sung note pulls a pearl of steam out of it. On the drop the stains lift off
into a tilting stack, bright where two rims touch. The snare knocks the stack askew.
The next lift opens like a fan, then the top and bottom rings trade places."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Yesterdays", "artist": "Redeyes", "bpm": 172.0, "seconds": 262}
SWATCHES = {"wood": "#8e2130", "wine": "#dc3038", "tea": "#ff9749", "milk": "#ffedb5"}
KNOBS = {"lean": Knob(1., .1, 1.75), "rim": Knob(1., .55, 1.45)}
PADS = {"pour": Pad("fire", "tea"), "float": Pad("hold", "milk")}
TAU = 2*np.pi


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    desk = np.flatnonzero(cube.rails & (y<0) | (cube.corners & (y<0)))
    roof = np.flatnonzero(cube.rails & (y>0) | (cube.corners & (y>0)))
    post = np.flatnonzero(cube.posts)
    # Tangent circles cut arcs in two or three beams, occasionally overlapping.
    rings = []
    for j in range(17):
        a = 2.4*j+.3
        dx = x[desk]-.54*np.sin(a)
        dz = z[desk]-.18-.39*np.cos(a)
        rings.append(np.hypot(dx,dz)-(.69+.1*np.sin(3*a)))
    grain = np.sin(11*x[desk]+3*z[desk]+1.4*np.sin(7*z[desk])) + .35*np.sin(32*x[desk])
    return dict(hero=Hero("voice",345,880), score=Score(), desk=desk, post=post, roof=roof,
                grain=(grain>1.02).astype(np.float32), rings=rings, x=x[post], y=y[post], z=z[post],
                lip=np.where(np.abs(x[roof])<np.abs(z[roof]),x[roof],z[roof]),
                wood=np.where(z[desk]>.56,1.,.52).astype(np.float32),
                shade=np.where(z[post]>0,1.,.49).astype(np.float32),
                glint=np.where(z[roof]>.7,1.,.28).astype(np.float32),
                foot=np.abs(x[desk])+.33*(1-z[desk]), diag=cube.diagonals[roof],
                age=0., day=0, since=8., slap=8., k=8., tip=1., clock=0., angle=0.,
                level=0., low=0., start=0, notes=[], hand=1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(age=0., day=0, since=8., slap=8., k=8., clock=0., angle=0., level=0.,
                 start=0, notes=[], hero=Hero("voice",345,880))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, angle=0., age=0., since=0., day=v["day"]+1)
    n = e.beats-v["start"]
    reverse = n//8%2
    crossed = n//16%2
    act = (s.scene+max(0,s.drops-1))%3
    lift = max(0., min(1., (12-s.since)/3))
    go = max(s.drive, lift)
    v["age"] += dt
    v["since"] += dt
    v["clock"] += dt
    if f.pad["pour"].pressed or (v["age"]>=8 and (e.beat or v["age"]>9)):
        v.update(age=0., day=v["day"]+1, since=0.)
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    if e.snap:
        v.update(slap=0., tip=-v["tip"])
    else:
        v["slap"] += dt
    if h.note or f.pad["pour"].pressed:
        v["hand"] *= -1
        v["notes"] = v["notes"][-2:] + [[0.,v["hand"],.32+1.25*h.pitch]]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.19))
    target = max(float(f.pad["float"].held), lift, go*(.98 if s.drops else .42))
    v["level"] += (target-v["level"])*(1-np.exp(-dt/(.52 if target>v["level"] else 2.2)))
    up, low = v["level"], v["low"]
    k, slap, day = v["k"], v["slap"], v["day"]
    v["angle"] += dt*(.17+.54*go+.28*low)*(-1 if reverse else 1)
    a = v["angle"]
    width = f.knob["rim"]
    # The cup touches down. The foot leaves an ivory meniscus and a dark
    # wine-coloured tide mark. Older stains dry at the edges.
    wet = np.zeros_like(v["wood"])
    dry, bead = wet.copy(), wet.copy()
    for j in range(min(4,day+2)):
        r = v["rings"][(day-j)%17]
        shift = 0. if j else .22*np.exp(-v["since"]*2.3)
        edge = np.abs(r+shift)
        mark = np.clip((width*(.089+.04*low)-edge)*26,0,1)
        bead = np.maximum(bead,mark*np.maximum(dry,wet))
        if j:
            dry = np.maximum(dry,mark*(1-.17*j))
        else:
            wet = mark
            dry = np.maximum(dry,.34*((edge<.24)&(edge>.12)))
    desk = v["desk"]
    light = v["wood"]
    wood = v["grain"]*(.36+.11*low)
    # Kicks ripple from the cup across both front feet and round the sides.
    ring = np.abs(v["rings"][day%17]+.56-2.25*k)
    wave = np.clip((.26-ring)*15,0,1)*max(0.,1-k)*(.34+.66*go)
    if lift:
        # New cup settling underneath the stack, wobbling on its foot.
        foot = np.abs(v["foot"]-.72-.32*np.cos(a*2))
        wet = np.maximum(wet, np.clip((.25-foot)*15,0,1)*lift)
    rgb[desk] = (wood[:,None]*c["wood"] + (dry*(.44-.23*up))[:,None]*c["wine"]
                 + (wet*(.52+.25*h.level))[:,None]*c["tea"]
                 + (.55*bead+.74*wave)[:,None]*c["milk"])*light[:,None]

    # Spinning planes cut all four posts. Tilts start out independent,
    # squeeze together in the build and separate as the rings leave the desk.
    x,y,z = v["x"],v["y"],v["z"]
    stack = np.zeros_like(y)
    gold, kiss = stack.copy(), stack.copy()
    lean = f.knob["lean"]*(.08+.11*up+.10*low)*min(1., max(0.,s.togo/12))
    knock = .26*np.sin(5.7*slap)*np.exp(-slap*2.1)*v["tip"]
    for j in range(5):
        pos = (j-2)*.34
        if act==1:
            pos *= .84+.22*np.sin(.58*a)
        elif act==2:
            pos *= np.cos(.72*a)
        theta = a*(1 if j%2 or not crossed else -1) + j*(.42 if act==1 else 1.55)
        tilt = lean*(x*np.float32(np.cos(theta))+z*np.float32(np.sin(theta)))*.78 + x*knock*(1 if j%2 else -1)
        height = -1+(1+pos)*up + tilt + .11*np.sin(1.3*a+j) + .16*e.thump
        if s.since<2:
            height = -1+(1+pos)*min(1., .34+s.since*(.63+.11*j)) + tilt
        gap = np.abs(y-height)
        rim = np.clip((width*(.064+.037*low+.018*lift)-gap)*30,0,1)
        kiss = np.maximum(kiss, rim*np.maximum(gold,stack))
        if (j+reverse)%2:
            gold = np.maximum(gold,rim)
        else:
            stack = np.maximum(stack,rim)
    weight = v["shade"]*(.46+.28*go+.18*lift)
    bands = (stack[:,None]*c["wine"] + gold[:,None]*c["tea"] +
                      kiss[:,None]*c["milk"]*.63)*weight[:,None]

    # Snare tosses a rim against the ceiling. Its two wet ends fly apart.
    r = v["lip"]
    offset = .26*np.sin(a)
    spray = np.abs(np.abs(r-offset)-min(1.,1.24*slap))
    splash = np.clip((.24-spray)*14,0,1)*max(0.,1-slap)*go
    halo = (np.abs(np.abs(r)-(.49+.24*np.cos(a)))<.094+.089*low)*up
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,3*e.air)
    tone = v["glint"]
    rgb[v["roof"]] = ((splash*.72+v["diag"]*hat*.36)[:,None]*c["milk"] +
                      (halo*(.45+.37*lift))[:,None]*c["wine"])*tone[:,None]
    dim = s.light*(.23+.77*max(0.,min(1.,s.togo/8)))

    rgb *= dim
    bands *= dim
    # The voice draws steam up from the cup, curling from strip to strip.
    for note in v["notes"]:
        note[0] += dt
        age, side, tall = note
        at = -.79+tall*(1-np.exp(-age*1.82))+.19*age
        gap = at-y+.075*np.sin(8*y+age*6+18*x)
        plume = np.clip(1.15-np.abs(gap)/(.17+.105*h.level),0,1)
        hot = (x*side>0)&(z>0)
        amount = hot*plume*max(0.,1-age/2.2)*s.hero_light
        bands += amount[:,None]*c["milk"]
    rgb[v["post"]] = bands
    v["notes"] = [note for note in v["notes"] if note[0]<2.2]
    rgb *= min(1.,.26+3*f.energy)
