"""A skateboard coasts downhill, four little white wheels under a slate plank.
The kick pushes it, the snare sends chips flying overhead. Each synth attack
catches in a green eye whose black pupil dilates with the low end. The road
banks up into that eye, breaks through the pupil and comes out on glass.
On the next pass the ceiling becomes the road. Last time both roads meet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Open Eye Signal", "artist": "Jon Hopkins", "bpm": 122.5, "seconds": 468}
SWATCHES = {"slate": "#5a84aa", "grit": "#99bb2e", "iris": "#23ee55", "glass": "#dcfff4"}
KNOBS = {"speed": Knob(1, .3, 2), "pupil": Knob(1, .55, 1.55)}
PADS = {"push": Pad("fire", "slate"), "glass": Pad("hold", "glass")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Square distance round the kerb. The middle of the front edge is zero.
    u = np.where(abs(x) > abs(z), np.where(x>0, 2-z, 6+z),
                 np.where(z>0, x, 4-x))*.5
    posts = np.flatnonzero(cube.posts)
    rails = []
    for side in (-1, 1):
        i = np.flatnonzero((~cube.posts) & (y*side > 0) & (z > -.52))
        rails.append((i, u[i], z[i], abs(y[i]) > .91, cube.diagonals[i]))
    return dict(score=Score(), hero=Hero("lead", 312, 920), rails=rails,
                posts=(posts, x[posts], y[posts], z[posts], cube.rng.random(len(posts))),
                time=0., dist=0., kick=5., snap=5., attack=5., side=1, pitch=.4,
                low=.0, start=0, passno=0, gaze=0., note=0)


def paint(rgb, i, col, w):
    j = np.flatnonzero(w > .01)
    rgb[i[j]] += col*w[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=5., snap=5., attack=5., low=0., passno=0, start=0, gaze=0., note=0,
                 hero=Hero("lead",312,920))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, passno=s.drops, dist=0.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["passno"] = max(s.drops, sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.2))
    n = e.beats-v["start"]
    lap = v["passno"]
    bank, twin = n//8%2, n//16%2
    act = (s.scene + lap)%4
    fly = min(1., max(0., (17-s.since)/6))
    glass = max(fly, float(f.pad["glass"].held))
    drive = max(s.drive, fly)
    build = max(0., 1-s.togo/16)
    v["kick"] = 0. if e.kick or s.drop or f.pad["push"].pressed else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k, clap = v["kick"], v["snap"]
    v["attack"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["attack"]>.29):
        v.update(pitch=h.pitch, attack=0., side=-v["side"], note=v["note"]+1)
    v["low"] += (min(1., e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["time"] += b
    t = v["time"]
    push = np.exp(-k/.32)
    v["dist"] += b*f.knob["speed"]*(.088+.16*drive+.39*push+.17*glass)*(-1 if f.reverse else 1)
    d = v["dist"]
    hit = max(np.exp(-v["attack"]/.48), .62*h.level)
    # A glint jumps between the lips of the pupil. Glissandi drag the
    # whole eye after it. The two sides bank together before the tunnel.
    aim = .55*(v["pitch"]-.5) + .13*np.sin(t*.39)
    v["gaze"] += (aim-v["gaze"])*(1-np.exp(-b/.65))
    i,x,y,z,grit = v["posts"]
    front = z>0
    tilt = (.07+.11*bank)*np.sin(d*np.pi)*(1-build)
    height = v["gaze"]*(1-build) + x*tilt
    if act == 2:
        height *= np.sign(x)
    gap = y-height
    radius = abs(gap)
    if lap == 2:
        radius = abs(radius-.47)*1.85
    pupil = (.07+.23*low+.04*np.sin(.86*t))*f.knob["pupil"]*(1-.7*build)
    spread = .09+.116*drive+.06*hit+.073*glass
    edge = radius-pupil
    iris = (edge>0) & (edge<spread)
    light = np.where(front, 1., .24*glass)
    grain = 1.*(grit > .55+.25*np.sin(25*y+11*d))
    paint(rgb,i,c["grit"], (edge>spread)*(edge<spread+.21)*grain*drive*(1-glass)*light*.85)
    paint(rgb,i,c["iris"], iris*(.34+.30*low+.19*hit+.25*glass)*light)
    paint(rgb,i,c["glass"], (abs(edge-spread)<.025+.015*glass)*light*(.54+.36*glass))
    # Kicked-up grit follows an expanding pair of smooth lids through the eye.
    wave = abs(radius-(.09+1.13*k))
    paint(rgb,i,c["slate"], (wave<.108)*(.4+.6*grain)*drive*(front|(x*v["side"]>0)))
    if glass:
        ring = abs(y) if lap != 2 else abs(x*y-.12)
        out = min(.93, .06+s.since*.67) if s.since<1.4 else .72+.18*np.sin(3*d)
        paint(rgb,i,c["glass"], (abs(ring-out)<.08)*light*glass*.85)
    for row,(j,u,z,outer,lace) in enumerate(v["rails"]):
        near = np.where(z>.65,1.,.52)
        # The paving seams speed up with every push. Hats pick out the rivets.
        road = (u*(4+act)-2*d*(1 if row==0 else -1))
        seam = abs(road-np.rint(road))
        hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,4*e.air)
        if row == 0:
            paint(rgb,j,c["grit"], (seam<.05+.055*low)*near*(.28+.58*drive)*(1-glass))
            skid = abs(abs(u-np.rint(u))-.52*min(1.,k*1.7))
            paint(rgb,j,c["slate"], (skid<.105)*max(0.,1-k)*(.35+.8*drive)*near)
        else:
            splinter = abs(abs(u-np.rint(u))-(.5-.76*clap))
            paint(rgb,j,c["iris"], (splinter<.095)*max(0.,1-clap)*near*(.36+.75*drive))
            paint(rgb,j,c["glass"], ((seam<.07)&(~lace))*hat*.8)
        # Front and rear trucks have a pair of bearings each. The board
        # banks onto the high strip at the corners. Its reflection keeps
        # crossing the front while the real board is behind the DJ.
        if row == int(lap==2) or (twin and drive>.5 and not glass):
            travel = -d if row else d
            copies = 1 if drive<.4 and not glass else 2
            if row != int(lap==2):
                copies=1
            period = 4/copies
            lag = (travel-u+period/2)%period-period/2
            deck = abs(lag)
            lean = abs(travel-round(travel))>.33
            wheel = abs(abs(deck-.152)-.038)<.021
            weight = 1. if row==int(lap==2) else .44
            paint(rgb,j,c["slate"], (deck<.25)*(outer==lean)*weight*(.75+.4*push))
            paint(rgb,j,c["glass"], wheel*weight*1.35)
            paint(rgb,j,c["iris"], (lag>.25)*(lag<.355+.24*push)*weight*near*(.23+.72*push))
        if glass:
            run = abs(u-(1-2*row)*d*(1. if lap>=3 else .5)-np.rint(u-(1-2*row)*d*(1. if lap>=3 else .5)))
            paint(rgb,j,c["glass"], (run<.23)*outer*glass*near*.8)
            paint(rgb,j,c["iris"], (run<.14)*(~outer)*glass*near*.65)
    rgb *= s.light*(1-.82*build**2)
    glint = (gap*v["side"]>0)&front&(abs(edge-.044)<.038+.062*hit)
    paint(rgb,i,c["glass"],glint*(.36+1.12*hit)*s.hero_light)
    rgb *= min(1.,.12+f.energy*2.6)*(.77+.23*glass)
