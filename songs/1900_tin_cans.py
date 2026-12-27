"""OC Guns. Six tins in the sun, rocking on the offbeat along the front lintel.
A guitar chop knocks a tin off the wall and it bounces off a jamb, silver ends
cartwheeling round a tangerine label. The kick scatters clay under the targets,
the snare sends a round clean through and the low end heaves the wall up.
The guns go quiet and the tins line up. The first volley flings three down
each side at once. The second one sends the two stacks sailing past each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "OC Guns", "artist": "The Offspring", "bpm": 170.0, "seconds": 247}
SWATCHES = {"tin": "#9abacb", "sun": "#fff6c6", "label": "#ff610a",
            "clay": "#ce3309", "dust": "#ffb133"}
KNOBS = {"bounce": Knob(1, .3, 1.4), "dent": Knob(1, 0, 2)}
PADS = {"plink": Pad("fire", "sun"), "volley": Pad("fire", "label")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T.copy()
    side = cube.rails & (abs(z) < abs(x))
    top = ~side & (y > 0) & ~cube.posts
    wall = np.flatnonzero((top | cube.posts) & (z > 0))
    # Arc length from the middle of the shelf, continuing down either jamb.
    q = np.where(cube.posts, np.sign(x)*(2-y), x)
    ground = np.flatnonzero(~cube.posts & (y < 0) & ~side)
    rims = np.flatnonzero(side)
    legs = np.flatnonzero((cube.posts & ((z>0) | (abs(x)> .98))) | (cube.diagonals & (y<0) & (z>0)))
    back = np.flatnonzero(top & (z < 0))
    return dict(score=Score(), hero=Hero("stab", 330, 1250), wall=wall,
                q=q[wall], z=z, x=x, y=y, legs=legs, ground=ground, rims=rims,
                back=back, freckle=cube.rng.random(len(wall)).astype(np.float32),
                sun=cube.diagonals[wall], age=np.full(6, 10.), hits=np.zeros(6),
                tick=0., pick=0, kick=9., shot=9., barrel=1, start=0, volley=99.)


def put(rgb, i, tone, value):
    hot = np.flatnonzero(value > .008)
    rgb[i[hot]] += value[hot, None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",330,1250), tick=0., kick=9., shot=9., volley=99., start=0)
        v["age"].fill(10)
        v["hits"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["tick"] += b
    v["age"] += b
    v["hits"] *= np.exp(-b/12)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["shot"] += b
    v["volley"] += b
    if e.snap:
        v["barrel"] *= -1
        v["shot"] = 0.
    if s.drop or f.pad["volley"].pressed:
        v.update(start=e.beats, volley=0., shot=0.)
        v["age"].fill(0)
        v["hits"].fill(1)
    n = e.beats-v["start"]
    t, x, y, z = v["tick"], v["x"], v["y"], v["z"]
    act, flip = s.scene%3, (-1 if n//8%2 else 1)
    twin = s.drops > 0 and s.drops%2 == 0
    fire = max(0., min(1., (10-v["volley"])/2))
    drive = max(s.drive, fire)
    phase = f.audio.beat if getattr(f.audio, "beat_confidence",0)>.4 else t%1
    off = max(0.,1-abs(phase-.5)*4)*min(1.,e.air*3)
    ready = min(1.,max(.0,s.togo/8))
    # A different shooting order on each pass, with pairs answering across the wall.
    if h.note or f.pad["plink"].pressed:
        order = ((2,5,0,3,1,4),(0,5,1,4,2,3),(1,3,5,4,2,0))[act]
        v["pick"] = (v["pick"]+flip)%6
        j = order[v["pick"]]
        v["age"][j], v["hits"][j] = 0., 1.
        if n//16%2 and drive>.5:
            v["age"][5-j] = 0.
    if e.beat and (fire or s.storm>.7) and v["volley"]>1.8:
        j = (n*flip)%3
        v["age"][[j,5-j]] = 0.

    # Clay and brass. Two shock fronts run out from the spot the round struck.
    i = v["ground"]
    k = min(1.,v["kick"])
    origin = (.32*flip if act == 1 else 0.)
    d = np.abs(x[i]-origin)
    wave = d-1.32*k
    front = np.where(z[i]>0,1.,.08)
    put(rgb,i,c["clay"], (d<.12+.49*e.rumble)*front*(.21+.55*drive))
    put(rgb,i,c["dust"], (abs(wave)<.24)*(1-k*k)*front*(.31+.54*drive))
    # Heaving broken courses of brick, with a bright lip at the top.
    i = v["legs"]
    lift = -.66+.94*e.rumble+.17*np.sin(t*1.57+flip*x[i])
    gap = lift-y[i]
    brick = np.abs(np.sin(10*y[i]+x[i]*flip))>.68
    strength = (.06+.79*drive)*np.where(z[i]>0,1.,.58)
    put(rgb,i,c["clay"], ((gap>0)&(gap<.71))*brick*strength)
    put(rgb,i,c["label"], (abs(gap)<.105)*strength)
    # Each snare leaves a straight white tracer, then a short burnt tail.
    i = v["rims"]
    hit = v["shot"]
    path = (np.sign(x[i]*y[i])==v["barrel"]) | (fire>.1)
    line = .85-2.65*hit
    put(rgb,i,c["tin"], path*(z[i]>line)*(z[i]<line+.62)*max(0.,1-hit)*(.18+.47*drive))
    put(rgb,i,c["sun"], path*(abs(z[i]-line)<.22)*(.40+.41*drive))
    put(rgb,i,c["label"], (abs(z[i]-.53*np.sign(y[i])*flip)<.08+.16*e.rumble)*drive*(y[i]>0))
    put(rgb,i,c["dust"], (np.cos(14*z[i])>.6)*off*.84)
    i = v["back"]
    put(rgb,i,c["dust"], (np.cos(18.85*x[i]+.6*np.sin(t*3.14))>.42)*(.04+.06*drive+.38*off+.38*fire))
    rgb *= s.light*(.23+.77*ready)*(1-.28*h.shine)

    # The cans roll on the shelf. At the drop the whole row fans into two
    # parabolic flights. Once a can reaches the foot of a post it rebounds.
    q, i = v["q"], v["wall"]
    rock = .058*np.sin(np.pi*t)+.055*off*flip
    age = v["age"]
    pos = (np.arange(6)-2.5)*.333
    arc = np.minimum(1.,age/(1.5+.32*(np.arange(6)%3)))
    travel = 4*arc*(1-arc)
    if twin and fire:
        pos *= np.cos(np.pi*min(1.,v["volley"]/2))
    reach = (.88+.32*np.abs(np.arange(6)-2.5))*(.43+.64*drive)*ready*f.knob["bounce"]
    centre = pos+rock+np.where(np.arange(6)<3,-1.,1.)*travel*reach
    if fire:
        # Separate landings, even when the whole rack went together.
        centre += np.sign(centre)*(.32+.29*abs(pos))*fire*(.5-.5*np.cos(t*3.14))
    centre = np.sign(centre)*(2.68-abs(2.68-abs(centre)))
    # The cans collide instead of occupying the same stretch of rail.
    order = np.argsort(centre)
    sep = .285+.115*fire
    line = centre[order]
    for j in range(1,6):
        line[j] = max(line[j],line[j-1]+sep)
    line[-1] = min(line[-1],2.72)
    for j in range(4,-1,-1):
        line[j] = min(line[j],line[j+1]-sep)
    centre[order] = line
    for j, u in enumerate(centre):
        d = np.abs(q-u+.033*v["sun"]*np.sin(t*4+j))
        size = .108+.035*travel[j]+.025*fire
        on = np.flatnonzero(d<size)
        r = d[on]/size
        bare = (r>.64) | (r<.11)
        holes = v["freckle"][on] < (.018+.18*v["hits"][j])*f.knob["dent"]
        tip = np.exp(-age[j]/.22)
        paint = np.where(bare[:,None],c["tin"],c["label"])
        paint[holes | (r>.90)] = c["sun"]
        power = (.57+.16*off+.24*fire+.085*travel[j])*(.74+.26*ready)
        rgb[i[on]] = (paint*power+c["sun"]*(.63*tip))*s.hero_light
    rgb *= min(1.,.32+3*f.energy)
