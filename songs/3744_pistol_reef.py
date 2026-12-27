"""Rakfunk. A peppermint pistol shrimp grips the foot of the front post.
Bass bends the striped tail and a mid stab slams its enormous split claw.
One hollow violet bubble races up, turns the corner and implodes in a white pin.
The clap sends the shock back across the roof. At the drop the reef answers
in rising curtains of fizz. The next brood fires down from the ceiling."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rakfunk", "artist": "Pryda", "bpm": 125.0, "seconds": 346}
SWATCHES = {"mint": "#19ffac", "deep": "#009f78", "bubble": "#9333ff", "core": "#f2dcff"}
KNOBS = {"pincer": Knob(1., .55, 1.45), "flight": Knob(1., .55, 1.7)}
PADS = {"snap": Pad("fire", "core"), "swarm": Pad("hold", "mint")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).T.astype(np.float32)
    front = z > .79
    # Fold the two halves of the front into paths from each burrow to
    # the midpoint of the opposite beam. Corner lacing belongs to the bend.
    u = np.abs(x)
    paths = {}
    for up in (-1, 1):
        for side in (-1, 1):
            i = np.flatnonzero(front & (x*side > 0) & ((u > .80) | (up*y > .80)))
            paths[side, up] = i, (1 + up*y[i] + 1-u[i])*.5
    return dict(score=Score(), hero=Hero("stab", 290, 830), paths=paths,
                x=x, y=y, z=z, u=u, grain=a.grain, lane=a.lane.astype(np.float32),
                cross=cube.diagonals, d=np.minimum(u, np.abs(z)), post=cube.posts,
                front=front, rock=a.arm, depth=np.where(front, 1., np.where(z > -.75, .53, .22)).astype(np.float32), kick=9., clap=9., age=9., side=1, shots=[],
                start=0, brood=0, clock=0., flow=0., low=0., hit=0)


def band(d, r):
    return np.clip((r-np.abs(d))*48+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(shots=[], kick=9., clap=9., age=9., start=0, brood=0, low=0.,
                 hero=Hero("stab", 290, 830))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats, brood=s.drops, shots=[])
        if f.track and f.track.phrase:
            v["brood"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    answer, pair = n//8%2, n//16%2
    act = (n//32 + v["brood"])%4
    up = -1 if v["brood"] and v["brood"]%2 == 0 else 1
    reef = max(float(f.pad["swarm"].held), min(1., max(0., (10-s.since)/2)))
    go = max(s.drive, reef)
    x, y, z, d = v["x"], up*v["y"], v["z"], v["d"]
    front, u = v["front"], v["u"]
    depth = v["depth"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (min(1., max(f.audio.bass, e.rumble))-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    v["age"] += b
    if h.note or f.pad["snap"].pressed or s.drop:
        v["side"] *= -1
        v["age"] = 0.
        v["hit"] += 1
        sides = (-1, 1) if s.drop or (pair and go>.55 and v["hit"]%3==0) else (v["side"],)
        for side in sides:
            v["shots"].append([side, up, 0., .76+.61*h.pitch])
        v["shots"] = v["shots"][-6:]

    # A kick throws the shell out from its rock. The tail concertinas on the bass.
    def add(key, light):
        tone = c[key]
        for j in range(3):
            rgb[:, j] += light*tone[j]

    local = x*v["side"] > 0
    base = y < -.8
    tail = 1-d
    rib = (tail*(3.2+1.1*low) - .36*low + .5*answer) % 1
    bed = base * depth * (.28+.72*go)
    add("mint", bed*(rib<.46)*(tail<.47+.50*low)*(.45+.50*low))
    k = v["kick"]
    if k < 1:
        away = tail if act != 2 else d
        add("bubble", bed*band(away-.12-1.10*k, .20)*(1-k**3))
    # A big hinged claw. Two tips fly together, then slowly cock again.
    recoil = np.exp(-v["age"]/.48)
    mid = .34*np.sin(v["clock"]*.49)*np.sign(x)+.28*(low-.5)
    split = (.29-.28*recoil*local)*f.knob["pincer"]
    jaw = np.abs(y-mid)
    tips = band(jaw-split, .132+.026*go)
    hand = v["post"]*front*(.18+.42*go+.4*local)
    add("mint", tips*hand*(.66+.32*recoil))
    add("deep", hand*(y<mid-split-.20)*(y>-.78)*(.4+.5*low)*(np.sin(y*24+low*4)>.0))
    add("core", tips*hand*local*recoil**3)
    # Compression on the clap, the high offbeat scatters tiny droplets.
    roof = (y>.8)*depth
    clap = v["clap"]
    if clap < 1.1:
        add("bubble", roof*band(d-(1. if answer else 0.)-(1-2*answer)*clap, .20)*(.28+.72*go))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0., 1-abs(phase-.5)*5)*min(1., e.air*4)
    add("core", roof*(v["grain"]>.74)*hat*go)
    # The reef hatches on the drop. Distinct speeds on neighbouring strands.
    v["flow"] += b*(.48+.29*low+.22*reef)
    spray = max(reef, .64*s.storm, go*(.37+.18*pair))
    vline = (y*.74 + v["lane"] - v["flow"]*(.63+v["lane"]*.52))%1
    wake = band(vline-.38, .12+.09*reef)*(v["grain"]<.58+.24*reef)
    add("bubble", wake*depth*spray*(v["post"] | v["cross"]))
    # A delayed answer travels up the rock behind the claw, first one
    # side, then both. Later the two currents shear past one another.
    if go > .4:
        back = v["post"] & (z < 0)
        drift = y*(np.sign(x) if act in (2,3) else 1.)
        echo = band((drift*.84-v["flow"]*.66)%1-.5, .19)
        add("deep", back*echo*(local | (act!=0))*go*.74)
    if reef:
        ripple = (v["rock"]*1.75 - v["flow"] + .3*(x>0)*answer)%1
        foam = (ripple<.41)*(v["grain"]>.44)*reef
        add("mint", foam*(~v["post"])*(.42+.42*depth))
        add("core", foam*(v["grain"]>.94))
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.23*h.shine)

    # Bubble, black inside, races to a pitch-dependent point and collapses.
    for shot in v["shots"]:
        side, direction, age, stop = shot
        shot[2] += b*f.knob["flight"]
        if age >= 1.22:
            continue
        i, q = v["paths"][side, direction]
        centre = .44+(stop-.44)*min(1., age/.79)
        r = .135*min(1., max(0., (1-age)*4.8))
        dist = np.abs(q-centre)
        rim = band(dist-r,.047)
        point = band(dist,.072)*max(0.,1-abs(age-1)*4.7)
        rgb[i] *= (1-.92*band(dist,r+.05)*min(1.,(1.22-age)*5))[:,None]
        rgb[i] += (rim[:,None]*c["bubble"]*1.22 + (point+.65*band(dist-r,.019))[:,None]*c["core"])*s.hero_light
    v["shots"] = [shot for shot in v["shots"] if shot[2]<1.22]
    rgb *= min(1., .19+3*f.energy)
