"""A chilli hooks over the front beam by its bent green stalk. The riff flicks
its point down the post, each drum pinch shaking free a pair of pale seeds.
The bass chars the floor under it. The first bite hits the floor and burns
back up both sides. The second splits the pod in two down the middle."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Piquete Cabron", "artist": "Tom Enzy, Pensión, Bray", "bpm": 124.0, "seconds": 162}
SWATCHES = {"leaf": "#60ed12", "skin": "#ff0902", "char": "#b10804",
            "oil": "#ff5c08", "seed": "#fff5af"}
KNOBS = {"Flick": Knob(1., .3, 1.6), "Heat": Knob(1., .3, 1.45)}
PADS = {"Bite": Pad("fire", "oil"), "Split": Pad("toggle", "leaf")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Unroll the top and both uprights. Keep the bends round the corner lacing.
    u = np.where(y > abs(x), x, np.sign(x)*(2-y))
    front = np.flatnonzero((z > .74) & ((abs(x) > .74) | (y > .74)))
    posts = np.flatnonzero((abs(x) > .74) & (abs(z) > .74))
    floor = np.flatnonzero((y < -.74) & ~cube.posts)
    side = np.flatnonzero(cube.rails & (abs(x) > .74) & (y > 0) & (abs(z)<.77))
    return dict(hero=Hero("lead", 322, 1324), score=Score(), front=front, u=u[front],
                ridge=(np.maximum(abs(x[front]),y[front])>.88), face=z[front]>.88,
                posts=posts, down=(1-y[posts])*.5, right=x[posts]>0, near=z[posts]>0,
                floor=floor, r=np.minimum(abs(x[floor]),abs(z[floor])), z=z[floor],
                side=side, depth=z[side], diag=cube.diagonals[posts],
                swing=0., tip=.4, pitch=.5, bite=20., note=9., kick=9., slap=9.,
                low=0., side_up=1, count=0, drop=0, scatter=[], start=0)


def put(rgb, i, colour, a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",322,1324), scatter=[], note=9., kick=9., slap=9.,
                 bite=20., low=0., start=0, drop=0, side_up=1, count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, side_up=1, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.3*s.span) or s.drops
    n = e.beats-v["start"]
    v["bite"] = 0. if s.drop or f.pad["Bite"].pressed else v["bite"]+b
    age = v["bite"]
    fire = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,fire)
    split = (v["drop"]>=2 and (age<16 or n//16%2==0) and drive>.4) ^ f.pad["Split"].active
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["note"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    v["swing"] += b*(.6+drive*.91)*(-1 if f.reverse else 1)
    low, k, t = v["low"], v["kick"], v["swing"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.29):
        v.update(note=0., pitch=h.pitch, count=v["count"]+1)
    flick = max(np.exp(-v["note"]/.43),.52*h.level)
    if e.beat and n%16==0 and age>10:
        v["side_up"] *= -1
    # Two sizes of seed fall together, then bounce apart on the low rail.
    if e.snap or age==0:
        v["scatter"] = v["scatter"][-1:]+[[0.,v["side_up"],.76+.24*low]]
    i, d = v["posts"], v["down"]
    rim = np.where(v["near"],1.,.46*((v["right"]==bool(n//4%2)) & (drive>.5)))
    for seed in v["scatter"]:
        seed[0] += b
        p = seed[0]*seed[2]
        height = 1-abs(1-min(1.55,.1+p*p))
        gap = d-height+np.where(v["right"]==(seed[1]>0),0.,.19)
        seeds = ((abs(gap)<.039) | (abs(gap+.135)<.021))
        put(rgb,i,c["seed"],seeds*v["near"]*((v["right"]==(seed[1]>0)) | split)*(.52+.48*drive)*min(1.,max(0.,(1.6-p)*3)))
    v["scatter"] = [one for one in v["scatter"] if one[0]<2.1]

    # Kick sends two burning bands up from the bites. After eight beats
    # they stagger, then turn over and pour down from the shoulders.
    run = 1-d if s.scene%3!=1 or fire else d
    lag = run-1.23*k+.05 + .22*(v["right"] & bool(n//8%2))
    heat = f.knob["Heat"]
    put(rgb,i,c["oil"],(abs(lag)<.104)*drive*rim*heat)
    put(rgb,i,c["char"],(abs(lag+.19)<.048)*drive*rim*heat)
    if fire:
        wave = (age*.52)%1.0 if age>=2 else min(1.,age*.65)
        if split:
            wave = np.where(v["right"],wave,1-wave)
        hot = abs(1-d-wave)
        put(rgb,i,c["skin"],(hot<.21)*fire*rim*heat)
        put(rgb,i,c["seed"],(hot<.07)*fire*rim)
    # The seeds land in the coals. A clap cracks the corner lacing.
    put(rgb,i,c["seed"],v["diag"]*(d>.76)*v["near"]*e.crack*drive)
    i,r = v["floor"],v["r"]
    shade = np.where(v["z"]>.68,1.,.56*(v["z"]>-.68))
    reach = .12+.38*low+.10*fire
    bed = r>1-reach if n//16%2==0 else r<reach
    put(rgb,i,c["char"],bed*shade*(.26+.68*drive)*heat)
    put(rgb,i,c["oil"],(abs(r-(1-reach if n//16%2==0 else reach))<.064)*shade*(.27+.73*drive))
    put(rgb,i,c["seed"],(abs(r-1.5*v["slap"])<.11)*drive*shade)
    i, z = v["side"],v["depth"]
    put(rgb,i,c["oil"],(abs(z-.78+2.3*v["slap"])<.24)*drive)
    put(rgb,i,c["seed"],(np.cos(15*z+t*2)>.78)*e.air*drive)
    rgb *= s.light*(1-.24*flick)

    # A thick shoulder and a sliver of specular light on the outermost
    # chord. Pull the point back into the rafters in the last bar.
    i,u = v["front"],v["u"]*v["side_up"]
    if split:
        u = abs(u)*1.46-.65
    tense = max(0.,1-s.togo/8.)
    base = -.47+.29*np.sin(t*.77)+.22*tense
    goal = 1.13+.43*np.sin(t)+.31*drive+(.44+.72*v["pitch"])*flick*f.knob["Flick"]
    goal = goal*(1-.58*tense)
    if age<1.8:
        goal = (3.06 if not split else 3.77)-max(0.,age-.58)**2
    v["tip"] += (goal-v["tip"])*(1-np.exp(-b/(.055 if age<.6 else .16)))
    gap = v["tip"]-u
    stem = (u>base-.85) & (u<base) & (v["ridge"] | (u>base-.15))
    pinch = (abs(u-.63-.21*np.sin(t))<.115*e.crack) & ~v["ridge"]
    pod = (u>=base) & (gap>0) & ((gap>.56) | v["ridge"]) & ~pinch
    power = (.61+.20*drive+.24*fire)*(1-.5*tense)
    rgb[i] *= np.where(pod | stem, .17, 1.)[:,None]
    put(rgb,i,c["leaf"],stem*(.57+.32*e.thump))
    put(rgb,i,c["skin"],pod*power)
    glint = abs(u-base-.38-.98*v["pitch"]-.28*np.sin(t))<.31
    put(rgb,i,c["oil"],pod*glint*v["ridge"]*v["face"]*(.52+.55*flick))
    put(rgb,i,c["seed"],(abs(gap-.09)<.126)*(.31+.84*flick+.45*fire))
    rgb *= s.hero_light*min(1.,.24+3*f.energy)
