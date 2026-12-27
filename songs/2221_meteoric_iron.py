"""After Earth. A meteorite cross-section, three families of nickel and straw
plates growing through each other. Each high pluck strikes a new pair of bright
facets in the front cut. In the break just the finest etch and the struck metal
remain. The first impact splits the hot plates away from the centre in age order.
The next turns the grain into book-matched wings, blue-white inside the split."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "After Earth - Edit", "artist": "Ben Bohmer", "bpm": 123.03, "seconds": 238}
SWATCHES = {"nickel": "#698ba4", "straw": "#ffd979", "heat": "#ff730e",
            "core": "#c0f4ff", "steel": "#2971ae"}
KNOBS = {"grain": Knob(1, .58, 1.6), "cleavage": Knob(1, .3, 1.6)}
PADS = {"strike": Pad("fire", "core"), "twin": Pad("toggle", "straw")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    r = np.maximum(abs(x), abs(y))
    # Unfold the front into two halves, 0 at the crown and 4 at the foot.
    u = np.where(abs(x) > abs(y), 2-y/r, np.where(y>0, abs(x)/r, 4-abs(x)/r))
    planes = []
    for a in (x, abs(x)):
        planes.append((.72*a + 1.12*y + .47*z, 1.35*a - .86*y + .58*z,
                       .54*a + .79*y - 1.31*z))
    rail = np.where(abs(x)<abs(z), x, z)
    return dict(score=Score(), lead=Hero("lead", 308, 730), planes=planes,
                near=z>.77, weight=np.where(z>.77, 1., .38).astype(np.float32),
                masks=(z>-.8, z>.28, z>.76), fracture=z>-.53,
                u=u, x=x, y=y, rail=rail, low=y<-.77, high=y>.77,
                time=0., age=20., kick=20., clap=20., tone=.5, count=0, side=1,
                split=99., bass=0., start=0, turn=0., impact=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(age=20., kick=20., clap=20., split=99., count=0, start=0,
                 bass=0., impact=0, lead=Hero("lead", 308, 730))
    h = v["lead"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["split"] += b
    if s.drop or f.pad["strike"].pressed:
        v.update(split=0., start=e.beats, impact=v["impact"]+1)
        if s.drop and f.track and f.track.phrase:
            v["impact"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                              for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = (s.scene+v["impact"])%4
    twin = bool(v["impact"] and v["impact"]%2==0) ^ f.pad["twin"].active
    if n//16%2 and v["split"]>12:
        twin = not twin
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["tone"])>.15 and v["age"]>.28):
        v.update(age=0., tone=h.pitch, count=v["count"]+1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["side"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass, t, age = v["bass"], v["time"], v["split"]
    blast = min(1., max(0., (12-age)/4))
    go = max(s.drive, blast)
    build = min(1.,max(0.,s.togo/8))
    v["turn"] += b*(.013+.026*go)*(-1 if act==3 else 1)
    # Each crystal grows from a different seed. A hairline of light is
    # trapped in the edge of the broader, duller alloy, leaving a black kerf.
    for j, plane in enumerate(v["planes"][int(twin)]):
        emerge = 1. if j==0 else min(1.,max(0.,(s.opened-5*j)/6)+s.storm)
        if j==2 and n//8%2 and not blast:
            emerge *= .35
        if emerge<.04:
            continue
        slip = max(0., min(1., (age-j*1.65)/6))
        drift = (.11+.08*j)*np.sin(v["turn"]*(1+j*.31)+j*2.1)
        q = plane*f.knob["grain"] + drift + (j-1)*.19*bass*go
        if age<16:
            q = abs(q) - slip**2*(3-2*slip)*f.knob["cleavage"]*min(1.,(16-age)/6)
        if act==3:
            q += .24*np.sin(.23*t)*v["y"]
        d = q-np.rint(q)
        width = (.033+.056*go+.03*bass+.073*blast)*(.54+.46*build)
        if j==2:
            width *= .66
        amount = v["masks"][j]*v["weight"]*float(emerge*(.48+.32*go+.28*blast))
        plate = (d>-.5*width)&(d<width*.5)
        edge = (d>width*.5+.016)&(d<width*.5+.038)
        base = (c["nickel"], c["straw"], c["steel"])[j]
        heat = float(blast)*np.clip(2.3+.8*age-.75*j-abs(plane),0,1)
        cool = float(np.clip((age-1.3-j*1.1)/1.4,0,1))
        fill = plate*amount
        hot = c["heat"]*(1-cool)+(.28*c["core"]+.72*c["steel"])*cool
        lip = edge*amount
        for k in range(3):
            alloy = base[k]+(hot[k]-base[k])*heat if blast else base[k]
            rgb[:,k] = np.maximum(rgb[:,k], fill*alloy + lip*c["straw"][k])

    # The lower fracture races out on a kick. On a clap a sliver peels
    # across the opposite edge. Fine filing teeth glint on the hats.
    rail, w = v["rail"], v["weight"]
    kick = abs(abs(rail)-1.55*v["kick"])
    cut = abs(rail*v["side"]+.86-2.4*v["clap"])
    pressure = v["fracture"]*v["low"]*(kick<.23+.1*bass)*w*go
    shard = v["fracture"]*v["high"]*(cut<.38)*w*go
    hat = v["near"]*(abs(rail*5-np.rint(rail*5))<.09)*v["high"]*e.air*go*w
    rim, gleam = pressure+.65*shard, (cut<.08)*shard+hat
    for k in range(3):
        rgb[:,k] += rim*c["heat"][k]+gleam*c["core"][k]
    rgb *= s.light*(.24+.76*build)*(1-.24*h.shine)

    # Matching facets on the cut face. Pitch locates the strike, repeated
    # notes flip the grain and leave a blue recess between two gold lips.
    pitch = .44+3.08*v["tone"]
    if v["count"]%2:
        pitch = 4-pitch
    if twin and age<4:
        # Split at the crown and fall together, giving the plucks control
        # again as the two sides of the fault meet under the stage.
        pitch = (.2+.94*age)*min(1.,4-age)+pitch*max(0.,age-3)
    strength = max(h.level, np.exp(-v["age"]/.53))
    offset = .16 if twin else .38*np.sign(v["x"])
    dist = abs(v["u"]-pitch-offset)
    width = .16+.15*strength+.13*blast
    face = v["near"]*s.hero_light
    core = (dist<width)*face*(.29+.79*strength)
    rim = (abs(dist-width-.095)<.031)*face
    rgb *= 1-((dist<width+.16)*face)[:,None]
    metal = c["core"] if not blast else c["heat"] + (c["core"]-c["heat"])*min(1., age/1.4)
    for k in range(3):
        rgb[:,k] += core*metal[k] + rim*c["heat"][k]
    rgb *= min(1., .22+3*f.energy)
