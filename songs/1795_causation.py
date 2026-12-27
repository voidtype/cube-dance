"""Reconstruct a shooting backwards. Three lilac threads drawn from copper-rimmed
holes converge on a single front corner. Each metallic note yanks one taut.
The kick tugs the vertical line, the snare tears along the crossbar, and the
sub makes standing waves between them. At the drop the knot ignites and the
shots fly back down their own threads. The second firing splits in two, with
a second knot in the opposite corner pulling against the first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Causation", "artist": "Mefjus, Rido", "bpm": 172.0, "seconds": 267}
SWATCHES = {"twine": "#b070ff", "bruise": "#5821e6", "copper": "#ff5517", "pin": "#ffeddf"}
KNOBS = {"tension": Knob(1., .45, 1.8), "bore": Knob(1., .5, 1.6)}
PADS = {"replay": Pad("fire", "copper"), "crossfire": Pad("toggle", "twine")}


def setup(cube):
    # Unfold the front square at the knot. Each arm continues around the
    # corner, and a third turns down the back. Keep each corner piece once.
    x, y, z = (cube.xyz / 1.3).T
    depth = cube.rails & (abs(x) > abs(z))
    front = (z > 0) & ~depth
    layouts = []
    for sx, sy in ((-1, 1), (1, -1), (1, 1), (-1, -1)):
        a, b = (1-sx*x)*.5, (1-sy*y)*.5
        i = np.flatnonzero(front | (depth & (a < .2) & (b < .2)) |
                           ((z < 0) & ~depth & (a < .2) & (cube.posts | cube.corners)))
        d = np.where(front, a+b, (1-z)*.5+b)[i]
        arm = np.where(front, (a>b).astype(int), 2)[i]
        fine = ((np.abs(cube.xyz[i]) > 1.26).sum(1) >= 2) | cube.diagonals[i]
        layouts.append((i, d, arm, fine, np.where((arm != 2) | (d < 1.), 1., .46).astype(np.float32)))
    return dict(hero=Hero("lead", 282, 610), score=Score(), layouts=layouts,
                note=9., kick=9., snap=9., replay=99., target=0, count=0,
                clock=0., bass=0., start=0, second=False, draw=np.zeros(3, np.float32), age=np.full(3, 9., np.float32))


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 282, 610), kick=9., snap=9., replay=99.,
                 note=9., start=0, count=0, bass=0., second=False)
        v["age"][:] = 9.
        v["draw"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["age"] += dt
    v["note"] += dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.19))
    if s.drop:
        v.update(start=e.beats, count=3, second=s.drops>=2)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["second"] = v["second"] or any(p.kind=="chorus" and p.time < f.track.elapsed-20*s.span
                                               for p in f.track.phrases)
    v["replay"] = 0. if s.drop or f.pad["replay"].pressed else v["replay"]+dt
    n = e.beats-v["start"]
    shot = v["replay"]
    salvo = min(1., max(0., (10-shot)/2))
    go = max(s.drive, salvo)
    twin = (v["second"]) ^ f.pad["crossfire"].active
    # The next high transient selects a new strand. Repeat low pitches
    # answer each other on the two crowd-facing arms.
    if h.note or (h.on and abs(h.pitch-v.get("pitch", .5))>.21 and v["note"]>.26):
        v.update(note=0., pitch=h.pitch, count=v["count"]+1)
        v["target"] = 2 if h.pitch>.64 and v["target"]!=2 else 1-int(v["target"]==1)
        v["age"][v["target"]] = 0.
    if e.kick or e.snap:
        v["count"] += 1
    active = np.arange(3) < min(3, 1+v["count"]//3)
    if s.calm>6 and s.togo>16:
        active = np.arange(3) == v["target"]
    v["draw"] += (active.astype(float)-v["draw"])*(1-np.exp(-dt/1.6))
    if shot < 1:
        v["draw"][:] = 1.
    bass = float(v["bass"])
    # The investigation changes viewpoint every eight bars. Keep the
    # knot fixed through the build, then unfold the opposite diagonal.
    corner = (s.scene + int(v["second"]))%4
    i, d, arm, fine, power = v["layouts"][corner]
    t = float(v["clock"]*f.knob["tension"])
    strand = arm.astype(np.float32)
    reach = np.maximum(v["draw"][arm], max(.45*go, e.lift))
    frequency = (1.5, 2.5, 1., 2.)[s.scene%4]
    wave = np.sin((frequency*d+.25*strand)*np.pi + .65*np.sin(t*2))**2
    taut = (d > 1.83*(1-reach)) & (d < 1.89)
    taut &= (d < 1.62) & (wave>.41) & ((arm != 2) | (d<1.45))
    string = taut & (fine | (wave > 1.09-.11*go-.10*bass))
    shadow = (.25+.40*go+.22*salvo)*power
    # Copper annuli have unlit centres. They crawl towards the knot
    # during the build. Bass pressure spreads the torn lips apart.
    holes = 1.57 - .48*e.lift + .16*np.sin(.46*t+strand*2.1)
    width = f.knob["bore"]*(.083+.093*bass)
    radius = abs(d-holes)
    rim = (radius>width*.48) & (radius<width*1.23)
    intact = (radius>width*1.23) & string
    violet = intact*shadow
    orange = rim*(.44+.32*bass+.22*salvo)
    lilac = (intact & fine)*power*(.23+.21*wave+.15*salvo)

    # Low and sharp hits pull from different directions. Each impact
    # starts a compression that crosses two beams before dying away.
    k, a = v["kick"], v["snap"]
    strike = np.where(arm==0, k, np.where(arm==1, a, min(k,a)+.09)).astype(np.float32)
    offset = d if n//8%2 else 2-d
    gap = 2.32*strike-offset
    pull = np.clip(1-abs(gap)/(.245+.175*bass),0,1)
    lilac += pull*power*(.23+.49*go)
    if twin or (go>.65 and n//16%2):
        j, u, branch, thin, _ = v["layouts"][corner^1]
        echo = np.abs(u-(2.2*min(k,a) if shot>2 else shot*1.35))
        rgb[j[(echo<.28) & (thin | (branch==2))]] = (.28+.49*go)*c["copper"]

    # A replay leaves three staggered burn trails and a hot central knot.
    pin = 0.
    if shot < 10:
        flight = shot % 2
        front = (1.9-1.24*flight if twin else 1.37*flight) - strand*(.12 if twin else .035)
        trail = front-d
        jet = np.clip(1-abs(trail)/.68,0,1)*salvo
        orange += jet*power
        pin = (abs(trail)<.08)*salvo*.72 + (d<.28)*max(0.,1-shot/1.15)
    build = min(1., max(.13, s.togo/9))
    dim = s.light*build*(1-.16*h.shine)
    rgb *= dim
    # The lead draws a bright pin back from the puncture to the source.
    age = v["age"][arm]
    point = np.maximum(.10, holes-1.8*age)
    glint = np.clip(1.35-abs(d-point)*7.6,0,1)*np.clip(1.45-age,0,1)
    white = pin*dim + glint*s.hero_light*build**.5*.70
    for ch in range(3):
        rgb[i,ch] += (violet*c["bruise"][ch] + orange*c["copper"][ch] +
                      lilac*c["twine"][ch])*dim + white*c["pin"][ch]
    rgb *= min(1., .14+3.5*f.energy)
