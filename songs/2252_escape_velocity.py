"""A stone thrown off the Māhia headland. Short hops come back down the left post,
long throws turn into orbits, the last stretches to a needle. Each clear note
kicks the stone ahead of its sea-green reflection. The bass lifts the swell,
a kick splits a breaker and a clap blows the crest away into spray.
At the drop the stone clears the headland for good. Its wake bursts out of
the top corner and the waves take flight in its place, in pairs next time."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Mahia Madness (Original Mix)", "artist": "Chaos In The CBD, Jon Sable", "bpm": 127.0, "seconds": 366}
SWATCHES = {"deep": "#00618b", "sea": "#00cf89", "spume": "#62ffcf", "chalk": "#fff8e3"}
KNOBS = {"tide": Knob(1, .5, 1.45), "wake": Knob(1, .3, 1.7)}
PADS = {"throw": Pad("fire", "chalk"), "undertow": Pad("hold", "deep")}


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    # Unfold the audience square, measuring in edge lengths from the headland.
    r = np.maximum(abs(x), abs(y))
    a, b = x/r.clip(.1), y/r.clip(.1)
    orbit = np.where(abs(a) > abs(b), np.where(a < 0, 1+b, 5-b),
                     np.where(b > 0, 3+a, 7-a)) * .5
    face = np.flatnonzero(z > .79)
    shore = np.flatnonzero((y < -.78) & ~cube.posts)
    along = np.where(abs(x) < abs(z), x, z)
    cliffs = np.flatnonzero(cube.posts | (cube.corners & (y < 0)))
    return dict(score=Score(), hero=Hero("lead", 340, 860), orbit=orbit[face], face=face,
                shore=shore, cliffs=cliffs, along=along, x=x, y=y, z=z, grain=at.grain,
                range=at.gaps[:, 3], time=0., age=0., kick=9., snap=9., aim=0.,
                manual=9., side=1, note=9., origin=0, push=0., bass=0., escaped=False)


def tint(rgb, i, tone, a):
    j = np.flatnonzero(a > .008)
    rgb[i[j]] += a[j, None] * tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 340, 860), age=0., kick=9., snap=9., manual=9.,
                 note=9., origin=0, push=0., bass=0., escaped=False)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if not v["escaped"] and f.track and f.track.phrase:
        v["escaped"] = any(part.kind == "chorus" and part.time < (f.track.elapsed or 0)
                           for part in f.track.phrases)
    if s.drop:
        v["escaped"] = True
        v.update(origin=e.beats, age=0., push=0.)
    v["time"] += db * (-1 if f.pad["undertow"].held else 1)
    t = v["time"]
    n = e.beats-v["origin"]
    act, flip, sync = s.scene%4, n//8%2, n//16%2
    launch = max(0., min(1., (10-s.since)/2))
    go = max(s.drive, launch)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["side"] *= -1
    v["manual"] = 0. if f.pad["throw"].pressed else v["manual"]+db
    v["note"] += db
    if h.note:
        v.update(note=0., aim=h.pitch, push=v["push"]+.17)
    step = v["push"]*(1-np.exp(-db/.12))
    v["push"] -= step
    v["age"] += db*(.54+.46*go)+step
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-db/.18))
    bass, k, clap = v["bass"], v["kick"], v["snap"]
    hit = max(h.level, np.exp(-v["note"]/.33))
    strength = .35+.65*go
    build = min(1., max(0., s.togo/9))
    x, y, z = v["x"], v["y"], v["z"]

    # Two rows of surf. A run-up on the floor splits around the headland.
    i = v["shore"]
    u = v["along"][i]
    d = abs(u+.28*np.sin(.75*t+z[i]*2)) if sync else abs(u)
    breaker = abs(d-(1.02-min(1., k*1.43) if flip else min(1., k*1.43)))
    stripe = np.sin((5+2*act)*u + 3*z[i] - t*2.6 + .65*np.sin(4*x[i]+t))
    power = np.where(z[i]>.75, 1., .68 if go>.5 else .19)*strength
    tint(rgb,i,c["deep"], (stripe > .34-.32*bass)*power*(.64+.35*bass))
    tint(rgb,i,c["sea"], (breaker < .24+.14*bass)*power*max(0., 1.2-k))
    tint(rgb,i,c["spume"], (breaker < .073)*power*max(0., 1.-k))
    foam = (v["grain"][i]>.78)*(stripe>.51)
    tint(rgb,i,c["spume"], foam*e.air*power*1.4)

    # The sea line rolls independently on each piling. A clap tears it loose.
    i = v["cliffs"]
    swell = .5+.5*np.sin(x[i]*1.85+z[i]*(1-sync)*1.8-t*(.68+.23*act))
    level = (.18+.68*bass+.34*swell+.22*launch)*f.knob["tide"]*(.5+.5*go)
    depth = level-1-y[i]
    front = np.where(z[i]>0, 1., .53*go)
    cuts = np.sin(14*depth+3*t) > .02
    tint(rgb,i,c["deep"], (depth>.095)*cuts*front*(.53+.46*bass))
    tint(rgb,i,c["sea"], (depth>0)*(depth<.30+.20*bass)*front*(.57+.43*bass))
    tint(rgb,i,c["spume"], (abs(depth)<.056)*front*(.48+.5*hit))
    spray = abs(depth+1.25*clap-.5*clap**2)
    tint(rgb,i,c["spume"], (spray<.26)*(v["grain"][i]>.27)*front*
         np.where(x[i]*v["side"]>0, 1., .35)*max(0.,1.-clap)*strength)

    # A fan of concentric bow waves from the point of escape, then only their echoes.
    if launch:
        dist = v["range"]
        a = abs(dist-(.12+s.since*.88)%1.83)
        ring = (a<.18)*np.where(z>.35,1.,.48)*launch
        rgb += (ring*(.6+.4*e.thump))[:,None]*c["sea"]
        rgb += ((a<.052)*launch)[:,None]*c["spume"]
    rgb *= s.light*(.22+.78*build)*(1-.24*hit)

    i, u = v["face"], v["orbit"]
    def track(where, way, length, tone, power, radius):
        lag = (way*(where-u)+.32)%4-.32
        gap = radius+.073
        if tone is c["chalk"]:
            rgb[i[abs(lag)<gap]] *= .06
        trail = np.clip(1-(lag-gap)/(.56*length*f.knob["wake"]),0,1)*(lag>gap)
        tint(rgb,i,c["sea"],trail*power*.8)
        tint(rgb,i,tone,(abs(lag)<radius)*power)
    light = s.hero_light*(.42+.58*build)
    if not v["escaped"]:
        # Reel it back under gravity, then let it orbit. Coil for the last throw.
        phase = v["age"]%4/4
        kind = 3 if s.togo<16 else (act+sync)%4
        if kind < 2 or s.calm>4:
            height = (.64+.62*kind if s.calm<4 else .71)+.3*v["aim"]
            where = height*4*phase*(1-phase)
            way = 1 if phase<.5 else -1
        else:
            way = -1 if flip and kind==2 else 1
            where = way*4*phase if kind==2 else 1.57*np.sin(np.pi*phase)**4
            if kind==3 and phase>.5:
                way = -1
        if s.togo<4:
            where, way = .56*build, -1
        track(where,way,.64+.32*go,c["chalk"],light*(.80+.56*hit),.085+.064*hit)
    elif s.since<1.05:
        track(1.09*s.since,1,1.12,c["chalk"],1.25,.16)
    else:
        # With the stone gone the two lips of its wake rise and meet overhead.
        phase = (v["age"]/(4 if act%2 else 3))%1
        reach = (.62+.38*go)*(1.35+.42*v["aim"]+.3*launch)
        for j in (0,1):
            p = (phase+j*.38*flip)%1
            point = reach*(np.sin(np.pi*p)**(1+sync))
            if act>=2 or s.drops>1:
                point = 2.-point
            way = (1-2*j)*(1 if p<.5 else -1)*(-1 if act>=2 or s.drops>1 else 1)
            track(point if not j else 3-point,way,.51+.18*go,c["spume"],
                  light*(.48+.48*hit+.2*launch),.086+.062*hit)
    if v["manual"]<2:
        track(1.98*np.sin(np.pi*v["manual"]/2),1 if v["manual"]<1 else -1,.85,c["chalk"],1.,.13)
    rgb *= min(1., .16+3*f.energy)
