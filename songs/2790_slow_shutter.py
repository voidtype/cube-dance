"""Slow Down. A red water balloon tied to the front truss and a silver pin, one jab per note.
The knot jerks on the snare and the load swings and distends with the sub. A kick sends
a compression wave through it. In the break it hangs by a thread. The pin finally goes in
on the drop and the skin peels back in a beat. The water keeps its shape for two bars,
then comes apart into drops, still in slow motion. Alternate takes run the fall backwards.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Slow Down", "artist": "June Miller", "bpm": 172.0, "seconds": 228}
SWATCHES = {"skin": "#ff0641", "fold": "#a2053c", "water": "#007aff",
            "lip": "#18dcff", "pin": "#fff3eb"}
KNOBS = {"swing": Knob(1., .25, 1.55), "gravity": Knob(1., .3, 2.)}
PADS = {"pierce": Pad("fire","skin"), "suspend": Pad("hold","water")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A U down each side, from the tie at the top to the belly at the bottom.
    u = np.where(np.abs(y)>np.abs(x), np.where(y>0,abs(x),4-abs(x)),2-y)
    front = (z>.75)
    flat = np.where(abs(x)>abs(z),z,x)
    return dict(score=Score(), hero=Hero("lead",300,985), x=x,y=y,z=z,u=u,
                side=np.sign(x), front=front, flat=flat, depth=(1-z),
                track=np.where(cube.posts,y,flat), diag=cube.diagonals,
                lane=cube.rng.random(len(cube.runs)).astype(np.float32)[
                    np.repeat(np.arange(len(cube.runs)),[r.stop-r.start for r in cube.runs])],
                swing=0., kick=9., snap=9., jab=9., hit=2., hand=1, bass=0.,
                take=0, clock=0., burst=999., fall=0., start=0)


def band(d, width):
    return np.clip((width-abs(d))*32+.5,0,1)


def paint(rgb, tone, level):
    for j in range(3):
        rgb[:,j] += tone[j]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snap=9.,jab=9.,burst=999.,fall=0.,take=0,start=0,bass=0.,
                 hero=Hero("lead",300,985))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    side,front = v["side"],v["front"]
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    low = v["bass"]
    v["jab"] += b
    if h.note or (h.on and v["jab"]>.32 and abs(h.pitch-v.get("pitch",.5))>.19):
        v.update(jab=0.,pitch=h.pitch,hand=-v["hand"],hit=3.56-3.14*h.pitch)
    if s.drop or f.pad["pierce"].pressed:
        v.update(take=v["take"]+1,burst=0.,fall=0.,start=e.beats,jab=0.,hit=2.)
        if s.drop and f.track and f.track.phrase:
            v["take"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                               for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.10))
    age = v["burst"]
    v["burst"] += b
    if age>7.5 and not f.pad["suspend"].held:
        v["fall"] += b*f.knob["gravity"]
    reverse = v["take"]%2==0
    wet = age < 8 or (v["take"] and s.calm<5 and s.togo>16)
    hold = max(0.,min(1.,9-age))
    go = max(s.drive,hold)
    n = e.beats-v["start"]
    act = (n//32+v["take"])%3
    v["swing"] += b*(.16+.19*go+.09*(act==2))*(1-.95*hold)
    swing = np.sin(v["swing"])*f.knob["swing"]
    pull = .38*swing*(1-y)*.6
    k,a = v["kick"],v["snap"]
    tension = min(1.,s.togo/8)
    energy = min(1.,.21+3*f.energy)
    # Deep rounded folds on the inside of the rubber. The load tugs at its tie.
    tie = .24*swing + .26*np.exp(-a*3)*(-1 if n//8%2 else 1)
    r = np.sqrt(((x-pull)*.99)**2 + ((y+.10+.12*low)*.95)**2 + (.92*(z-.89))**2)
    radius = .83+.14*low+.035*go+.08*hold+.07*np.cos(v["clock"]*.81)
    rim = radius-r
    fill = np.clip(rim*22+.5,0,1)
    fold = band(rim-.035,.036)
    if wet:
        # The black slit starts at the puncture. Two curled lips fly apart.
        split = np.where(side==v["hand"],abs(u-2),4-abs(u-2))
        lip = split-4*min(1.2,age*1.7)
        skin = (lip>0)*(age<.7)
        loose = min(1.,v["fall"]/4)
        # On the return take the loose water assembles from below before
        # the suspended shape can fall apart again.
        if reverse:
            loose = max(loose, min(1.,max(0.,(5-age)/2)))
        drift = -v["fall"]-min(5.,age)*1.45 if reverse else v["fall"]
        if n//16%2:
            drift = drift*side
        # Water pulls into strings and then beads, with a bright meniscus.
        q = v["track"]*(1.55+.25*(act==2))+.29*v["lane"]+.22*side
        q += (.31+.16*go)*drift + .21*np.sin(2*x+v["fall"]*.44)
        wave = abs(q-np.rint(q))
        beads = band(wave,.094+.027*low)
        pool = band(wave-.088,.021)
        body = (1-loose)*fill + loose*beads*np.where(front,1.,.32)
        edge = (1-loose)*fold + loose*pool*np.where(front,1.,.37)
        paint(rgb, c["water"], (body*(1.-skin)*(.65+.19*go+.15*hold*loose)))
        paint(rgb, c["lip"], (edge*(1.-skin)*.48))
        if age<.7:
            paint(rgb, c["skin"], (fill*skin))
            paint(rgb, c["pin"], (band(lip,.18)*front))
        # Broken neck and tail fly to opposite corners in the replay.
        shred = y*side*(1 if reverse else -1)
        paint(rgb, c["skin"], ((shred>.78)*front*(abs(x)>.72)*(.38+.5*e.crack)))
    else:
        crease = .5+.5*np.sin(12*u+4*pull+v["lane"]*2.1)
        paint(rgb, c["skin"], (fill*(.32+.24*go+.21*crease)))
        paint(rgb, c["fold"], (fill*(1-crease)*.67))
        paint(rgb, c["water"], (fold*(.34+.23*low)))
    # Impacts from below travel a long way into the sides. The snare flicks
    # the knot and pulls two ends of the cord out and down the front.
    speed = 2.7 if act==0 else 3.65
    if k<1.65:
        d = 1+y+.55*v["depth"]+.21*abs(x)-speed*k
        if n//8%2:
            d += .37*x
        paint(rgb, c["water"], (band(d,.21)*go*.68*(z>-.66)))
        paint(rgb, c["lip"], (band(d+.10,.049)*go*.36))
    knot = band(x-tie,.14+.16*e.crack)*(y>.77)*front
    paint(rgb, c["skin"], (knot*.95))
    if a<1.5:
        cord = u-side*tie+.48*v["depth"]-a*3.8
        paint(rgb, c["skin"], (band(cord,.20)*(z>-.55)*(.29+.47*go)))
        paint(rgb, c["pin"], (band(cord,.047)*front*.50))
    hat = (v["diag"] & (z>0)) * min(.50,max(0.,1.3*e.air-.39))*max(0.,1-abs(f.audio.beat-.5)*5)
    paint(rgb, c["lip"], hat)
    rgb *= s.light*(.25+.75*tension)*(1-.25*h.level)
    # The point comes in from the wing and leaves a long dark cut behind it.
    jab = v["jab"]
    point = v["hit"]+.22*np.exp(-jab*6)
    distance = abs(u-point)
    steel = (side==v["hand"])*front
    shine = max(.29,h.level,np.exp(-jab*2))
    rgb *= 1-(band(distance,.46)*steel*.94)[:,None]
    pin = band(distance,.105+.13*shine)+.62*band(distance-.32,.045)
    paint(rgb, c["pin"], (pin*steel*shine*1.06*s.hero_light))
    rgb *= energy
