"""Angel Dust. Copper palms clap low in the dark and leave a cold cloud.
Each snare shakes out a fresh print. The bass fans it into flight feathers
and the high line combs their tips. All eight palms clap at the drop, the
wings hang for a bar and a black body dives through them. On the return
it climbs through upside down wings, then banks between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Angel Dust", "artist": "Dieselboy/Mark The Beast", "bpm": 172.0, "seconds": 318}
SWATCHES = {"dust":"#70afff", "wing":"#1456ff", "chalk":"#e9faff", "palm":"#ff5a16"}
KNOBS = {"plume": Knob(1., .5, 1.5), "wingspan": Knob(1., .55, 1.4)}
PADS = {"clap": Pad("fire","chalk"), "dive": Pad("fire","wing")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x, a.y, a.z
    # Arc distance from the centre of the brow, round the shoulders to
    # each wingtip. A second pair on the rear truss is seen through it.
    axis = abs(cube.xyz).argmin(1)
    arc = np.where(axis==1, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    depth = (axis==2)&~a.corner
    return dict(score=Score(), hero=Hero("lead",530,1080), near=a.near, arm=a.arm,
                x=x, y=y, z=z, arc=arc, depth=depth, grain=a.grain,
                phase=(a.lane*6.28).astype(np.float32), diag=cube.diagonals,
                gain=np.where(z>0, 1., .22).astype(np.float32),
                age=np.full(8,99.,np.float32), power=np.zeros(8,np.float32),
                clock=0., count=0, start=0, dive=99., foot=9., up=0., note=9.,
                wind=0., pitch=.5, bass=0., turn=1, side=1)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w["age"].fill(99.)
        w.update(start=0,count=0,dive=99.,foot=9.,note=9.,up=0.,wind=0.,bass=0.,
                 hero=Hero("lead",530,1080))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    w["clock"] += dt
    t = w["clock"]
    if s.drop:
        w.update(start=e.beats,turn=s.drops)
        if f.track and f.track.phrase:
            w["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-w["start"]
    big = max(0.,min(1.,(10-s.since)*.5))
    # In the quiet opening a single hand comes into view before the other.
    early = not s.drops and s.opened<16
    go = max(big,s.drive*(.32 if early else 1.))
    w["foot"] = 0. if e.kick or s.drop else w["foot"]+dt
    w["note"] += dt
    if h.note or h.on and abs(h.pitch-w["pitch"])>.2 and w["note"]>.27:
        w.update(note=0.,pitch=h.pitch,side=-w["side"])
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt/.16))
    bass = w["bass"]
    w["wind"] += dt*(.29+.55*bass)
    flying = max(big, .83*go, .72*s.storm, .36*h.shine)
    w["up"] += (flying-w["up"])*(1-np.exp(-dt/(.39 if flying>w["up"] else 3.)))
    if s.drop:
        w["up"] = 1.
    # A small clap leaves a print on one front corner. The break answers
    # across a diagonal, then across the two shoulders, then all eight.
    w["age"] += dt
    if s.drop or f.pad["clap"].pressed or e.snap or not w["count"] and f.energy>.10:
        k = w["count"]
        a = (1,5,7,3,5,3,1,7)[k%8]
        group = [a]
        if go>.4:
            group = [a,a^(6 if n//8%2 else 4)]
            if big or n//16%2:
                group.append(a^1)
        if s.drop or f.pad["clap"].pressed:
            group = list(range(8))
        w["age"][group] = 0.
        w["power"][group] = min(1.,.60+.08*k+.22*go)
        w["count"] += 1
    a = w["age"][w["near"]]
    r, seed, phase = w["arm"], w["grain"], w["phase"]
    x,y,z = w["x"], w["y"], w["z"]
    size = (.21+.60*(1-np.exp(-a*1.85)))*f.knob["plume"]*w["power"][w["near"]]
    # Powder rolls off a dense white rim, falls in different streams
    # down each strand, then settles into the braces at floor level.
    fall = .5+.5*np.sin(15*y+phase+3.5*t+seed*4)
    distance = r-size+.105*fall
    fleck = np.clip(2.8*seed+.63*fall-1.58,0,1)
    cloud = np.clip(-distance*9,0,1)*np.exp(-a/2.1)*fleck
    rim = np.clip(1-abs(distance+.045)*8,0,1)*np.exp(-a/1.2)
    gain = w["gain"]+big*.34*(z<0)
    dust = gain*(.76*cloud+.8*rim)
    # The slap of the kick brings copper hands together, then they spring
    # apart. A bar later the wrists catch at the opposite end of the frame.
    age = w["foot"]
    bounce = 1-np.exp(-age*3.3)
    top = (n//16%2==1 and go>.4)
    palm = abs(x)-(.12+.63*bounce)
    rail = (y>.79 if top else y<-.79)&~w["depth"]
    hands = (abs(palm)<.22+.09*bass)*rail*(.12+.88*np.exp(-age/.61))
    fingers = ((palm<-.23)&(palm>-.49)&(np.cos(57*palm)>0))*rail
    copper = (hands+fingers*.32)*gain*(.41+.59*go)
    # Long overlapping flight feathers. Sub opens the fan, kick folds
    # the tips back, the lead picks a single vane and bleaches its shaft.
    up = w["up"]
    arc = w["arc"]
    if (w["turn"]%2==0 and s.drops) or s.scene%3==2:
        arc = 4-arc
    lag = (z<0)*.38
    sweep = np.sin(1.57*t-lag)*(.19+.18*go)
    twist = np.sign(x)*(.32*np.sin(.79*t) if n//8%2 else 0.)
    if s.since<4:
        # Hold the wings outstretched, roots staying on the upper braces.
        sweep = -.21*np.cos(s.since*np.pi*.5)
        twist = -.16*(z<0)
    shaft = arc-sweep+twist-.33*e.thump+lag
    rib = shaft*(2.05 if s.scene%2 else 1.62)+.14*np.sin(phase)+.21*w["wind"]
    fray = np.abs(rib-np.rint(rib))
    end = (1.12+1.29*up+.65*bass+.48*big)*f.knob["wingspan"]
    span = (shaft>.38)&(shaft<end)&~w["depth"]
    feathers = span*(fray<.105+.074*bass+.062*big)
    blue = feathers*gain*(.25+.73*up)*(.78+.22*fall)
    dust += (fray<.039)*feathers*gain*(.17+.37*up)
    note = max(h.level,np.exp(-w["note"]/.43))
    quill = np.abs(arc-(.64+2.1*w["pitch"]+.19*sweep))
    bleach = (quill<.15+.123*note)*~w["depth"]*np.where(x*w["side"]>0,1.,.29)
    white = bleach*(.18+.82*note)*gain*(.38 if early else 1.)
    if early:
        blue *= .22
        copper *= (x<0) | (w["count"]>4)
    if big:
        dust += big*.48*w["diag"]*(.44+.56*seed)
    # Back braces become wings for four beats. A dark body then dives
    # through both wings, leaving a thin rim where dust catches the air.
    w["dive"] = 0. if f.pad["dive"].pressed or s.drop else w["dive"]+dt
    if f.pad["dive"].pressed:
        w["dive"] = 4.
    dive = w["dive"]-4.
    if 0<=dive<3.4:
        height = (1.52-.92*dive)*(1 if w["turn"]%2 else -1)
        off = y-height+.19*x+.33*(1-z)
        if w["turn"]>=3:
            off += x*.48*np.sin(2.4*dive)
        hole = abs(off)<.34
        dust[hole],blue[hole],white[hole],copper[hole] = 0.,0.,0.,0.
        blue += (abs(abs(off)-.42)<.065)*gain
    light = s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    for k in range(3):
        rgb[:,k] += (light*(dust*c["dust"][k]+blue*c["wing"][k]+copper*c["palm"][k])
                     +white*s.hero_light*c["chalk"][k])
    rgb *= min(1.,.15+3.2*f.energy)
