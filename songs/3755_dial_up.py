"""Cyberlove, 1997. A red light comes on in a beige box. The front left
modem sings a mauve question up a coiled cord. A sea green reply starts out
wrong, then repeats its exact spacing. The kick redials, the snare spits
static and the bass stretches the coil. At lock the lamps stay on and two
streams of data interleave. The next connection splits into separate lines,
then crosses them. Pick up the receiver to break the connection."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cyberlove - Original Mix", "artist": "Robert Babicz", "bpm": 127.0, "seconds": 525}
SWATCHES = {"dial": "#fa52a2", "answer": "#03d6a0", "case": "#ffcf91",
            "busy": "#ff1804", "sync": "#fff1da"}
KNOBS = {"baud": Knob(1., .5, 1.75), "curl": Knob(1., 0., 1.8)}
PADS = {"redial": Pad("fire","dial"), "pickup": Pad("hold","busy")}


def setup(cube):
    g = Place(cube)
    def cord(corners):
        # Assign each elbow just once. The parallel strips are different
        # phases of a coil, so a pulse winds from one strip to the next.
        q = np.full(cube.n, -1., np.float32)
        for leg,(a,b) in enumerate(zip(corners,corners[1:])):
            i,d = cube.route(a,b)
            q[i] = d+leg
        i = np.flatnonzero((q>=0) & ~(np.isin(g.near,[1,6]) & g.corner))
        u = q[i]
        return i,u,np.sin(26*u+g.lane[i]*6.28).astype(np.float32),g.grain[i]
    return dict(score=Score(), hero=Hero("lead",275,640),
                send=cord([1,3,7,6]), reply=cord([1,5,7]), bypass=cord([1,0,4,6]),
                boxes=[(cube.corner[j],cube.diagonals[cube.corner[j]]) for j in (1,6)],
                time=0., step=0., phase=0., slot=-1, kick=8., snap=8., note=8.,
                pitch=.5, bit=0, call=np.zeros(64,np.float32), reply_bits=np.zeros(64,np.float32),
                start=0, mode=0, count=0, low=0., hold=0., redial=99., lifted=False)


def block(u,r):
    return np.clip((r-np.abs(u))*55+.5,0,1)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,640),start=0,mode=0,count=0,hold=0.,kick=8.,
                 snap=8.,note=8.,slot=-1,bit=0,redial=99.)
        v["call"].fill(0)
        v["reply_bits"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats, mode=s.drops)
        if f.track and f.track.phrase:
            v["mode"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    swap, split = n//8%2, n//16%2
    act = (n//32+max(0,v["mode"]-1))%4
    pickup = f.pad["pickup"].held
    if pickup and not v["lifted"]:
        v["call"].fill(0)
        v["reply_bits"].fill(0)
    v["lifted"] = pickup
    v["redial"] = 0. if f.pad["redial"].pressed else v["redial"]+b
    lock = max(0.,min(1.,(11-s.since)/3))
    online = 0. if pickup else max(lock,s.storm if s.drops and s.calm<3 else 0.)
    go = max(s.drive,lock)
    v["kick"] = 0. if e.kick or s.drop or v["redial"]==0 else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (max(e.rumble,f.audio.bass)-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["time"]%1
    # The calling end writes a short history of actual attacks. Initially
    # the other end samples the hiss instead. More bits agree on each attempt.
    slot = int(phase*4)
    if slot!=v["slot"]:
        v["slot"] = slot
        v["bit"] = (v["bit"]+1)%64
        k = v["bit"]
        v["call"][k] = 0.
        accuracy = max(online,min(.88,e.lift+.13*(n//8%5)))
        echo = v["call"][(k-(4 if split else 8))%64]
        v["reply_bits"][k] = echo if (k*5%8)/8<accuracy else min(1.,e.air*3)*float(slot%2)
        if slot and low>.15:
            v["step"] += (.08+.13*low)*(-1 if swap else 1)
    v["phase"] += (v["step"]-v["phase"])*(1-np.exp(-b/.092))
    v["note"] += b
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.17) or v["redial"]==0:
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
        v["call"][v["bit"]] = 1.
    v["hold"] += b*f.knob["baud"]*(.30+.33*go+.21*online)
    beat = v["kick"]
    tight = min(1.,s.togo/8)
    travel = v["hold"]
    quiet = min(1.,.18+.82*go)
    dent = .16 if pickup else 1.
    dim = s.light*(.23+.77*tight)*dent
    hue = (c["dial"],c["answer"]) if not swap else (c["answer"],c["dial"])
    for j,name in enumerate(("send","reply","bypass")):
        if j==2 and (online<.42 or (not lock and not split)):
            continue
        i,u,twist,grain = v[name]
        length = 2 if j==1 else 3
        t = length-u if j==1 else u
        q = t+twist*(.042+.042*low)*f.knob["curl"]
        # The two front edges of each L have different jobs in call mode.
        # On connection the same pair carries both directions at once.
        carrier = (q*(3. if act in (0,3) else 4.)+v["phase"])%1
        winding = block(carrier-.5,.071+.077*low)
        power = (.16+.57*go)*(.85 if j!=2 else .43)
        if j==1 and (go<.42 or (n<8 and not v["mode"])):
            power *= .28
        out = winding*power*(1-online)
        back = np.zeros_like(out)
        if beat<1.15 and j==1:
            # Kick compresses the receiver spring from both ends.
            out += block(abs(u-1)-max(0.,.91-1.22*beat),.19)*(.32+.72*go)
        if j==0 and v["snap"]<1.:
            rip = block(u-1.1-v["snap"]*.91,.25)
            out += rip*(grain>.22)*(.31+.58*go)
        hat = max(0.,1-abs(phase-.5)*6)*min(1.,e.air*3.3)
        hiss = (grain>.84)*(u>1)*hat
        if online>.01:
            # Duplex, alternating teeth, folded pairs, then a crossed line.
            a = np.abs(q-length*.5) if act==2 else q
            speed = -travel if act==3 and j==1 else travel
            width = .105+.036*lock+.016*low
            tx = block((a-speed)%1-.5,width)
            rx = block((a+speed+.5*split)%1-.5,width)
            if act==1:
                tx *= 1. if j==0 else .15
                rx *= 1. if j!=0 else .15
            if j==2:
                tx *= float(swap)
                rx *= float(not swap)
            gain = online*(.94 if j!=2 else .49)
            out += tx*gain
            back = rx*gain
        # A strip of the last three beats, read in opposite directions.
        index = (v["bit"]-np.floor(t*4).astype(int))%64
        bits = v["reply_bits" if j else "call"][index]
        teeth = (t*4%1<.47)*bits*(.75 if j!=2 else 0.)*(1-.68*online)
        # So the colours stay separate even when the streams collide.
        out *= 1-.86*np.minimum(1.,back)
        light = (out[:,None]*hue[j%2]+back[:,None]*hue[1-j%2]
                 +hiss[:,None]*c["sync"])*dim
        light += teeth[:,None]*hue[1-j%2]*s.hero_light*dent*(quiet if j else 1.)
        if j<2:
            # A clear attack launches from the front terminal immediately.
            attack = max(np.exp(-v["note"]/.44),.58*h.level)
            pos = .18+v["pitch"]*.57+.88*min(1.,v["note"])
            if j==1:
                pos = 2-pos
            hot = block(u-pos,.088+.032*h.level)*attack*(1. if j==0 else .57*quiet)
            light += hot[:,None]*c["sync"]*s.hero_light*dent
        rgb[i] += light
    for j,(i,cross) in enumerate(v["boxes"]):
        lamp = max(.94*online, .25+.65*(e.thump if j==0 else e.crack))
        rgb[i] += np.where(cross[:,None], (c["busy"]*(1-online)+c["answer"]*online)*lamp, c["case"]*(.24+.52*online))*s.hero_light
    rgb *= min(1.,.18+f.energy*3.3)
