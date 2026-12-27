"""Spidey Sensei teaches an eight-limbed kata. Two narrowed eyes watch from
the overhead bar. A syllable singles out one violet forearm with lime tape.
The kick stamps, the clap punches across, the bass bends the elbows. Eight fists
shoot out on the drop. In later rounds the class copies in depth, the teacher
flips upside down, and the last combination becomes a diagonal scissor block."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Spidey Sensei (feat. ML)", "artist": "Armand Van Helden, ML", "bpm": 124.0, "seconds": 194}
SWATCHES = {"gi": "#8714ff", "belt": "#4812b4", "wrap": "#beff04", "eyes": "#f5ffbc"}
KNOBS = {"reach": Knob(1., .6, 1.32), "stance": Knob(1., .45, 1.65)}
PADS = {"strike": Pad("fire","wrap"), "invert": Pad("toggle","gi")}
# In pairs around the face, starting with the two forearms above the eyes.
ORDER = (0, 4, 3, 7, 1, 5, 2, 6)


def setup(cube):
    x,y,z = cube.xyz01.T*2-1
    side = cube.rails & (abs(z)<abs(x))
    bar = cube.rails & ~side
    # Corners are shoulder joints. Each end of each front beam carries a limb.
    index = np.where(bar, np.where(y>0,x>0,5-(x>0).astype(int)),
                     np.where(x>0,2+(y<0),6+(y>0)))
    reach = np.where(bar,abs(x),abs(y))
    front = np.flatnonzero(cube.edges & ~side & (z>0))
    depth = np.flatnonzero(side)
    rear = np.flatnonzero(cube.edges & ~side & (z<0))
    joints = np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("voice",330,1040), score=Score(), face=front, limb=index[front],
                d=(1-reach[front])*1.16, top=(y[front]>0), bar=bar[front],
                sides=depth, arm=(1-z[depth])*.5, upper=y[depth]>0,
                left=x[depth]<0, rear=rear, other=index[rear], far=reach[rear],
                joints=joints, cross=cube.diagonals[joints], high=y[joints]>0,
                diag=(x[joints]*y[joints]>0), age=np.full(8,9.), echo=np.full(8,9.),
                call=0, turn=0, stamp=9., slap=9., count=0, first=0, strike=99.,
                low=0., pitch=.4, time=0., round=0)


def hit(t):
    # Straight out, brief hold, then a slower pull back to guard.
    return np.minimum(1.,.55+t*5)*np.clip((.87-t)*1.85,0,1)**2


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1040), count=0, call=0, turn=0, stamp=9.,
                 slap=9., first=0, strike=99., low=0., time=0., round=0)
        v["age"][:] = v["echo"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["echo"] += b
    v["strike"] += b
    if s.drop:
        v.update(first=e.beats, round=s.drops, count=0)
        if f.track and f.track.phrase:
            v["round"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    n = e.beats-v["first"]
    reply = n//8%2
    switch = n//16%2
    act = (s.scene+v["round"])%4
    invert = bool((switch ^ (v["round"]==2)) ^ f.pad["invert"].active)
    if s.drop or f.pad["strike"].pressed:
        v["strike"] = 0.
        v["age"][:] = v["echo"][:] = 0.
    burst = max(0.,min(1.,(10-v["strike"])*.5))
    # The teacher demonstrates in pairs before the class answers.
    lesson = min(1., s.opened/26) if not v["round"] else 1.
    go = max(s.drive*(.25+.75*lesson),burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["stamp"] = 0. if e.kick else v["stamp"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.kick:
        v["turn"] ^= 1
        feet = [2,7] if (v["turn"] ^ invert) else [3,6]
        if act==3:
            feet = [2,6] if v["turn"] else [3,7]
        v["echo"][feet] = 0.
    if e.snap:
        hands = [0,5] if (reply ^ v["turn"]) else [1,4]
        if act==2:
            hands = [4,5] if invert else [0,1]
        v["echo"][hands] = 0.
    if h.note:
        v["pitch"] = h.pitch
        v["count"] += 1
        v["call"] = ORDER[(v["count"]*(-1 if reply else 1)+2*act)%8]
        v["age"][v["call"]] = 0.
        if go>.46 and (switch or burst):
            v["age"][(v["call"]+4)%8] = 0.
    if burst and e.beat and n%2==0:
        v["echo"][int(n//2)%2::2] = 0.

    # Depth rails are the pupils. The impact travels back along a pair of
    # mats from the teacher, leaving a smaller copy behind at the far end.
    i,u = v["sides"],v["arm"]
    high = v["upper"] ^ invert
    t = np.where(high,v["slap"],v["stamp"])
    fly = abs(u-.08-t*1.25)
    stripe = (fly<.13+.07*low)*go
    ankle = (fly<.047)*go
    guard = (abs(u-(.3+.23*low+.14*v["left"]))<.055+.071*low)*go
    hat = (abs(u-.8)<.065)*high*e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    rgb[i] = (c["gi"]*np.maximum(stripe,guard*.68)[:,None]+
              c["wrap"]*(ankle+hat)[:,None])
    i = v["rear"]
    pupil = hit(np.maximum(0.,v["echo"]-.24))*(v["echo"]>.24)
    d = v["far"]-(.73-.44*pupil[v["other"]])
    rgb[i] = c["belt"]*((abs(d)<.072+.08*burst)*go*(.52+.55*low))[:,None]
    rgb[i] += c["gi"]*((abs(d)<.055)*pupil[v["other"]]*go)[:,None]

    # The four shoulder plates fold shut in turn. Only the crossed
    # laces catch the light in the break.
    i = v["joints"]
    lock = v["diag"] == bool(reply ^ v["turn"])
    heavy = (v["high"] ^ invert)
    punch = np.where(heavy,e.crack,e.thump)
    joint = np.where(v["cross"],.27+.38*low+.29*punch,
                     (.34+.45*punch)*go*(lock | (burst>.1)))
    rgb[i] = c["gi"]*joint[:,None]
    rgb *= s.light*(.18+.82*min(1., max(0.,s.togo/8)))

    # Eight elbows, black space at the hinge, lime tape and a closed fist.
    i,j,d = v["face"],v["limb"],v["d"]
    call = hit(v["age"])
    call[v["call"]] = max(call[v["call"]],.73*h.level)
    force = np.maximum(call,hit(v["echo"])*go)
    shift = .08*np.sin(v["time"]*1.6+np.arange(8)*np.pi/2)
    extension = (.22+.15*low+shift*f.knob["stance"]+.09*burst+
                 (.42+.13*v["pitch"])*force*f.knob["reach"])
    scissors = v["round"]>=3 and go>.45
    if scissors:
        # Opposite forearms cut past each other. The clap reverses the cut.
        pair = np.array([1,-1,-1,1,1,-1,-1,1])
        cross = pair*(1-2*v["turn"])*(.25-.49*e.crack)
        extension = .54+cross+.23*force+.14*burst
    wrist = np.clip(extension,.16,.95)[j]
    active = np.maximum(force[j],.23+.77*go)
    rel = wrist-d
    sleeve = (rel>.14)*(abs(d-wrist*.41)>.045)*(d>.065)
    tape = (abs(rel)<.102+.03*go)*(abs(rel-.052)>.017)
    knuckle = (abs(rel+.036)<.068)*call[j]
    light = s.light*(.24+.76*min(1.,max(0.,s.togo/7)))
    cloth = c["wrap"]*.69 if scissors else c["gi"]
    wraps = c["gi"] if scissors else c["wrap"]*.85
    shape = cloth*(sleeve*(.58+.4*low)*active*light)[:,None]
    shape += wraps*(tape*(.29+.52*active)*light)[:,None]
    shape += c["eyes"]*(knuckle*.88*s.hero_light)[:,None]
    if lesson<1:
        # The named arm always answers even when the others are tucked up.
        demo = ((j+reply*2)%4 <= int(lesson*4))
        shape *= np.maximum(demo,call[j])[:,None]
    # A pair of eyes in the central gap. The pupils close together as
    # the build tightens, then open wide and swap to the opposite beam.
    stare = v["bar"] & (v["top"] ^ invert)
    eyes = stare & (abs(d-(.96-.065*h.pitch+.085*e.lift))<.063+.055*h.level)
    shape[eyes] = c["eyes"]*((.53+.38*h.level)*s.hero_light)
    rgb[i] = shape
    rgb *= min(1.,.095+3.6*f.energy)
