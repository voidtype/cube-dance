"""A moose loses its footing on black ice. Four knees buckle on the kick, a squeal
shoots one cloven hoof across the floor and a clap hauls the shoulders the other way.
The antlers teeter over the crowd as the legs draw together. On the first fall the
whole rack skates along the ice. Next time it somersaults, then it spins in reverse
while four separate scratches fan out from underneath."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Lose Control","artist":"ShockOne","bpm":130.0,"seconds":361}
SWATCHES = {"hide":"#ae410c","knee":"#ff7718","ice":"#00ebc9","deep":"#006f86","bone":"#fff1c1"}
KNOBS = {"slip":Knob(1.,.38,1.55),"antlers":Knob(1.,.5,1.35)}
PADS = {"tumble":Pad("fire","ice"), "splay":Pad("hold","knee")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    r = np.maximum(abs(x),abs(z))
    # Around the lake, front left = 0, front right = 1.
    loop = np.where(abs(z)>abs(x), np.where(z>0,.5+.5*x/r,2.5-.5*x/r),
                    np.where(x>0,1.5-.5*z/r,3.5+.5*z/r)) % 4
    legs = np.flatnonzero(cube.posts)
    board = []
    for mask in (y<0,y>0):
        i = np.flatnonzero(mask & ~cube.posts)
        board.append((i,loop[i],np.where(z[i]>.72,1.,.45).astype(np.float32),
                      (abs(y[i])>.91),cube.diagonals[i]))
    return dict(score=Score(),hero=Hero("lead",378,1130),legs=legs,board=board,
                height=cube.xyz01[legs,1],which=np.rint(loop[legs]).astype(int)%4,
                outside=r[legs]>.91,near=(z[legs]>0),grip=np.zeros(4),length=np.zeros(4),
                age=99.,kick=9.,snap=9.,note=9.,pitch=.45,slips=0,tilt=1.,balance=0.,mass=0.,
                step=0,stage=0,start=0,t=0.,turn=0.,hoof=0)


def wrap(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",378,1130),age=99.,kick=9.,snap=9.,note=9.,mass=0.,stage=0,
                 step=0,start=0,turn=0.,balance=0.,slips=0)
        v["grip"].fill(0)
        v["length"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,stage=s.drops)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["stage"] = max(s.drops,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                  for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.1))
    n = e.beats-v["start"]
    pair, swap = n//8%2, n//16%2
    gait = (s.scene+v["stage"])%3
    fall = s.drop or f.pad["tumble"].pressed
    v["age"] = 0. if fall else v["age"]+b
    v["kick"] = 0. if fall or e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    age, kick, snap = v["age"], v["kick"], v["snap"]
    burst = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,burst)
    tension = max(0.,min(1.,1-s.togo/12))
    v["mass"] += (e.rumble-v["mass"])*(1-np.exp(-b/.16))
    bass = v["mass"]
    v["t"] += b
    if e.snap:
        v["tilt"] *= -1
    if e.kick:
        v["step"] += 1
    if fall:
        v["grip"][:] = 1.
        v["turn"] = 0.
    # The lead picks a foot. Its opposite loses traction a little later.
    v["grip"] *= np.exp(-b/.74)
    v["note"] += b
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.145):
        foot = (0,1,3,0,1,0,2,1)[v["slips"]%8]^swap
        v.update(note=0.,pitch=h.pitch,hoof=foot,slips=v["slips"]+1)
        v["grip"][foot] = 1.
        if foot>=2 or pair:
            v["grip"][foot^2] = .77
    if e.kick:
        foot = (0,2,1,3)[v["step"]%4]
        v["grip"][foot] = max(v["grip"][foot],.46+.27*go)
    if v["note"]<.38 and v["note"]>=.38-b:
        v["grip"][v["hoof"]^2] = max(.66*go,v["grip"][v["hoof"]^2])
    want = np.maximum(v["grip"],.92*f.pad["splay"].held)
    v["length"] += (want-v["length"])*(1-np.exp(-b/np.where(want>v["length"],.135,.38)))
    slip = v["length"]*f.knob["slip"]*(1-.86*tension)
    tilt = v["tilt"]*(.14+.28*np.exp(-snap/.51))+.31*(slip[0]-slip[1])
    v["balance"] += (tilt-v["balance"])*(1-np.exp(-b/.25))
    # The second fall rocks between head-up and head-down. The third pirouettes.
    flat = burst*min(1.,age*1.9)
    if v["stage"]==2:
        flat *= .5-.5*np.cos(age*np.pi/2)
    way = -1 if (v["stage"]>=3)^f.reverse else 1
    v["turn"] += b*way*(.32+.39*bass+.29*go+.31*(v["stage"]>=3))*burst
    crouch = np.exp(-kick/.4)
    i,y,w = v["legs"],v["height"],v["which"]
    step = (w+v["step"])%2
    lift = (.08+.26*slip[w])*(.58+.42*step)
    knee = .46+.23*step-.21*crouch+.11*np.sin(2*v["t"]+w*1.5)
    if gait==2:
        knee = np.where(step==1,1-knee,knee)
    knee = knee*(1-.59*flat)
    shin = (y>lift+.07)&(y<knee-.104)&v["outside"]
    thigh = (y>knee+.11)&(y<.86-.37*flat)&~v["outside"]
    hide = (shin|thigh)*(.52+.44*go)*(1-.69*flat)
    joint = (abs(y-knee)<.039+.055*bass)*(.62+.36*go)
    hoof = (abs(y-lift)<.037+.047*crouch)*(.57+.43*go)
    plunge = (abs(y-(1-flat))<.14)*burst
    gain = np.where(v["near"],1.,.14+.20*burst)
    # The spray follows a short parabola, one crest per planted foot.
    t = np.clip(kick-.14*step,0,1)
    crest = .24+(.41+.22*bass)*4*t*(1-t)
    snow = (abs(y-crest)<.14)*flat*(.51+.42*bass)
    for ch in range(3):
        rgb[i,ch] += gain*(hide*c["hide"][ch]+joint*c["knee"][ch]+hoof*c["ice"][ch]+plunge*c["bone"][ch]*.74+snow*c["ice"][ch])

    for top,(i,u,front,outer,lace) in enumerate(v["board"]):
        front = np.where(front<.8,.14+.36*burst,1.)
        if top:
            # The shoulders seesaw opposite the skating feet. A clap
            # throws one shoulder out past the body.
            off = abs(wrap(u-.5-v["balance"]))
            shoulder = (off<.30+.19*bass)*(1-.76*flat)*(.55+.39*go)
            slap = abs(off-.16-min(1.,snap*1.54))<.18
            shoulder *= outer | (off<.11)
            rgb[i] += (shoulder*front)[:,None]*c["hide"]
            rgb[i] += (slap*front*max(0.,1-snap))[:,None]*c["knee"]
        else:
            # A hoof cuts two parallel grooves, with a black cleft through the toe.
            origin = np.rint(u).astype(int)%4
            d = wrap(u-origin)
            direction = np.where((origin%2)==swap,1.,-1.)
            progress = d*direction
            reach = .068+.46*slip[origin]+.14*burst
            end = abs(progress-reach)
            toe = (end<.077)&(end>.022)
            groove = (progress>0)&(progress<reach-.072)
            frost = groove*(outer | (burst>.5))*(.51+.39*bass)
            spray = (abs(d)<.038+.15*crouch)*lace*go
            rgb[i] += (frost*front)[:,None]*c["deep"]
            rgb[i] += ((toe*(.52+.48*go)+spray)*front)[:,None]*c["ice"]
            if burst:
                skid = abs(wrap(u-.5-v["turn"]))
                rgb[i] += ((skid<.52)*burst*front)[:,None]*c["ice"]
        # Antlers have two broad palms with three tines on the outer truss.
        # Their reflection rises to meet them when the animal goes down.
        rack = abs(wrap(u-.5-v["balance"]*.65))
        if not top and burst:
            rack = abs(wrap(u-.5-v["turn"]))
            rack = np.minimum(rack,2-rack)
        strength = (1-.87*flat) if top else .065+.935*flat
        flare = np.exp(-v["note"]/.34)
        span = f.knob["antlers"]*(.82+.17*h.level+.22*flare)
        q = rack/span
        palm = (q>.21)&(q<.47)&~outer
        tines = (abs(q-.22)<.029)|(abs(q-.38)<.034)|(abs(q-.56)<.039)
        bone = (tines | palm)*front*strength*(.51+.35*flare+.33*burst)
        rgb[i] += bone[:,None]*c["bone"]
    rgb *= s.light*(1-.8*tension)*min(1.,.2+3.4*f.energy)
