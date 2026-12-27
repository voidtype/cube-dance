"""Make Me Feel. Two violet paddles on opposite corners of the chest.
Every syllable charges one plate, the snare swaps their polarity and the
kick squeezes the ribs. Both discharge on the drop. A raspberry heartbeat
runs out of the metal, two distinct contractions. Next time the returning
pulse crosses the first and keeps the other diagonal alive."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Make Me Feel", "artist":"Toronto Is Broken", "bpm":174.0, "seconds":230}
SWATCHES = {"gel":"#5e16ff", "pulse":"#ff0052", "plate":"#975aff", "arc":"#ffe6f8"}
KNOBS = {"pressure":Knob(1,.4,1.5), "delay":Knob(.33,.19,.55)}
PADS = {"shock":Pad("fire","arc"), "swap":Pad("toggle","gel")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance around the chest in edges from either top corner.
    face = np.flatnonzero(z>.77)
    leads = np.flatnonzero((z<=.77)&(z>-.82)&cube.rails)
    far = np.flatnonzero((z<=-.82)&cube.posts)
    return dict(score=Score(),hero=Hero("voice",310,680),face=face,leads=leads,far=far,
                up=a.up, diag=cube.diagonals[face], x=x[face], y=y[face],
                depth=(.8-z[leads])*.64, leadside=np.sign(x[leads]*y[leads]),
                from_left=(2+x[face]-y[face])*.5, from_right=(2-x[face]-y[face])*.5,
                charge=np.zeros(2), last=0, pulse=9., snap=9., shock=99.,
                pitch=.5, age=9., energy=0., polarity=1, base=0, t=0.)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",310,680),last=0,pulse=9.,snap=9.,shock=99.,
                  age=9.,energy=0.,base=0,polarity=1)
        st["charge"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["age"] += b
    st["charge"] *= np.exp(-b/.76)
    if h.note or (h.on and st["age"]>.32 and abs(st["pitch"]-h.pitch)>.20):
        st["last"] ^= 1
        st["charge"][st["last"]] = 1.
        st["pitch"],st["age"] = h.pitch,0.
    if s.drop or f.pad["shock"].pressed:
        st.update(base=e.beats, shock=0., polarity=1)
        st["charge"][:] = 1.
    else:
        st["shock"] += b
    r = st["shock"]
    n = e.beats-st["base"]
    pair = s.drops>0 and s.drops%2==0
    flip = bool((n//8+s.drops)%2) ^ f.pad["swap"].active
    act = (n//32+s.drops)%4
    wide = min(1.,max(0.,(11-r)/3))
    go = max(wide,s.drive)
    st["pulse"] = 0. if e.kick or r==0 else st["pulse"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["polarity"] *= -1
    st["energy"] += (e.rumble-st["energy"])*(1-np.exp(-b/.17))
    low = st["energy"]
    build = .22+.78*min(1.,max(0.,s.togo/8))
    i = st["face"]
    d = st["from_left"] if not flip else st["from_right"]
    branch = (st["x"]*(-1 if flip else 1)+st["y"])>0
    dist = np.minimum(d,2-d)
    # Ribs squeeze in from both poles then ease back, the second stroke a
    # little shallower. Once a heart is beating the contractions turn pink.
    k = st["pulse"]
    lag = f.knob["delay"]
    late = np.where(branch,0.,lag) if n//16%2 else 0.
    phase = k-late
    pinch = .87-.66*np.exp(-np.maximum(phase,0)*3.8)
    if act in (2,3):
        pinch = 1-pinch
    beat = (np.abs(dist-pinch)<(.094+.055*low)*f.knob["pressure"])*(phase>=0)*np.clip(1.26-phase,0,1)
    echo = (np.abs(dist-.17-.92*(phase-lag))<.068)*(phase>=lag)*np.clip(1.45-phase,0,1)
    heart = s.drops>0 and s.calm<5
    body = c["pulse"] if heart else c["gel"]
    face = (beat+.68*echo)[:,None]*body*(.23+.76*go)
    # Each snare is the second electrode firing back down one branch.
    # The bass separates the lobes and exposes a black centre.
    snap = st["snap"]
    path = d if st["polarity"]==1 else 2-d
    cut = np.abs(path-.18-2.45*snap)
    stripe = np.where(branch==bool(n%2),1.,.36)
    face += (stripe*(cut<.25)*(.24+.74*go))[:,None]*c["plate"]
    gap = np.abs(dist-(.46+.42*low))
    face += ((gap<.105)*(.16+.57*low)*go)[:,None]*(c["pulse"] if heart else c["gel"])
    # Leads snake away into the dark, one coil per bass accent. A descending
    # reflection at the far end gives the pulse depth without a second frame.
    j = st["leads"]
    u = st["depth"]
    winding = (1.55+.75*low)*u + st["leadside"]*(.28*st["t"]+.35*e.thump)
    coil = np.abs(winding-np.rint(winding))<.084+.065*low
    rgb[j] += c["gel"]*(coil*(.19+.51*go)*(.52+.48*low))[:,None]
    if go>.33:
        j = st["far"]
        image = np.abs(st["up"][j]-(.14+.72*low))
        rgb[j] += c["pulse"]*((image<.09)*go*.42)[:,None]
    if wide:
        # The initial shock bridges the two corners. Subsequent beats split
        # in two at the sternum, with a delayed reverse current on return.
        flight = r%2
        span = dist if not pair else np.where(branch,dist,1-dist)
        wave = np.abs(span-.92*np.sin(np.pi*flight/2))
        # Keep a moving trench of darkness between the two strokes.
        face[(wave>.14)&(wave<.245)] *= .035
        face += ((wave<.137)*wide)[:,None]*c["pulse"]
        face += (((wave>.25)&(wave<.33))*wide*.84)[:,None]*c["pulse"]
        face += ((wave<.07)*wide)[:,None]*c["arc"]
        if r<1.5:
            face += ((dist<.29+1.5*r)*max(0.,1-r/1.5))[:,None]*c["pulse"]
        j = st["leads"]
        spike = np.abs(u-(r%1))
        rgb[j] += ((spike<.18)*wide)[:,None]*c["pulse"]
    rgb[i] += face
    rgb *= build*s.light*(1-.26*h.shine)
    # A rounded metal shoe and an isolated conducting lip. The hot shoe
    # jumps on every new syllable and stays pressed through a held vowel.
    for k in (0,1):
        power = max(st["charge"][k],h.level*.83 if k==st["last"] else 0.)
        radius = .142+.16*power+.04*wide+.05*st["pitch"]
        off = (d if not k else 2-d)-radius
        edge = np.abs(off-.102)<.026
        rgb[i[(off>=0)&(off<.075)]] = 0
        pad = off<0
        tint = c["plate"] if (k==0)==(st["polarity"]>0) else c["gel"]
        shine = (.43+.36*go+.38*power)*s.hero_light
        metal = tint*(.57+power*.48)+c["arc"]*(.54*power)
        rgb[i[pad]] = metal*shine
        rgb[i[edge]] = (c["pulse"] if heart else c["plate"])*shine
        cross = pad & st["diag"]
        rgb[i[cross]] = c["arc"]*(.26+.74*power)*s.hero_light
    rgb *= min(1.,.22+3*f.energy)
