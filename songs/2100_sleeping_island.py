"""A camp on what looks like a little island at dawn. A gold tongue of
fire sings on one shoulder while the other breathes and the tide comes in.
The island wakes. Its whole back heaves the camp overhead and broken sheets
of water run down both sides. Later dives roll it right over onto the other flank."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Island, Pt. I (Dawn)", "artist": "Pendulum", "bpm": 126.0, "seconds": 320}
SWATCHES = {"slate":"#1634a1","surf":"#229eff","foam":"#a6eeff","peach":"#ff8060",
            "fire":"#ff4103","gold":"#ffdc68","shell":"#4497af"}
KNOBS = {"tide":Knob(1,.4,1.5), "flame":Knob(1,.45,1.9)}
PADS = {"breach":Pad("fire","foam"), "other flank":Pad("toggle","fire")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.79)
    a,b = x[i],y[i]
    # Two continuous coasts, from the middle of the sea to the zenith.
    shore = np.where(abs(a)>abs(b),2+b,np.where(b>0,4-abs(a),abs(a)))
    lane = np.zeros(cube.n,np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    sea = np.flatnonzero((z<=.79) & (y<-.79))
    far = np.flatnonzero((z<0) & cube.posts)
    sky = np.flatnonzero((z<=.79) & (y>.79))
    return dict(hero=Hero("lead",360,925), score=Score(), front=i, coast=shore, side=np.sign(a),
                lane=lane[i], sea=sea, wave=2*z[sea]+x[sea], far=far, y=y[far],
                sky=sky, ray=x[sky]+.73*z[sky], grain=cube.rng.random(len(i)).astype(np.float32),
                age=99., time=0.,  kick=9., snap=9., breath=0., low=0., start=0,
                note=9., pitch=.5, turn=0)


def paint(rgb, i, col, level):
    j = np.flatnonzero(level>.012)
    rgb[i[j]] += col*level[j,None]


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",360,925),age=99.,kick=9.,snap=9.,note=9.,start=0,
                  low=0.,time=0.,turn=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    for key in ("age","kick","snap","note","time"):
        st[key] += dt
    if s.drop or f.pad["breach"].pressed:
        st.update(age=0.,start=e.beats,turn=st["turn"]+1)
        if s.drop and f.track and f.track.phrase:
            st["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if e.kick or s.drop:
        st["kick"] = 0.
    if e.snap:
        st["snap"] = 0.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.16 and st["note"]>.26):
        st.update(note=0.,pitch=h.pitch)
    age, t, kick, snap = st["age"], st["time"], st["kick"], st["snap"]
    n = e.beats-st["start"]
    act, answer, flip = n//32%3, n//8%2, n//16%2
    launch = max(0.,min(1.,(11-age)/3))
    drive = max(s.drive,launch)
    sea = f.knob["tide"]
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-dt/.17))
    low = st["low"]
    st["breath"] += dt*(.43+drive*(.6+.48*low))
    late = st["turn"]>1
    strength = max(.24*drive,min(1.,s.storm*drive),launch)
    # A lazy breathing mound, then an accelerating breach and a heavy fall.
    centre = 1.35+.13*np.sin(st["breath"])+.52*low+.15*drive
    rock = (.10+.31*drive)*np.sin(st["breath"]*.66)
    if st["turn"] and age>=8:
        centre += strength*(.46+.46*np.cos(st["breath"]*(.5 if act==1 else .91)))
        rock += strength*.39*np.sin(st["breath"]*(1.3 if act==2 else .56))
    if age<8:
        a = age if not late else age%4
        rise = 1-(1-min(1.,a/(1.55 if late else 2.1)))**2
        fall = min(1.,max(0.,(a-(2.5 if late else 5.3))/(1.5 if late else 2.7)))
        centre = 1.42+2.14*rise*(1-fall**2)
        rock = (.35 if late else .21)*np.sin(age*1.57)
    side = st["side"]
    top = np.clip(centre+rock*side+.18*e.thump*drive,1.13,3.61)
    u, lane, i = st["coast"],st["lane"],st["front"]
    under = top-u
    # Water below the animal. Each kick breaks in two and runs up the banks.
    water = (.49+.42*low+.14*np.sin(5*u-.82*t+side)+.22*e.thump)*sea
    swell = np.clip((water-u)*13,0,1)
    paint(rgb,i,c["slate"],swell*(.47+.36*drive))
    foam = abs(u-water)<.06+.057*drive
    paint(rgb,i,c["surf"],foam*(.51+.45*low))
    if kick<1.1:
        k = abs(u-2.28*kick-.12)
        paint(rgb,i,c["surf"],np.clip((.35-k)*8,0,1)*(.3+.7*drive)*(1-.68*kick))
        paint(rgb,i,c["foam"],(k<.087)*(.32+.59*drive)*(1-.68*kick))
    # Barnacles pick out the curved ridge. Leave black between the shells.
    tooth = abs(4.1*under-np.rint(4.1*under))
    scales = (tooth<.115+.077*low) & (under>0) & (under<.42+.68*strength) & (u>water)
    paint(rgb,i,c["shell"],scales*(.4+.49*drive+.28*e.air))
    paint(rgb,i,c["peach"],(abs(under)<.095+.12*low)*(.48+.49*low))
    # Water streams off the raised back. Delayed falls on individual strips.
    flow = age if age<8 else st["breath"]
    drops = (under*(1.17+.37*lane)-flow*(1.25+.24*lane)+lane)%1
    rain = (under>.15) & (under<2.83) & (u>water)
    paint(rgb,i,c["surf"],rain*np.clip((.52-drops)*4,0,1)*strength)
    paint(rgb,i,c["foam"],rain*(drops<.105)*strength)
    # Backwash and the peach band along the sky. A snare flings spray off the crest.
    r,v = st["sea"],st["wave"]
    phase = np.sin(v*(2.1+flip*.7)-t*2.8+1.65*low)
    paint(rgb,r,c["slate"],(phase>.27)*(.51+.47*drive))
    paint(rgb,r,c["surf"],(phase>.74)*(.26+.65*e.thump)*drive)
    r,v = st["far"],st["y"]
    paint(rgb,r,c["surf"],(abs(v+.72-1.28*low)<.13+.08*launch)*(.24+.38*drive))
    r,v = st["sky"],st["ray"]
    horizon = abs(v-1.14*np.sin(.33*t))
    paint(rgb,r,c["peach"],(horizon<.24+.40*strength)*(.32+.3*drive+.29*launch))
    if snap<1.1:
        spray = abs(under+.06+snap*1.84-.24*lane)
        paint(rgb,i,c["foam"],(spray<.33)*(.38+.52*st["grain"])*(.52+.48*drive)*(1-.7*snap))
        paint(rgb,r,c["foam"],(abs(abs(v)-1.77*snap)<.35)*drive*(1-.72*snap))
    # A strip of light on the eastern horizon, visible through the mist.
    dawn = abs(u-3.78+.12*np.sin(.5*t))
    paint(rgb,i,c["peach"],(dawn<.19)*(side==(1 if answer else -1))*(.33+.38*e.air))
    rgb *= s.light
    # The campfire rides the back. Every new lead note flings its white
    # core clear of the flame, with a short tail of embers underneath.
    hand = -1 if (st["turn"]%2 ^ f.pad["other flank"].active) else 1
    if late and age<8 and age>=4:
        hand *= -1
    if age>=8 and flip and act==2:
        hand *= -1
    flame = max(h.level,np.exp(-st["note"]/.46))
    length = (.28+.45*flame+.16*st["pitch"])*f.knob["flame"]
    pos = -under+.14
    rag = 1+.19*np.sin(12*t+lane*11)+.13*np.sin(21*t+lane*7)
    light = (side==hand)*s.hero_light
    # Keep the fire saturated even when a wave passes behind the camp.
    hearth = (side==hand) & (pos>-.24) & (pos<length*rag+.08)
    rgb[i[hearth]] *= .035
    paint(rgb,i,c["fire"],light*(pos>-.17)*(pos<length*rag)*1.24)
    core = abs(pos-.11-.19*flame)
    paint(rgb,i,c["gold"],light*(core<.055+.052*flame)*(.38+.42*flame))
    if st["note"]<1.15:
        ember = abs(pos-.26-st["note"]*(.84+.46*st["pitch"]))
        paint(rgb,i,c["gold"],light*(ember<.073)*(1-.65*st["note"]))
    # Its moving reflection ripples along the front rail, towards the camp.
    reflection = abs(u-.42-.14*np.sin(t*2.4))
    paint(rgb,i,c["peach"],(side==hand)*(reflection<.12+.24*flame)*(lane<.75)*.75*s.hero_light)
    rgb *= min(1.,.21+3.3*f.energy)*(.24+.76*min(1.,s.togo/8))
