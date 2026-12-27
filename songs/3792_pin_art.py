"""Feels Like. Press a hand into a pin board. Five round gold dents with uneven spacing
follow the high line around the front. The kick knocks the stems forward and the clap
kicks the pins sideways out of register. In the break only the impression remains.
The sub shoves the whole hand through on the first drop, a second hand pushes back
on the next and the final print rebounds in ripples from the heel to the fingertips."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feels Like", "artist": "Taiki Nulight", "bpm": 128.0, "seconds": 333}
SWATCHES = {"brass":"#ff9405", "cap":"#fff0ab", "oil":"#0048cb", "steel":"#00bbe9"}
KNOBS = {"pressure": Knob(1, .4, 1.45), "spring": Knob(1, .45, 1.8)}
PADS = {"palm": Pad("fire","brass"), "negative": Pad("toggle","steel")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    face = np.abs(z) > .77
    i = np.flatnonzero(face & ((z>0) | ((z<-.93) & cube.corners)))
    u,v = x[i],y[i]
    # Project every strip onto the same square. A handprint can bend round a corner.
    m = np.maximum(abs(u), abs(v))
    u,v = u/m,v/m
    arc = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))
    j = np.flatnonzero(~face)
    return dict(hero=Hero("lead",295,710), score=Score(), sub=Hero("bass",45,180),
                face=i, arc=arc, back=z[i]<0, layer=abs(z[i])> .92, sign=np.where(abs(z[i])>.92,1,-1).astype(np.float32),
                stem=j, along=z[j], upper=y[j]>0, right=x[j]>0,
                t=0., centre=1., target=1., pitch=.4, note=9., k=9., clap=9., punch=99.,
                first=0, flip=1, bounce=0., side=1, low=0., last=np.zeros((cube.n,3),np.float32))


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st["last"].fill(0.)
        st.update(hero=Hero("lead",295,710),sub=Hero("bass",45,180),k=9.,clap=9.,
                  punch=99.,note=9.,first=0,bounce=0.,low=0.)
    h,b = st["hero"],st["sub"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    st["t"] += dt
    t = st["t"]
    if s.drop:
        st.update(first=e.beats,target=1.,centre=1.,side=1)
    beat = e.beats-st["first"]
    act = (s.scene+max(0,s.drops-1))%4
    swap, twin = (beat//8)%2, (beat//16)%2
    st["punch"] = 0. if s.drop or f.pad["palm"].pressed else st["punch"]+dt
    p = st["punch"]
    wide = min(1.,max(0.,(10-p)/2))
    go = max(s.drive,wide)
    st["k"] = 0. if e.kick or s.drop else st["k"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["flip"] *= -1
    k,a = st["k"], st["clap"]
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.21 and st["note"]>.28):
        st["side"] *= -1
        # Thumb on the leading edge. The palm goes to a different height for each pitch.
        target = (1. if st["side"]>0 else 5.) + (h.pitch-.5)*2.75
        if act==1 or swap:
            target = 3.+st["side"]*2.*(.86-h.pitch)
        st.update(note=0.,pitch=h.pitch,target=target)
    if b.note:
        st["bounce"] = 1.
    st["bounce"] *= np.exp(-dt/.33)
    st["low"] += (max(b.level,e.rumble)-st["low"])*(1-np.exp(-dt/.12))
    low = st["low"]
    spring = f.knob["spring"]
    pressure = f.knob["pressure"]
    st["centre"] += ((st["target"]-st["centre"]+4)%8-4)*(1-np.exp(-dt*spring/.14))
    centre = st["centre"] + (.55 if go<.35 else .18)*np.sin(t*.78)
    hit = max(np.exp(-st["note"]/.53),h.level)
    bow = .42*np.exp(-a/.43)*np.sin(8*a)*st["flip"]
    # Four long pins. A bright brass shoulder bounces on the end of each shaft.
    j,z = st["stem"],st["along"]
    opp = st["upper"] ^ st["right"] if act in (1,3) else st["upper"]
    lag = np.where(opp==bool(swap),.0,.22)
    u = np.clip((k-lag)*spring,0,1.2)
    thrust = np.sin(np.minimum(1.,u*1.05)*np.pi)**.7
    front = -.56+.40*low+(.48+.55*go)*thrust+.17*st["bounce"]
    if wide and p<1.8:
        front = .60-1.25*np.exp(-p*3.4)*np.cos(p*6+lag)
    if act==1:
        front = np.where(opp,-front,front)
    d = front-z
    shaft = (d>.10)&(d<.27+.24*low*pressure)
    rgb[j] += shaft[:,None]*c["oil"]*(.22+.6*go)
    rgb[j] += (abs(d)<.08+.06*wide)[:,None]*c["brass"]*(.33+.67*go)
    rgb[j] += (abs(d)<.055)[:,None]*c["cap"]*thrust[:,None]*go
    # A pin bed with two ranks. Push one down and the other pops out.
    i,r,back = st["face"],st["arc"],st["back"]
    layer = st["layer"]
    negate = f.pad["negative"].active
    spacing = (3., 2.5, 2., 3.5)[act]
    roll = .16*t if act==2 else .36*np.sin(t*np.pi/4)
    impact = np.exp(-k/.45)
    pull = .24*st["bounce"]+.30*low+.42*impact
    coord = r * spacing + roll + st['sign']*(pull+bow)
    slot = abs(coord-np.rint(coord))
    reach = abs((r-centre+4)%8-4)
    if twin or wide:
        reach = np.minimum(reach,4-reach)
    contact = reach < (1.45+.65*go+1.3*wide)
    force = .19+.49*go+.22*low
    bed = (slot<(.087+.030*low+.035*wide)*pressure) & (contact | ((go>.4) & ~back & layer))
    rear = np.where(back,.33*go,1.).astype(np.float32)
    dark,bright = (c["brass"],c["oil"]) if negate else (c["oil"],c["brass"])
    ink = (bed*rear*force*(.48+.52*contact))[:,None]*dark
    # The clap dislodges a pair of bands, then the hats glint on exposed tips.
    slip = abs(reach-2.65*min(1.,a*1.8))
    ink += ((slip<.23)*np.exp(-a/.58)*rear*(.3+.8*go))[:,None]*c["steel"]
    air = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    ink += ((slot<.062)*layer*air*rear)[:,None]*c["cap"]
    if wide:
        # A diagonal impression, opposing prints, then a ripple through all the ranks.
        wave = r if s.drops==1 else np.abs(r-4) if s.drops==2 else reach*2
        ridges = np.cos(np.pi*(wave*.75-p*(.5+.25*swap)+back))
        ink += ((ridges>.46)*wide*rear*(.72+.25*impact))[:,None]*c["steel"]
    fade = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.24*hit)
    ink *= fade
    rgb[j] *= fade
    # Five finger pads, one broad thumb and four smaller, each with a black recess.
    dist = (r-centre+4)%8-4
    if twin or wide:
        dist = (dist+2)%4-2
    spread = .77+.11*hit+.12*low+.035*wide
    q = dist*st["side"]/spread
    finger = np.minimum(abs(q+1.24)*.65,abs(q-np.clip(np.rint(q/.59),-1,2)*.59))
    rad = (.106+.032*hit+.029*wide)*pressure
    top = (finger<rad)&~back
    ink[(finger<rad+.075)&~back] = 0
    ink += (top*(.68+.42*hit)*s.hero_light)[:,None]*bright
    ink += (top*(finger<rad*.48)*hit*s.hero_light)[:,None]*c["cap"]
    rgb[i] = ink
    # Smooth changes of total light as the fingers cross the dense corner lacing.
    level = float(rgb.sum())/rgb.size
    if f.discontinuity or s.drop:
        st["avg"] = level
    st["avg"] = level + (st.get("avg", level)-level)*np.exp(-dt/.55)
    rgb *= min(1.,f.energy*4)*min(1.22,max(.60,(st["avg"]+.01)/(level+.01)))
    st['last'] += (rgb-st['last'])*(1-np.exp(-dt/.067))
    rgb[:] = st['last']
