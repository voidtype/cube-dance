"""Antidote. A violet bass trace goes down the face and a lime inverse
tries to catch it. Each bass attack cuts another tooth into the recording.
In quiet stretches two tuning marks turn slowly past one another. On the
drop the traces coincide, leaving a travelling band of absolute black with
two pale rims. The second null closes from both ends, the last splits in four.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Antidote - Tochner Remix", "artist":"Funkagenda, Mark Knight", "bpm":128.0, "seconds":464}
SWATCHES = {"signal":"#8e18ff", "inverse":"#94ff06", "rim":"#eaffbd", "under":"#4307db"}
KNOBS = {"delay":Knob(1.,.35,1.85), "null width":Knob(1.,.42,1.65)}
PADS = {"cancel":Pad("fire","rim"), "polarity":Pad("toggle","signal")}
SIZE = 256


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the two sides of the front from the centre of the crown
    # to the centre of the sill. A second pair is set back inside the box.
    i = np.flatnonzero((abs(z)>.78) & (np.maximum(abs(y),abs(x))>.74))
    u = np.where(abs(x)>abs(y),1.-.5*y,np.where(y>0,.5*abs(x),2.-.5*abs(x)))
    d = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(hero=Hero("bass",50,245),score=Score(),i=i,u=u[i], side=np.sign(x[i]),
                near=z[i]>0, far=z[i]<0, lane=(np.maximum(abs(x[i]),abs(y[i]))>.96),
                d=d,depth=z[d], roof=y[d]>0, kick=9., snap=9., attack=9., start=0,edition=0,
                clock=0., null=99., lag=0., index=0., flip=1., pitch=.4, jump=0, turn=0.,
                tape=np.zeros(SIZE,np.float32), edge=np.zeros(SIZE,np.float32))


def ink(rgb,i,c,v):
    j = np.flatnonzero(v>.015)
    rgb[i[j]] += c*v[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",50,245),kick=9.,snap=9.,attack=9.,start=0,
                  edition=0,null=99.,index=0.,lag=0.,jump=0)
        st["tape"].fill(0)
        st["edge"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    st["null"] += b
    if s.drop:
        st["start"] = e.beats
        st["edition"] = s.drops
        if f.track and f.track.phrase:
            st["edition"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if s.drop or f.pad["cancel"].pressed:
        st["null"] = 0.
    n = e.beats-st["start"]
    act = (s.scene+s.drops)%4
    split = n//8%2
    echo = n//16%2
    k = st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    sn = st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["flip"] *= -1
    st["attack"] += b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.21 and st["attack"]>.28):
        st.update(attack=0.,pitch=h.pitch,jump=st["jump"]+1)
    age = st["null"]
    surge = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,surge)
    hot = np.exp(-st["attack"]/.37)
    buzz = .52*h.level+.48*e.rumble
    # Record eight beats of envelope and attacks. Each sample is held
    # for the distance the strip moved while the sound was being heard.
    old = int(st["index"])
    st["index"] = (st["index"]+32*b)%SIZE
    head = int(st["index"])
    cells = (np.arange((head-old)%SIZE+1)+old)%SIZE
    st["tape"][cells] = buzz
    st["edge"][cells] = hot
    st["lag"] += (buzz-st["lag"])*(1-np.exp(-b/.19))
    if not f.freeze:
        st["turn"] += b*(.45+.65*go)*(-1 if f.reverse else 1)
    turn = st["turn"]
    violet, lime = c["signal"], c["inverse"]
    if f.pad["polarity"].active ^ (act==3):
        violet,lime = lime,violet
    # Kick pumps a plug in through the lower sockets. Claps split the upper
    # plug into two. Hats leave short notches along the vacant rails.
    d,z,top = st["d"],st["depth"],st["roof"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else st["clock"]%1
    hat = min(1.,e.air*3)*max(0.,1-abs(phase-.52)*4)
    plug = abs(z-(1.04-k*2.65)*(-1 if split else 1))
    crack = abs(abs(z)-sn*1.46)
    ink(rgb,d,violet,(plug<.46)*~top*(.25+.60*go))
    ink(rgb,d,lime,(crack<.225)*top*(.32+.52*go))
    ink(rgb,d,c["rim"],(abs(z*2.8-np.rint(z*2.8))<.085)*hat*.62)

    i,u,side = st["i"],st["u"],st["side"]
    near = st["near"]
    # Same signal, inverted and delayed on the right. Alternate phrases
    # read from the foot of the posts and fold in the middle.
    p = 2-u if act==2 else u
    if split:
        p = np.where(side<0,p,2-p)
    if act==3:
        p = abs(p-1)*1.55
    delay = f.knob["delay"]*(.42+.7*st["lag"])*(1-surge)
    address = p*(2.55 if echo else 1.82)+(side>0)*delay+st["far"]*.72
    read = (head-(address*32).astype(np.int32))%SIZE
    history = st["tape"][read]
    teeth = st["edge"][read]
    # The recording changes both the lengths and the phase of the teeth.
    wave = 1.37*address-.92*turn+.18*history
    wave += np.where(st["lane"],.074,-.074).astype(np.float32)
    offset = abs(wave-np.rint(wave))
    ridge = .048+.105*history+.089*teeth
    band = np.clip((ridge-offset)*32,0,1)
    # A bass event has a hard head on the post and spells out its own
    # opening behind it, the two calls moving apart during a long growl.
    tone = .43+1.09*st["pitch"]
    if st["jump"]%2:
        tone = 2.-tone
    anchor = tone+.24*np.sin(.86*turn)*side
    note = abs(u-anchor)
    weight = np.where(near,1.,.32*st["lane"]*echo*(1-surge))
    power = (.36+.64*go)*weight
    sign = side>0
    if echo:
        sign = sign ^ (u>1)
    # In a break only the fine trace and the two drifting tuning marks survive.
    calm = (1-go)*near
    drift = abs(u-1.-side*.77*np.sin(.51*turn))
    ink(rgb,i,lime,(drift<.105)*calm*.69)
    ink(rgb,i,violet,(abs(drift-.21)<.065)*calm*.78)
    # The negative print. Cut a real hole through both colours, with an
    # advancing edge on the right and a retreating edge on the left.
    inverse = surge>.01 or (s.drops and s.storm>.63 and act%2)
    if inverse:
        q = u if st["edition"]<=1 else abs(u-1)*2
        if st["edition"]>=3:
            q = abs(q-1)*2
        centre = 1.-.85*np.cos(age*np.pi*.49)
        dist = abs(q-centre)
        width = (.265+.19*buzz)*f.knob["null width"]
        band = (offset>ridge*(1-.65*surge))*(dist>width)
        sign = (q>centre) if surge else sign ^ (q<centre)
        if st["edition"]==3:
            sign = ~sign
        ink(rgb,i,c["rim"],(abs(dist-width)<.083)*near*s.hero_light)
    ink(rgb,i,violet,band*power*~sign*(.67+.32*history))
    ink(rgb,i,lime,band*power*sign*(.62+.32*history))
    # A clap shears the two halves of the trace sideways.
    shear = abs(u-1.-st["flip"]*side*(sn*1.75-.74))
    ink(rgb,i,c["under"],(shear<.154)*near*go*(sn<1)*(1-surge))
    rgb *= s.light*(.18+.82*min(1.,s.togo/8))
    live = (note<.092+.12*buzz)*near
    if inverse:
        live &= dist>width
    ink(rgb,i,c["rim"],live*(.18+.29*h.level+.76*hot)*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
