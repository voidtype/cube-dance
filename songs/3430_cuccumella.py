"""We No Speak Americano. A tin cuccumella on a dancing blue gas ring.
The horns send bubbles up the pot and the clap lets steam out of the pinhole.
A half-turn throws the brass spout overhead. Each honk drops one espresso
with a cap of crema into a little china cup. Next round, pour left-handed,
then serve both cups together before putting the pot back on the flame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"We No Speak Americano","artist":"Yolanda Be Cool, DCup","bpm":125.0,"seconds":177}
SWATCHES = {"gas":"#1649ff","tin":"#9db3bb","brass":"#ff9708","steam":"#fff1cf",
            "roast":"#ad2404","crema":"#ffbd51"}
KNOBS = {"burner":Knob(1.,.25,1.6),"pour":Knob(1.,.55,1.85)}
PADS = {"flip":Pad("fire","brass"),"double":Pad("hold","crema")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Perimeter in half-edges, zero under the pot. Project each rod
    # separately so the handle can be hollow even at the corners.
    face = np.flatnonzero((z>.73)&(cube.posts|cube.corners|(abs(x)<=.771)))
    a,b = x[face],y[face]
    scale = np.maximum(abs(a),abs(b))
    u,v = a/scale,b/scale
    dial = np.where(abs(u)>abs(v),np.where(u>0,2+v,6-v),np.where(v>0,4-u,u))
    hot = np.flatnonzero(cube.rails & (y<0))
    lid = np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(),horn=Hero("lead",389,770),x=x,y=y,z=z,
                face=face,dial=dial.astype('f'),outer=scale>.92,lace=cube.diagonals[face],
                hot=hot,lid=lid,rail=np.where(abs(x)<abs(z),x,z).astype('f'),
                posts=np.flatnonzero(cube.posts),clock=0.,age=9.,pulse=9.,steam=9.,
                pitch=.35,notes=[],turn=0.,start=0.,goal=0.,flick=9.,hand=1,
                count=0,last=0,order=0,foam=np.zeros(2),low=0.,served=0)


def paint(rgb,i,col,v):
    j = np.flatnonzero(v>.008)
    rgb[i[j]] += col*v[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(horn=Hero("lead",389,770),clock=0.,age=9.,pulse=9.,steam=9.,notes=[],
                  turn=0.,start=0.,goal=0.,flick=9.,hand=1,count=0,last=0,
                  order=0,foam=np.zeros(2),low=0.,served=0)
    h = st["horn"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    t = st["clock"]
    st["pulse"] = 0. if e.kick or s.drop else st["pulse"]+b
    st["steam"] = 0. if e.snap else st["steam"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.13))
    low = st["low"]
    if s.drop:
        st["order"] += 1
        if f.track and f.track.phrase:
            st["order"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time))
        st.update(last=e.beats,served=0,notes=[])
    n = e.beats-st["last"]
    block = n//8%2
    # Return it to the heat for eight beats between orders. In the long
    # opening chorus the first little serving gives way to a full boil.
    want = s.drops and s.togo>8 and (s.since<11 or (s.storm>.57 and n%32<24))
    st["flick"] += b
    refill = e.beat and n%32==0 and n>0 and want
    if s.drop or refill or f.pad["flip"].pressed or (not want and st["goal"] and st["flick"]>3):
        invert = not st["goal"] if f.pad["flip"].pressed else bool(want or s.drop)
        st.update(start=st["turn"],goal=4. if invert else 0.,flick=0.)
        if invert:
            st["hand"] = 1 if (st["order"]+s.scene)%2 else -1
    q = min(1.,st["flick"]/.94)
    st["turn"] = st["start"]+(st["goal"]-st["start"])*(q*q*(3-2*q)+.135*np.sin(np.pi*q))
    pouring = st["turn"]>2
    hand = st["hand"]
    double = f.pad["double"].held or (st["order"]>=3 and pouring and not block)
    blast = min(1.,max(0.,(10-s.since)/2))
    drive = max(blast,s.drive)
    # Keep the flame on the ground when the pot turns. Three concentric
    # jets go outwards on a kick, the bass pulls them back under the pot.
    i = st["hot"]
    u,z = st["rail"][i],st["z"][i]
    k = st["pulse"]
    gap = abs(u)-.62*min(1.,k*1.95)+.16*low
    ripple = np.cos(u*23+t*2.6+np.sign(z)*1.2)>.18
    gas = ((abs(gap)<.146+.08*e.thump) | (ripple&(abs(u)<.16+.41*low)))
    glow = (.43+.43*drive+.22*e.thump)*f.knob["burner"]*np.where(z>.7,1.,.34)
    paint(rgb,i,c["gas"],gas*glow)
    paint(rgb,i,c["tin"],(abs(gap)<.071)*glow*e.thump*.58)
    # Steam jets along the lid, scattering into short dashes at the clap.
    i = st["lid"]
    u = st["rail"][i]
    a = st["steam"]
    puff = abs(u*hand*(1-2*block)+.68-min(1.5,1.65*a))
    curl = np.sin(u*18+2.2*t+st["x"][i]*5)>.04
    paint(rgb,i,c["steam"],(puff<.32)*curl*max(0.,.66-a*.76)*(.45+.52*drive))
    if s.togo<16:
        hiss = (abs(u-.49*hand+.09*np.sin(t*3))<.12)&curl
        paint(rgb,i,c["steam"],hiss*.77)
    # A continuous rigid half-turn in the front plane. The brass spout and
    # the two brass rivets holding the C handle are part of the same body.
    i = st["face"]
    dial = st["dial"]*hand-st["turn"]+.047*np.sin(6*t)*low
    d = dial-8*np.floor((dial+4)/8)
    body = abs(d)
    trim = st["outer"] & ~st["lace"]
    band = (abs(body-2)<.09+.12*low)|(abs(body-3.26)<.083)
    shoulder = (body<.86)&(body>.52)&trim
    handle = (d< -1.32)&(d> -2.68)&trim & (st['outer']) & (abs(st['x'][i])+abs(st['z'][i])>1.86)
    rivet = abs(abs(d+2)-.62)<.092
    nozzle = abs(d-1.12)
    spout = (nozzle<.37)&(trim|(d<1.16))
    gleam = (.19+.18*drive+.22*blast+.22*(q<1))
    paint(rgb,i,c["tin"],(band|shoulder|handle)*gleam)
    paint(rgb,i,c["brass"],(spout|rivet)*(.57+.28*drive))
    paint(rgb,i,c["steam"],(nozzle<.085)*(.42+.39*h.level))
    if q<1:
        paint(rgb,i,c["brass"],(abs(body-2.86)<.32)*(1-q)*.69)
    # Cup rims stay still. A landing sends the surface up the sides.
    st["foam"] *= np.exp(-b/.53)
    x,y = st["x"][i],st["y"][i]
    if pouring:
        cup = (y<-.74)&((x*hand<-.75)|((x*hand>.75)&double))
        rim = cup & ~st["lace"]
        paint(rgb,i,c["steam"],rim*(.42+.25*blast))
        paint(rgb,i,c["roast"],cup*st["lace"]*(.53+.35*low))
    # The liquid is level in a stationary pot and tilted in the air.
    i = st["posts"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    front = z>0
    surface = -.55+.36*low+.11*np.sin(2.5*t+2*x)+.4*(1-q)*x*hand
    if pouring:
        surface = .62-.26*low+.22*x*np.sin(t*1.22)
    wet = (y<surface)&(y>surface-.15-.19*low-.15*blast)
    weight = np.where(front,1.,.11+.21*blast)*(.31+.33*drive+.23*blast)
    paint(rgb,i,c["roast" if pouring else "gas"],wet*weight)
    paint(rgb,i,c["crema" if pouring else "tin"],(abs(y-surface)<.053)*weight)
    rgb *= s.light*(.28+.72*max(0.,min(1.,s.togo/8)))
    # Each detected honk is a separate drop, with a short, bright cap.
    st["age"] += b
    if h.note or (h.on and st["age"]>.18 and abs(st["pitch"]-h.pitch)>.14):
        st.update(age=0.,pitch=h.pitch,count=st["count"]+1)
        side = -hand if pouring else 1-2*(st["count"]%2)
        st["notes"].append([0.,side,pouring,h.pitch,double])
        st["notes"] = st["notes"][-5:]
    for note in st["notes"]:
        old,side,down,pitch,both = note
        age = old+b*f.knob["pour"]*(1.18+.39*pitch)
        note[0] = age
        if down and old<1<=age:
            st["foam"][int(side>0)] = 1.
            if both:
                st["foam"][:] = 1.
            st["served"] += 1
        if age>1.18:
            continue
        pos = .77-1.54*age**1.65 if down else -.74+1.58*age
        dy = (y-pos)*(-1 if down else 1)
        on = ((x*side>0)|both)*np.where(front,1.,.08*drive)
        cap = (abs(dy)<.074+.055*pitch)
        tail = (dy<-.06)&(dy>-.28)
        cut = i[(abs(dy)<.20)&(on>.5)]
        rgb[cut] *= .08
        paint(rgb,i,c["roast" if down else "gas"],tail*on*s.hero_light)
        paint(rgb,i,c["crema" if down else "steam"],cap*on*s.hero_light)
    kickback = st["foam"][(x>0).astype(int)]
    paint(rgb,i,c["crema"],(y<-.76+(.34+.08*(st['served']%4))*kickback)*kickback*front*s.hero_light)
    i = st["face"]
    lip = abs(d-(1.12 if pouring else -2.62))
    paint(rgb,i,c["steam"],(lip<.145)*max(np.exp(-st["age"]/.27),h.level*.73)*s.hero_light)
    rgb *= min(1.,.22+3.4*f.energy)*(.83+.15*blast)
