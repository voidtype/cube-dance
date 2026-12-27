"""Janet keeps her arms around the changeling. The singer pulls two rose
ribbons close around a thrashing eel, a clawed bear and a red-hot iron.
The iron hits the well, the steam lifts and she is holding a warm outline.
On the next plunge they turn together, then the embrace doubles."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "In My Arms", "artist": "Purple Disco Machine", "bpm": 120.0, "seconds": 372}
SWATCHES = {"rose": "#ff007a", "silk": "#ff91b6", "eel": "#1ce88f",
            "fur": "#f28c19", "iron": "#ff2306", "skin": "#ffab75",
            "well": "#3620de", "steam": "#d1e7ff"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Distances round the proscenium from top centre, clockwise.
    side = abs(x)>abs(y)
    loop = np.where(side,np.sign(x)*(2-y),np.where(y>0,x,4-x))
    face = np.flatnonzero((z>.75)&((abs(x)>.74)|(abs(y)>.74)))
    wing = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    rear = np.flatnonzero((z<-.75) & ~cube.corners)
    return dict(h=Hero("voice",275,905), score=Score(), x=x,y=y,z=z, loop=loop,
                face=face,wing=wing,rear=rear,posts=np.flatnonzero(cube.posts),
                grain=g.grain, lane=g.lane.astype(np.float32), start=0, count=0, time=0.,
                syllable=9.,kick=9.,snap=9., grip=0.,low=0.,twist=0.,swing=1, toss=1)


def paint(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",275,905),start=0,count=0,time=0.,syllable=9.,
                 kick=9.,snap=9.,grip=0.,low=0.,twist=0.,swing=1,toss=1)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,count=s.drops,twist=0.)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    v["time"] += dt
    t,age = v["time"],s.since
    plume = max(0.,min(1.,(9-age)/2))
    go = max(s.drive,plume)
    flip, duet = n//8%2,n//16%2
    act = (s.scene+v["count"])%3
    human = (s.storm>.61 and v["count"]>0 and s.togo>16) or age<10
    form = 2 if s.togo<16 else act
    if h.note:
        v["swing"] *= -1
    if e.snap:
        v["toss"] *= -1
    v["syllable"] = 0. if h.note else v["syllable"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    k,a = v["kick"],v["snap"]
    vowel = max(h.level,np.exp(-v["syllable"]/.42))
    v["grip"] += (vowel-v["grip"])*(1-np.exp(-dt/.21))
    v["low"] += (min(1.,1.4*e.rumble)-v["low"])*(1-np.exp(-dt/.12))
    grip,low = v["grip"],v["low"]
    # Their shared axis rocks with the voice. Each snare pulls one
    # elbow out, then both wrists spring back under tension.
    pulse = max(0.,1-k/.66)
    recoil = np.sin(np.pi*min(1.,a/.8))*go
    lean = (.36+.44*go)*np.sin(t*.48)+.38*v["swing"]*h.pitch+.5*recoil*v["toss"]
    if human and v["count"]==2:
        lean += (age%16)*.50
    elif human and v["count"]>=3:
        lean += 2*np.sin(t*.38)
    if plume and age<2:
        lean *= min(1.,age*.5)
    # Avoid winding back a full revolution at the seam.
    v["twist"] += ((lean-v["twist"]+4)%8-4)*(1-np.exp(-dt/.22))
    roll = v["twist"]
    j = v["face"]
    q = (v["loop"][j]-roll+4)%8-4
    d = abs(q)
    # The changeling, always visible in the opening between the hands.
    if human:
        # Head, a black neck and two broad shoulders. A second bowed
        # outline answers at the feet in the last chorus.
        dist = np.minimum(d,4-d) if v["count"]>=3 or duet else d
        head = dist<.39+.17*low
        shoulders = (dist>.69)&(dist<1.07+.26*low)
        paint(rgb,j,c["skin"],(head|shoulders)*(.61+.33*low))
        paint(rgb,j,c["silk"],(abs(dist-.35)<.065)*vowel)
    elif form==0:
        # Eel doubles back on itself. A green head and two separated
        # lengths of tail move at the rate of the low line.
        bend = (1.03+.38*go)*np.sin(t*(1.4 if duet else .89)+1.4*low)
        tail = (q-bend)*(-1 if flip else 1)
        scale = (abs(tail)<.33+.26*low)|((tail<-.59)&(tail>-1.13))|((tail<-1.32)&(tail>-1.55))
        paint(rgb,j,c["eel"],scale*(.62+.38*low))
        paint(rgb,j,c["steam"],(abs(tail-.2)<.085)*.88)
    elif form==1:
        paw = abs(d-(.55+.48*low+.25*recoil))
        paint(rgb,j,c["fur"],(paw<.52)*(.63+.37*low))
        paint(rgb,j,c["skin"],((paw<.075)|(abs(paw-.29)<.065))*(.33+.66*e.crack))
    else:
        # Iron bends down through the opening to enter the well.
        fall = max(0.,1-s.togo/12)
        bar = abs((q-4*fall+4)%8-4)
        paint(rgb,j,c["iron"],(bar<.77+.54*low)*.97)
        paint(rgb,j,c["fur"],(bar<.28+.37*pulse)*.75)
    # Well water. On the kick it parts from the centre at her feet
    # and spills round the two bottom corners. Clap strikes the upper
    # depth rails, with fine silver droplets on the offbeat.
    gap = abs(4-abs((v["loop"][j]+4)%8-4))
    wake = abs(gap-min(1.85,2.4*k))
    paint(rgb,j,c["well"],(wake<.34)*max(0.,1.38-1.32*k)*go)
    i = v["wing"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    back = (1-z)/2
    if flip:
        back = 1-back
    clap = abs(back-1.53*a-.11*x*v["toss"])
    spread = abs(back-1.22*k)
    paint(rgb,i,c["well"],(y<0)*(spread<.15+.095*low)*go)
    paint(rgb,i,c["silk"],(y>0)*(clap<.16)*go*np.where(x*v["toss"]>0,1.,.57))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,4*e.air)*max(0.,1-5*abs(phase-.49))
    paint(rgb,i,c["steam"],(abs(np.sin(z*10))<.47)*hat*(y>0))
    # The reflection is slow and inverted. At the plunge it opens
    # into a well of blue with a torn, steaming lip.
    i = v["rear"]
    wave = abs((v["loop"][i]+roll+4)%8-4)
    wet = (abs(wave-2)<.14+.31*low)*go
    paint(rgb,i,c["well"],wet*.48*(duet or plume))
    if plume:
        i = v["posts"]
        up = .5+.5*v["y"][i]
        drift = up-.24*v["lane"][i]-.62*age
        steam = (drift-np.floor(drift))<(.47 if age<2 else .3)
        paint(rgb,i,c["steam"],steam*(v["grain"][i]>.39)*plume*.88)
        paint(rgb,i,c["well"],(up<.52)*plume*.71)
        paint(rgb,j,c["steam"],(abs(gap-2.1*min(1.,age))<.71)*max(0.,1.3-age))
    rgb *= s.light*(.24+.76*max(0.,min(1.,s.togo/8)))
    # Two arms slide in from opposite shoulders. Pale fingertips close
    # on every syllable, trailing a band of dark rose behind each wrist.
    open_at = 1.35-.79*grip+.29*recoil
    reach = 2.06+.12*go+.17*low
    if duet:
        d = 4-d
    offset = np.sign(q)*v["swing"]*(.11+.16*h.pitch)
    wrist = d-open_at-offset
    arm = (wrist>0)&(d<reach)
    elbow = (abs(d-1.74)<.13)&(wrist>.52)
    arm &= ~elbow
    rgb[j[elbow]] *= .04
    if v["count"]>=3 and human:
        arm |= (d>2.72)&(d<3.14+.20*grip)
    rgb[j[arm]] *= .07
    if plume:
        w = (v["y"][j]*.5-.81*age-.17*v["lane"][j])%1.
        paint(rgb,j,c["steam"],(w<.19)*plume*arm*(v["grain"][j]>.33))
    strength = s.hero_light*(.65+.26*grip+.16*go)
    paint(rgb,j,c["rose"],arm*strength)
    fingers = (wrist>0)&(wrist<.16+.29*vowel)
    paint(rgb,j,c["silk"],fingers*strength*(.54+.69*vowel))
    paint(rgb,j,c["silk"],(abs(wrist-.60)<.055)*arm*strength)
    rgb *= min(1.,.11+3.4*f.energy)
