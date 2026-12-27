"""The ghost light from Love Has Gone, now in an empty red theatre.
Each vocal cut swings the filament and casts a green shadow. A delayed
print of the same silhouette steps out on the other wing. The sub pulls
the velvet apart, the kick stamps the boards and the snare sheds dust.
On the drop the bulb splits and falls in two directions. The dancers
jump between their last few poses. On later drops the film runs back
into the lamp, or the two ghosts cross and exchange their shadows."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Love Has Gone - Dub Phizix Remix", "artist": "Netsky", "bpm": 173.0, "seconds": 293}
SWATCHES = {"velvet": "#bf0014", "footlights": "#ff3219", "ghost": "#90ff16",
            "dust": "#e1ff9a", "bulb": "#fff1ad"}
KNOBS = {"delay": Knob(.75, .25, 2), "swing": Knob(1., 0., 1.7)}
PADS = {"split": Pad("fire","bulb"), "rewind": Pad("hold","ghost")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Measure the two wings in edge lengths from the bulb, over the
    # shoulders, down the curtains and along the boards to the reflection.
    side = np.abs(y)<np.abs(x)
    d = np.where(side,1-y*.5,np.where(y>0,.5*abs(x),2-.5*abs(x)))
    mask = (z>.74) | (cube.rails & (abs(z)<abs(x)))
    i = np.flatnonzero(mask)
    j = np.flatnonzero((y<-.76) & (z>-.65))
    return dict(score=Score(), hero=Hero("voice",315,1260), frame=i, floor=j,
                d=d[i].astype(np.float32), sign=np.sign(x[i]), deep=(1-z[i])*.5,
                weight=np.where(z[i]>.72,1.,.47).astype(np.float32),
                grain=g.grain[i], wing=abs(x[i])>.76,
                r=np.hypot(x[j], .68*(1-z[j])), foot=x[j],
                reel=np.array([.84,-1.22,.73,-1.51]), echoes=[],
                now=0., age=9., late=10., pose=.84, echo=-1.22, end=1, turn=0,
                low=0., swing=0., kick=8., slap=8., start=0, drop=0, split=99.,
                index=0, step=0, dancer=.84, heel=-1)


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",315,1260), echoes=[], age=9., late=10., pose=.84,
                  echo=-1.22, low=0., swing=0., kick=8., slap=8., start=0, drop=0,
                  split=99., index=0, step=0, now=0., dancer=.84)
        st["reel"][:] = [.84,-1.22,.73,-1.51]
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["now"] += b
    if s.drop:
        st.update(start=e.beats, drop=s.drops, step=0)
        if f.track and f.track.phrase:
            st["drop"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2))
    st["split"] = 0. if s.drop or f.pad["split"].pressed else st["split"]+b
    t = st["split"]
    n, take = e.beats-st["start"], st["drop"]
    back = take%3==2 or f.pad["rewind"].held
    cut = (n//8)%2
    cross = (n//16+take)%2
    burst = max(0., min(1.,(11-t)/3))
    go = max(s.drive,burst)
    dance = (take and s.storm>.55 and s.calm<4) or burst or f.pad["rewind"].held
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.18))
    bass = st["low"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap or s.drop else st["slap"]+b
    if e.kick:
        st["heel"] *= -1
    k,a = st["kick"],st["slap"]
    # Sample and remember the last four vocal gestures. There is a real
    # delay between a syllable and its echo, even in a run of short notes.
    st["age"] += b
    st["late"] += b
    if h.note:
        st["end"] *= -1
        st["age"] = 0.
        st["pose"] = st["end"]*(.46+1.06*h.pitch)
        st["index"] = (st["index"]+1)%4
        st["reel"][st["index"]] = st["pose"]
        st["echoes"].append((st["now"],-st["pose"]))
    while st["echoes"] and st["now"]-st["echoes"][0][0]>=f.knob["delay"]:
        st["echo"] = st["echoes"].pop(0)[1]
        st["late"] = 0.
    if e.kick or (e.snap and cut) or s.drop:
        st["step"] += -1 if back else 1
        st["dancer"] = st["reel"][(st["index"]+st["step"])%4]
    lead = max(.85*h.level,np.exp(-st["age"]/.52))
    after = np.exp(-st["late"]/1.08)
    st["swing"] += (st["end"]*.18*lead-st["swing"])*(1-np.exp(-b/.26))
    swing = st["swing"]*f.knob["swing"]
    i = st["frame"]
    d, side, depth, weight = st["d"],st["sign"],st["deep"],st["weight"]
    bearing = side*d
    # The bass line lifts the velvet from the stage floor in heavy folds.
    # When the break comes back, one wing falls as the other is raised.
    hem = 1.5-(.42+.36*go)*bass
    tilt = side*.23*np.sin(st["now"]*.68) if cross else 0.
    curtain = d+tilt-.35*depth
    if dance and s.scene%2:
        curtain = np.where(side<0,2-curtain,curtain)
    seam = abs(curtain-hem)
    cloth = (curtain>hem) & (curtain<1.59) & st["wing"]
    folds = .68+.27*np.cos(29*curtain+6*bass)
    red = (cloth*folds*(.3+.57*go)+.57*(seam<.075))*weight
    # Clipped steps between the poses on the reel. Each has a dark core
    # and two unequal rims. The second ghost lags behind the voice.
    centre = st["pose"]
    if dance:
        centre = st["dancer"]*(1-.68*lead)+centre*.68*lead
        centre += (.17 if not cut else -.17)*np.sin(3.14*min(k,1.))
    ray = bearing-centre+.41*depth
    shadow = bearing-st["echo"]-.33*depth
    if cross and dance:
        shadow = bearing+centre+.18*np.cos(1.57*st["now"])-.28*depth
    width = .19+.076*lead+.063*bass
    first = (abs(ray)<width) & (abs(ray+.055)>.088)
    second = (abs(shadow)<.18+.11*after) & (abs(shadow-.03)>.071)
    red *= (abs(ray)>.15) & (abs(shadow)>.13)
    green = first*(.43+.57*lead+.16*go)*weight
    echo = second*(.15+.57*after+.16*go)*weight
    # Snare pulls a fly rope and shakes a cloud down the other wing.
    fall = d-.34-1.43*a*a-.31*depth-.18*side*st["heel"]
    dust = (abs(fall)<.26)*st["wing"]*(st["grain"]>.45)*go*weight
    hot = (abs(fall)<.075)*go*weight
    house = s.light*(.16+.84*max(0.,min(1.,s.togo/8)))
    for ch in range(3):
        rgb[i,ch] = house*(c["velvet"][ch]*red+c["dust"][ch]*(dust*.73+hot*.54)) + (
            c["ghost"][ch]*green+c["dust"][ch]*echo)*s.hero_light
    # A foot stamps, followed by the red reflection of its heel.
    j,r = st["floor"],st["r"]
    foot = abs(r-.13-1.64*k-.3*st["foot"]*st["heel"])
    ring = np.clip((.32-foot)*7,0,1)
    reflection = abs(st["foot"]+swing)<.26+.19*h.level
    rgb[j] += ((ring*(.27+.74*go)+reflection*(.22+.31*lead))*house)[:,None]*c["footlights"]
    # The filament breaks loose. Two hot pieces fall down the sides of
    # the proscenium, rebound off the boards and leave a green exposure.
    if t<11:
        u = min(1.,t/2.2)
        path = .12+1.79*u**1.45 if t<2.2 else 1.91-1.6*abs(np.sin((t-2.2)*1.08))
        if back:
            path = 2-path
        if take%3==0 or take>=5:
            path = np.where(side>0,path,2-path)
        dist = abs(d-path-.33*depth)
        print_ = np.clip((.29-dist)*11,0,1)*weight*burst
        rgb[i] += (print_*house)[:,None]*c["ghost"]
        rgb[i[dist<.105]] += c["bulb"]*burst*house*.86
    gap = abs(bearing-swing)
    lamp = (gap<.17+.052*lead) & (depth<.14)
    ix = i[lamp]
    filament = gap[lamp]<.053+.037*h.level
    rgb[ix] *= .21+.79*burst
    rgb[ix] += (s.hero_light*(1-.86*burst)*(.29+.23*lead+.61*filament))[:,None]*c["bulb"]
    rgb *= min(1.,.16+f.energy*3.55)
