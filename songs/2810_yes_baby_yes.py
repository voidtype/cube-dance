"""Ruled homework in blue ink. A teacher marks the beat with extravagant lime ticks,
first on the bottom corners and then up the margins. The voice underlines each yes.
One orange cross reconsiders and acquires a long green tail. On the chorus a tick
dives from the roof to the floor, runs the length of the desk and flies up the other
side. Later two pencils race each other and a whole stack of marked pages jumps."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yes Baby Yes", "artist": "Mo'Horizons", "bpm": 172.08, "seconds": 299}
SWATCHES = {"ink": "#2460ff", "paper": "#9fdaff", "tick": "#8aff00",
            "no": "#ff5807", "tip": "#efffb0"}


def path(cube, corners):
    # Use each corner once. The nib has to travel around the bend even though
    # both straight strips stop short of the joint.
    led, dist = [], []
    for j,(a,b) in enumerate(zip(corners,corners[1:])):
        i,d = cube.route(a,b)
        keep = ~cube.corners[i]
        led.append(i[keep])
        dist.append(d[keep]+j)
    for j,v in enumerate(corners):
        i = cube.corner[v]
        led.append(i)
        dist.append(np.full(len(i),j,np.float32))
    return np.concatenate(led),np.concatenate(dist)


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails & (y<0))
    k = np.flatnonzero(cube.rails & (y>0))
    d = np.where(np.abs(x)<np.abs(z),x,z)
    small = [(3,1,5),(7,5,1),(1,3,7),(5,7,3),(0,1,3),(4,5,7),(2,3,7),(6,7,3)]
    return dict(hero=Hero("voice",292,735),score=Score(),
                ticks=[path(cube,p) for p in small],
                giant=[path(cube,p) for p in ((3,1,5,7,6),(7,5,1,3,2))],
                rules=(i,y[i],z[i]>0,np.sign(x[i])),
                sheet=(j,d[j],z[j]>.85,z[j]<-.85),
                margin=(k,d[k],z[k]>.85,z[k]<-.85),
                wrong=cube.corner[7][cube.diagonals[cube.corner[7]]],
                strokes=[],note=9.,pulse=9.,count=0,word=0,wrong_age=99.,
                bass=0.,start=0,time=0.,verse=0)


def line(rgb,i,tone,a):
    k = np.flatnonzero(a>.012)
    if k.size:
        rgb[i[k]] += tone*a[k,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(strokes=[],note=9.,pulse=9.,count=0,wrong_age=99.,start=0,word=0,
                  hero=Hero("voice",292,735),bass=0.,verse=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    st["note"] += dt
    st["wrong_age"] += dt
    st["pulse"] = 0. if e.kick or s.drop else st["pulse"]+dt
    if s.drop:
        st.update(start=e.beats,strokes=[],count=0,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.18)
    n = e.beats-st["start"]
    block = n//8
    fan = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,fan)
    st["bass"] += (min(1.,e.rumble)-st["bass"])*(1-np.exp(-dt/.12))
    low = st["bass"]
    if h.note:
        st.update(note=0.,word=st["word"]+1)
    # The four margins scallop as the bass bends the page. On each kick
    # a fold springs up from the foot, then falls back through the ruling.
    i,y,front,side = st["rules"]
    k = st["pulse"]
    hop = (.39 if block%2 else .24)*max(0.,1-abs(k-.30)*2.8)*go
    tilt = (.10+.19*low)*np.sin(.46*st["time"])*side
    spacing = (3.05,2.45,3.65,2.45)[block//2%4]
    u = (y-hop+tilt)*spacing
    ruling = np.abs(u-np.rint(u))
    width = .048+.087*low+.04*fan
    line(rgb,i,c["ink"],(ruling<width)*np.where(front,.56+.21*go,.42*go*(side==(-1 if block%2 else 1))))
    fold = np.abs(y+.84-2.32*min(1.,k))
    line(rgb,i,c["paper"],(fold<.19)*max(0.,1-k)*go*front)
    # The kick turns up the two corners of the sheet, alternately.
    i,d,front,back = st["sheet"]
    side = 1 if block%2 else -1
    curl = np.abs(d*side-(.81-2.14*k))
    line(rgb,i,c["paper"],(curl<.26)*max(0.,1-k)*go*(front|(d*side>0))*(~back))
    line(rgb,i,c["ink"],(np.abs(d)<.19+.5*low)*go*(front|((~back)&(d>.47))))
    # Each syllable gets one decisive underline. Short, long, short.
    i,d,front,back = st["margin"]
    word = st["word"]%3
    start = (-.79,-.64,.12)[word]*side
    length = (.53,1.33,.65)[word]
    u = (d-start)*side
    cap = length*min(1.,.25+st["note"]*5)
    level = max(h.level,np.exp(-st["note"]/.7))
    line(rgb,i,c["no"],(u>0)*(u<cap)*front*(.34+.66*level))
    line(rgb,i,c["tip"],(np.abs(u-cap)<.105)*front*level)
    # The ruled lines continue over the folded edge as short dashes.
    dots = np.abs((d*3.1+low)%1-.5)<.16
    line(rgb,i,c["ink"],dots*(~front)*(~back)*(d>0)*(.22+.49*go))
    rgb *= (1-.21*level)*s.light
    # Every rimshot has its own bend and a direction. The short downstroke
    # takes a quarter beat. Leave a solid line until the pen has lifted.
    st["strokes"] = [(j,age+dt) for j,age in st["strokes"] if age<2.3]
    if e.snap:
        st["count"] += 1
        seq = ((0,1,0,5),(2,3,4,1),(4,5,6,7),(1,3,0,2))[(block+s.scene)%4]
        st["strokes"].append((seq[st["count"]%4],0.))
        if st["count"]%16==11 and not fan:
            st["wrong_age"] = 0.
    if st["wrong_age"]<1.4:
        rgb[st["wrong"]] += c["no"]*(1-.6*st["wrong_age"])
        if st["wrong_age"]>.42:
            i,u = st["ticks"][3]
            line(rgb,i,c["tick"],(u>.7)*(u<.85+1.5*(st["wrong_age"]-.42)))
    for j,age in st["strokes"][-4:]:
        i,u = st["ticks"][j]
        bounce = hop*.54 if fan or block%2 else 0.
        tip = .61+min(1.17,age*1.62)+bounce
        mark = (u>.57+bounce+max(0.,age-1)*.76)&(u<tip)
        weight = max(0.,1-age*.44)*(.45+.65*go)*(1-.47*fan)
        rgb[i[mark]] *= 1-.83*weight
        line(rgb,i,c["tick"],mark*weight)
        line(rgb,i,c["tip"],(np.abs(u-tip)<.071)*weight)
    # A four-edge signature, then its reply. The last chorus keeps
    # reversing the direction of the pen every other eight bars.
    v = st["verse"]
    if s.since<8 or (v and s.storm>.55 and s.since%32<4 and s.since>20):
        age = s.since%4
        flip = (v in (2,3)) ^ (s.since%8>=4)
        for j,(i,u) in enumerate(st["giant"]):
            if j!=int(flip) and v not in (2,4):
                continue
            delay = .47 if j!=int(flip) else 0.
            t = age-delay
            if t<0:
                continue
            tip = min(4.,.62+t*1.58)
            tail = max(0.,1.84*(t-1.52))
            mark = (u>=tail)&(u<=tip)
            rgb[i[mark]] *= .16
            line(rgb,i,c["tick"],mark*(.99-.36*(j!=int(flip))))
            line(rgb,i,c["tip"],(np.abs(u-tip)<.21)*min(1.,4-t))
    rgb *= s.hero_light*min(1.,.26+3*f.energy)*(.23+.77*min(1.,max(0.,s.togo/8)))
