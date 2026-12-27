"""Hydraulic. A block of Chicago tenements comes up on four brass screws.
Each kick raises it one thread, the bass pumps oil into the feet and snares
let off steam along the roof. A high synth switches whole flats on and off.
Before the drop it hangs by a thread. The slab falls, splashes down, recoils
and shoots to the roof. Next the two sides buckle separately. On the last
drop a second block descends from above to crush the screws between them.
"""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Hydraulic", "artist": "Dimension", "bpm": 174.0, "seconds": 264}
SWATCHES = {"brass":"#ff9709", "oil":"#ed3404", "slate":"#5451bb",
            "lamp":"#fff2b4", "steam":"#b9aaff"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    j = np.flatnonzero(cube.posts)
    # Unroll each upright's four chords around the screw shaft.
    groove = ((abs(x[j])>.9)*.25 + (abs(z[j])>.9)*.5).astype(np.float32)
    rails = []
    for up in (-1,1):
        i = np.flatnonzero(cube.rails & (up*y>0))
        across = np.abs(x[i])<np.abs(z[i])
        d = np.where(across,x[i],z[i])/.77
        front = across & (z[i]>0)
        strength = np.where(front,1.,np.where(across,.08,.43)).astype(np.float32)
        flat = (d+1)*5
        rails.append((i,d,front,strength,flat.astype(int),abs(flat%1-.5)))
    k = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead",475,1120),score=Score(),rails=rails,
                posts=(j,y[j]/.77,np.sign(x[j]),np.sign(z[j]),groove),
                feet=(k,x[k],y[k],z[k],cube.diagonals[k]),step=0,lift=-.64,
                screw=0.,target=0.,piston=9.,vent=9.,lean=1,base=0,act=0,
                time=0.,note=9.,flat=4,pitch=.5,pressure=0.,notes=0)


def shine(rgb,i,tone,strength):
    q = np.flatnonzero(strength>.01)
    if q.size:
        rgb[i[q]] += tone*strength[q,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",475,1120),step=0,lift=-.64,screw=0.,target=0.,
                  piston=9.,vent=9.,lean=1,base=0,act=0,time=0.,note=9.,flat=4,
                  pitch=.5,pressure=0.,notes=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    t = st["time"]
    if s.drop:
        st.update(act=s.drops,base=e.beats,step=0)
        if f.track and f.track.phrase:
            st["act"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-st["base"]
    act = st["act"]
    st["piston"] += b
    st["vent"] += b
    st["note"] += b
    if e.kick or s.drop:
        st["step"] = (st["step"]+1)%24
        st["target"] += .41 if n//16%2 else .67
        st["piston"] = 0.
    if e.snap:
        st["vent"] = 0.
        st["lean"] *= -1
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.14 and st["note"]>.25):
        st["note"] = 0.
        st["notes"] += 1
        st["pitch"] = h.pitch
        st["flat"] = (int(7*h.pitch)+3*st["notes"])%10
    st["screw"] += (st["target"]-st["screw"])*(1-np.exp(-b/.16))
    st["pressure"] += (e.rumble-st["pressure"])*(1-np.exp(-b/.12))
    low = st["pressure"]
    k,v = st["piston"],st["vent"]
    fan = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,fan)
    hit = np.exp(-st["note"]/.53)
    storm = s.storm if act else 0.
    # Ratchet up for sixteen blows, let down over eight. Before the drop
    # all the nuts run to the tops of their screws, one at a time.
    goal = -.65+1.44*min(st["step"]/16,(24-st["step"])/8)
    if s.calm>5:
        goal = -.25+.26*np.sin(t*.37)
    if s.togo<16:
        goal = 1.-.06*s.togo
    st["lift"] += (goal-st["lift"])*(1-np.exp(-b/.19))
    j,y,x,z,groove = st["posts"]
    front = z>0
    level = st["lift"]+.11*x*st["lean"]+.088*np.sin(t*.91+z)
    slam = 0.
    if storm>.08:
        # Free fall, one short bounce on the oil cushion, then a long stroke.
        q = s.since%(8 if n//16%2==0 else 4)
        if act==2:
            q = np.maximum(0.,q-.52*(x>0))
        down = np.minimum(1.,q/.79)
        rebound = np.maximum(0.,1.-abs(q-1.14)/.35)
        rise = np.clip((q-1.48)/1.27,0,1)
        height = .94-1.92*down**2+.32*rebound+1.91*rise*(2-rise)
        slump = np.maximum(0.,q-2.75)
        height -= slump*(.21+.114*x*st["lean"])+.13*low
        level = (1-storm)*level+storm*(height+.10*x*e.crack)
        slam = max(0.,1-abs(s.since%8-.83)/.74)
    shade = np.where(front,1.,.31*(x*st["lean"]>0)).astype(np.float32)
    # The block has a heavy dark lintel, a row of lamps and a bare rim.
    dist = y-level
    if act>=3 and storm>.45:
        dist = np.where(abs(y+level)<abs(dist),y+level,dist)
    width = .18+.06*drive+.08*fan
    stone = np.clip((width-abs(dist))*24,0,1)
    shine(rgb,j,c["slate"],stone*shade*(.72+.25*e.thump))
    shine(rgb,j,c["steam"],(abs(dist+width-.018)<.049)*shade*.73)
    # Turning helical threads end exactly at the weight they support.
    screw = y*(3.6 if n//32%2 else 4.6)+groove-st["screw"]+x*.24
    screw -= np.floor(screw)
    bronze = (dist < -width)&(screw<.26+.13*low)
    shine(rgb,j,c["brass"],bronze*shade*(.53+.42*drive))
    ram = np.clip((.35-abs(y+1-2.6*k))*11,0,1)*(dist<0)
    shine(rgb,j,c["oil"],ram*drive*shade)
    # Foot valves fill from below. A shock opens the four crossed braces.
    i,cx,cy,cz,cross = st["feet"]
    foot = np.where(cz>0,1.,.085).astype(np.float32)
    fill = ((cy<-.99+.18*low)&(cy<0))*(.24+.69*low)
    shine(rgb,i,c["oil"],fill*foot*(.48+.52*drive))
    brace = cross & ((cy<0) | (cx*st["lean"]>0))
    shine(rgb,i,c["brass"],brace*foot*drive*(.15+.77*e.thump+.54*slam))
    roof = (cy>0)&(~cross)&(cx*st["lean"]>0)
    shine(rgb,i,c["slate"],roof*foot*(.10+.82*e.crack+.37*fan))
    # Lower manifold compresses on the kick. Steam blows sideways out
    # of one roof vent, then the other. A crash sends both jets at once.
    for top,(i,d,near,gain,flat,pane) in enumerate(st["rails"]):
        if top:
            jet = abs(d) if n//8%2 else d*st["lean"]
            gap = (2.6*v-.94)-jet
            plume = np.clip((.41-abs(gap))*7,0,1)*np.clip(1.35-v,0,1)
            shine(rgb,i,c["steam"],plume*gain*(.27+.70*drive))
            teeth = ((flat+n//8)%3==0)&(pane<.32)
            shine(rgb,i,c["slate"],teeth*gain*near*(.33+.5*drive))
        else:
            gap = abs(d)-min(1.,k*1.94)
            shine(rgb,i,c["oil"],(abs(gap)<.25)*gain*drive*max(0.,1.27-k))
            piston = abs(d)>.94-.46*low
            shine(rgb,i,c["brass"],piston*gain*near*(.29+.52*drive))
        if fan or slam:
            # Slender roof windows over a solid ruptured oil line.
            spray = (pane<.21) if top else ((abs(d)<.59)&(abs(d)>.15))
            spray &= near | (d*st["lean"]>0)
            shine(rgb,i,c["brass" if top else "oil"],spray*gain*(.66*fan+.46*slam))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.18*hit)
    # A note selects a lit apartment, with its reflection in the oil.
    for top,(i,d,near,gain,flat,pane) in enumerate(st["rails"]):
        address = st["flat"] if top else 9-st["flat"]
        rooms = ((flat-address)%5==0) if n//8%2 else (abs(flat-address)<=1)
        windows = rooms & (pane<.33) & near
        power = .36+.55*hit+.32*h.level if top else .28+.45*h.level
        shine(rgb,i,c["lamp"],windows*power*s.hero_light)
    lights = (abs(dist-.04)<.068)&front
    shine(rgb,j,c["lamp"],lights*(.55+.56*hit+.24*h.level)*s.hero_light)
    rgb *= min(1.,.08+3.8*f.energy)
