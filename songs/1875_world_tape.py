"""Save the World on cassette. The voice writes one latitude at a time between
blue and yellow loading bars. The tape sticks halfway, then catches on the drop.
Red and cyan leader flies off the reels and the whole map unfolds across the
front. Bass rolls the continents under the singing read head. A second run
after the quiet passage dubs the map upside down onto the other reel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Save The World (Futurebound Vs. Metrik Remix)", "artist":"Swedish House Mafia",
        "bpm":174.0, "seconds":265}
SWATCHES = {"load":"#1743ff", "sync":"#ffcd04", "sea":"#006bfa", "land":"#43ef38",
            "leader":"#ff1925", "head":"#5bffff", "ice":"#deffff"}
KNOBS = {"reels":Knob(1.,.25,2.3), "slices":Knob(1.,.55,1.65)}
PADS = {"eject":Pad("fire","leader"), "rewind":Pad("hold","sync")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(z>.79)
    # A square projection of the rim of the earth. Give the inner rods
    # a different latitude so the shoreline cuts diagonally across them.
    a,b = x[front],y[front]
    r = np.maximum(abs(a),abs(b))
    den = np.hypot(a,b)
    u,v = a*r/den,b*r/den
    w = np.sqrt(np.maximum(.015,1-u*u-v*v))
    post = np.flatnonzero(cube.posts)
    side = np.flatnonzero(cube.rails & (abs(z)<.79))
    rails = np.flatnonzero(cube.rails & (abs(z)>.79))
    return dict(score=Score(),voice=Hero("voice",315,835),x=x,y=y,z=z,front=front,
                u=u,v=v,w=w,post=post,side=side,rails=rails,
                reels=np.flatnonzero(cube.corners),lace=cube.diagonals,
                **reset())


def reset():
    return dict(t=0.,roll=0.,feed=0.,spool=0.,note=9.,word=0,pitch=.5,
                kick=9.,snap=9.,release=99.,take=0,base=0,weight=0.,armed=False)


def ink(rgb,i,tone,power):
    j = np.flatnonzero(power>.012)
    rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(**reset(),voice=Hero("voice",315,835))
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["note"] += b
    if h.note or (h.on and st["note"]>.29 and abs(h.pitch-st["pitch"])>.17):
        st.update(pitch=h.pitch,word=st["word"]+1,note=0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["weight"] += (e.rumble-st["weight"])*(1-np.exp(-b/.14))
    # The drums also come back outside marked choruses.
    st["release"] += b
    if s.calm>12 and st["release"]>32:
        st["armed"] = True
    if s.drop or (st["armed"] and s.drive>.78 and e.kick and s.togo>16):
        st.update(release=0.,take=st["take"]+1,base=e.beats,armed=False,roll=0.)
    if f.pad["eject"].pressed:
        st["release"] = 0.
    age,t = st["release"],st["t"]
    n = e.beats-st["base"]
    split,swap,act = n//8%2,n//16%2,n//32%4
    dub = st["take"]>1
    catch = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,catch)
    running = bool(catch or ((st["take"] or s.opened>40) and go>.42 and s.togo>12))
    low,k,snap = st["weight"],st["kick"],st["snap"]
    voice = max(h.level,np.exp(-st["note"]/.42))
    way = -1 if f.pad["rewind"].held ^ f.reverse else 1
    wind = way*f.knob["reels"]*(not f.freeze)
    stall = s.togo<8
    st["feed"] += b*wind*(.17+.54*go+.31*low)*(0 if stall else 1)
    st["spool"] += b*wind*(.08+.34*low+.67*e.thump+.23*catch)
    st["roll"] += b*wind*(.13+.45*low+.68*e.thump)*(1 if act<2 else -1)
    # Four reel hubs. A kick takes up the slack in opposite corners.
    i = st["reels"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    pair = (x*y>0)==bool((n//2+swap)%2)
    spokes = st["lace"][i]^pair
    ink(rgb,i,c["sync" if not running else "sea"],spokes*(z>0)*(pair|bool(catch))*(.54+.40*low))
    ink(rgb,i,c["leader"],(~spokes)*pair*(.04+.68*e.thump)*go*(z<0)*bool(catch))
    # Longitudinal leader, slapped toward the audience on the backbeat.
    i = st["side"]
    u = st["z"][i]
    cross = st["x"][i]*st["y"][i]>0
    head = 1.-abs(1.65-2.55*snap)
    d = abs(u-head) if not swap else abs(u-np.where(cross,head,-head))
    ink(rgb,i,c["head"],(d<.26)*max(0.,1.-snap*.72)*(.18+.68*go))
    tooth = np.cos(10*u+st["spool"]*4*np.sign(st["x"][i]))>.55
    ink(rgb,i,c["leader" if running else "load"],tooth*(d>.29)*(cross==bool(split))*(.29+.51*low)*go)
    if catch:
        ink(rgb,i,c["leader"],(abs(u-.48*np.cos(age*2.1))<.39)*catch)
    # The loading signal runs on the back after the tape engages.
    i = st["post"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    shift = st["feed"]+.07*e.air*np.sin(21*t)
    bar = y*(1.7+.45*split)-shift*np.where((x>0)&bool(swap),-1.,1.)
    bar -= np.floor(bar)
    weight = np.where(z>0,0. if running else .91,(x*way>0)*(.35*go if running else .08))
    ink(rgb,i,c["load"],(bar<.28)*weight)
    ink(rgb,i,c["sync"],(bar>.44)*(bar<.57)*weight*(.56+.44*e.thump))
    # Two halves of each packet spring apart with the kick.
    i = st["rails"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    radius = min(.83,k*1.16)
    d = abs(abs(x)-(radius if not split else .83-radius))
    ink(rgb,i,c["sync" if not running else "leader"],(d<.26)*(y<0)*(z>0)*max(0.,1.22-k)*(.35+.65*go))
    cells = np.floor((x+.81)*8)
    slot = abs(x*8-np.rint(x*8))<.36
    count = 7 if stall else (st["word"]%8+1 if not running else 3+int(8*low))
    ink(rgb,i,c["land"],slot*(cells<count)*(y>0)*np.where(z>0,.49*(not running),.07+.20*catch))
    # The front is an atlas in motion. Tilt its axis, turn under a fixed
    # lamp, then sample coastlines in the tilted coordinates.
    i = st["front"]
    a,v,w = st["u"],st["v"],st["w"]
    tilt = (.34,.96,-.65,1.45)[act]+.24*np.sin(.29*t)
    u = a*np.cos(tilt)+v*np.sin(tilt)
    lat = v*np.cos(tilt)-a*np.sin(tilt)
    if dub:
        lat = np.where(a>0,-lat,lat)
    angle = st["roll"]
    lon = u*np.cos(angle)+w*np.sin(angle)
    deep = w*np.cos(angle)-u*np.sin(angle)
    coast = np.sin(5*lon+3*lat)+.7*np.cos(8*lat-2*deep)+.4*np.sin(12*deep+9*lon)
    rim = np.cos((lat*5.6-st["feed"]*.25)*np.pi)
    if running:
        show = (rim> .51-.39*low-.32*catch)
        if age<2:
            show = (lat<age-.03)&(rim>-.4)
        power = (.69+.28*low+.15*catch)*show
        ink(rgb,i,c["sea"],power*(coast<.19))
        ink(rgb,i,c["land"],power*(coast>=.19))
        if catch:
            gap = abs(abs(lat)-(.15+.67*abs(np.sin(age*1.3))))
            ink(rgb,i,c["head"],(gap<.115)*catch*.83)
    else:
        cut = -.04 if stall else -.84+min(.85,st["word"]*.042)
        ink(rgb,i,c["sea"],(v<cut)*(rim>.51)*(coast<.19)*.46)
        ink(rgb,i,c["land"],(v<cut)*(rim>.51)*(coast>=.19)*.58)
    rgb *= s.light*max(.12,min(1.,s.togo/9))*(1-.23*voice)
    # The read head jumps on each syllable, leaving a clean black guard band.
    y = st["y"][i]
    at = (.24+.53*st["pitch"])*(1 if st["word"]%2 else -1)
    if split or dub:
        at = at*np.sign(a)
    dist = abs(y-at)
    width = (.096+.114*voice)*f.knob["slices"]
    rgb[i[dist<width+.065]] *= .12
    ink(rgb,i,c["head"],(dist<width)*(.52+.5*voice)*s.hero_light)
    ink(rgb,i,c["ice"],(dist<width*.4)*voice*s.hero_light*.75)
    rgb *= min(1.,.23+3.9*f.energy)
