"""Two islands, a day apart. A white meridian touches the roof and waterline
between plum evening and lemon morning. Notes put wind in an apricot sail,
but the boat always turns back. In the break its reflection drifts loose.
The first drop springs the line and sends dawn pouring west in the wake.
On the second crossing its reflection overtakes it and on the third the
two boats trade skies every time they meet."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Tomorrow's Another Day", "artist": "Netsky", "bpm": 175.0, "seconds": 341}
SWATCHES = {"plum":"#8122cf", "lilac":"#d08aff", "lemon":"#ffef38",
            "apricot":"#ff4805", "thread":"#fff9eb"}
KNOBS = {"swell":Knob(1.,.3,1.6), "sail":Knob(1.,.55,1.8)}
PADS = {"cross":Pad("fire","apricot"), "yesterday":Pad("hold","plum")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    near = np.flatnonzero((z>.78)&(abs(y)>.75))
    posts = np.flatnonzero(cube.posts)
    sea = np.flatnonzero((y<-.78)&(abs(x)>.77))
    sky = np.flatnonzero((y>.78)&(abs(x)>.77))
    return dict(hero=Hero("lead",365,990), score=Score(), x=x,y=y,z=z,
                near=near,posts=posts,sky=sky,sea=sea,
                top=np.flatnonzero(cube.rails&(y>0)&(z>.78)),
                hull=np.flatnonzero(cube.rails&(y<0)&(z>.78)),
                phase=0., clock=0., note=9., pitch=.5, wind=0., bow=-.65, direction=1.,
                crossing=99., ringing=99., kick=9., snap=9., sunrise=0., east=1,
                start=0, voyage=0, bass=0., ripple=0., calls=[])


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",365,990), phase=0.,clock=0.,note=9.,wind=0.,bow=-.65,
                  crossing=99.,ringing=99.,kick=9.,snap=9.,sunrise=0.,start=0,
                  voyage=0, bass=0.,ripple=0.,calls=[])
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    t = st["clock"]
    if s.drop:
        st.update(start=e.beats,voyage=s.drops)
        if f.track and f.track.phrase:
            st["voyage"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.13)
    if s.drop or f.pad["cross"].pressed:
        st.update(crossing=0.,ringing=0.,phase=0.,bow=-.05,direction=1.,wind=1.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["east"] *= -1
    st["note"] += b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.16 and st["note"]>.36):
        st.update(note=0.,pitch=h.pitch,wind=1.)
        st["calls"] = st["calls"][-2:]+[[st["bow"],0.,h.pitch]]
    st["wind"] *= np.exp(-b/.69)
    gust = max(st["wind"],h.level)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.24))
    bass = st["bass"]
    v = st["voyage"]
    age = st["crossing"]
    n = e.beats-st["start"]
    heel, tack = n//8%2, n//16%2
    act = (s.scene+v)%3
    first = max(0.,min(1.,(12-age)/4))
    go = max(first,s.drive,.52*e.drive)
    sailing = age<12 or (v and s.storm>.56 and s.calm<6)
    # Before a crossing, the boat approaches the thread in ever shorter tacks.
    pace = (1/8 if tack else 1/12) if sailing else 1/19
    st["phase"] += b*(pace*(.81+.35*go)+.067*st["wind"])
    if sailing:
        want = .68*np.sin(TAU*st["phase"])
    else:
        want = -.42+.31*np.sin(TAU*st["phase"])+.08*gust
        if s.togo<8:
            want *= max(.06,s.togo/8)
    old = st["bow"]
    st["bow"] += (want-old)*(1-np.exp(-b/.18))
    bow = st["bow"]
    if abs(bow-old)>.003:
        st["direction"] = np.sign(bow-old)
    if old*bow<0 and st["ringing"]>.7:
        st["ringing"] = 0.
    ring = st["ringing"]
    line = .31*np.sin(8.6*ring)*np.exp(-ring/1.53)
    st["ringing"] += b
    st["crossing"] += b
    st["ripple"] += b*(.11+.19*bass)
    # Warm light runs back along the wake. The far island receives it last.
    day = max(first,float(sailing)*(.46+.36*np.cos(TAU*st["phase"])))
    st["sunrise"] += (day-st["sunrise"])*(1-np.exp(-b/.64))
    front = st["sunrise"]
    k,snap = st["kick"],st["snap"]
    i = st["posts"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    high = .37*np.sin(.48*t+x*(.6+heel)+z*.83)*f.knob["swell"]
    if act==2:
        high += .22*x*np.cos(.75*t)
    water = high-.11+.24*bass
    # The horizon is a band with an unlit notch between sky and reflection.
    d = y-water
    dawn = np.clip((front-.17*(1-z)+.03)*2.7+.34*d,0,1)
    if age>8 and v>=3 and sailing:
        dawn = np.clip(.5+1.9*bow+.41*y,0,1)
    light = np.where(x>0,1.,dawn)
    if f.pad["yesterday"].held:
        light = np.zeros_like(d)
    shore = np.clip((.215+.22*bass+.14*first-abs(d))*20,0,1)*(abs(d)>.048)
    weight = (.48+.30*go+.16*first)*np.where(z>0,1.,.14+.42*go)
    paint(rgb,i,c["plum"],shore*(1-light)*weight*1.18)
    paint(rgb,i,c["lemon"],shore*light*weight)
    # The kick heaves a second crest through the horizon, then it breaks.
    j = abs(y+.86-min(1.,1.22*k)*1.58-.15*x*st["east"])
    wave = np.clip((.23-j)*18,0,1)*max(0.,1.15-k)*go
    paint(rgb,i,c["lilac"] if not heel else c["apricot"],wave*np.where(z>0,.93,.46))
    paint(rgb,i,c["thread"],wave*(j<.044)*.67)
    # Snare spray comes from one shore and jumps across to the other.
    i = st["sky"]
    x,z = st["x"][i],st["z"][i]
    slash = np.abs(z-.90+min(1.,1.32*snap)*1.8)
    spray = (slash<.4)*np.where(x*st["east"]>0,1.,.32)*max(0.,1.25-snap)*go
    paint(rgb,i,c["lilac"] if st["east"]<0 else c["lemon"],spray)
    # A long note sails through the sky in expanding arcs above the boat.
    for call in st["calls"]:
        call[1] += b
        i = st["top"]
        dist = abs(st["x"][i]-call[0])-(.20+.52*call[1])
        arc = abs(dist)<.064+.06*call[2]
        paint(rgb,i,c["thread"] if call[2]>.58 else c["lilac"],arc*max(0.,1-call[1]/2)*.8)
    i = st["sea"]
    x,z = st["x"][i],st["z"][i]
    tide = z*(1.45+.45*tack) + st["ripple"] + .28*x
    tide -= np.floor(tide)
    ridges = (tide<.22+.14*bass)*(.27+.44*go+.19*e.air)
    paint(rgb,i,c["plum"],ridges*(x<0)*(1-front))
    paint(rgb,i,c["lemon"],ridges*np.where(x>0,1.,front))
    if age<4:
        # The date changes along a diagonal, then in both directions.
        delay = (.9-st["x"])*.57 + (1-st["z"])*.27 + (1+st["y"])*.36
        lag = age-delay
        if v==2:
            lag = age-(2.5-delay)
        elif v>=3:
            lag = age-(1-abs(st["x"]))*1.1-(1-st["z"])*.43-(1+st["y"])*.24
        edge = np.clip(1.3-abs(lag-.25)*2.9,0,1)
        rgb += (edge*.87)[:,None]*c["lemon"]
    rgb *= s.light*(.14+.86*np.clip(s.togo/8,0,1))*(1-.21*gust)
    # The same sail is visible upside down in the water. On the second
    # voyage it breaks free, leaving two bows on opposite sides.
    for sky in (False,True):
        i = st["top"] if sky else st["hull"]
        other = sky and sailing and (v>=2 or act==0 and age>9)
        place = -bow if other else bow
        gap = (place-st["x"][i])*st["direction"]*(-1 if other else 1)
        span = (.22+.14*gust+.09*st["pitch"])*f.knob["sail"]
        if sky:
            span *= .53+.43*gust
        body = (gap>-.076)&(gap<span)
        tip = (gap>-.105)&(gap<-.045+.018*gust)
        power = (.38+.62*gust if sky else .95)*s.hero_light
        rgb[i[(gap>-.14)&(gap<span+.04)]] *= .04
        paint(rgb,i,c["apricot"],body*power)
        paint(rgb,i,c["thread"],tip*power)
        foam = np.clip(1-(gap-span)/.48,0,1)*(gap>span+.04)
        paint(rgb,i,c["lilac"],foam*go*power*.65)
    i = st["near"]
    meridian = abs(st["x"][i]-st["y"][i]*line)
    width = .043+.042*np.exp(-ring)
    rgb[i[meridian<width+.04]] *= .04
    paint(rgb,i,c["thread"],(meridian<width)*s.hero_light)
    rgb *= min(1.,.16+3.8*f.energy)
