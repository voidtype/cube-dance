"""Daybreak. A knocker-up patrols the front pavement with a candle and a pea
shooter. Each lead note sends a white pea upstairs. First tap rattles the
blind, second tap wakes the room. The bass lifts the blinds in uneven steps.
At the drop the sun beats her to it, bursting the dark panes open in brass.
Next time it rises from both ends and finally splinters into racing sunbeams."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Daybreak", "artist": "OVERWERK", "bpm": 127.0, "seconds": 381}
SWATCHES = {"slate":"#3235ad", "glass":"#174aff", "yolk":"#ff9200",
            "brass":"#ff5403", "flame":"#ffe27e", "pea":"#f5ffff"}
KNOBS = {"blinds": Knob(1.,.45,1.42), "stride": Knob(1.,.25,2.)}
PADS = {"pfft": Pad("fire","pea"), "sleep": Pad("hold","slate")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(cube.rails & (y>0))
    outside = np.maximum(abs(x),abs(z))>.93
    # Five rows of paired sashes on each tenement. Each has its own blind.
    up = np.clip((y[post]+.8)/1.6,0,.9999)
    street = (x[post]>0).astype(int)+2*(z[post]<0)
    room = street*5+(up*5).astype(int)
    routes = []
    for sign in (-1,1):
        # Continues around the lower elbow, up the post and onto the roof.
        bottom = (z>0)&(~side)&cube.rails&(y<0)
        wall = (cube.posts|cube.corners)&(x*sign>0)&(z>0)
        roof = (z>0)&(~side)&cube.rails&(y>0)
        path = np.flatnonzero(bottom|wall|roof)
        d = np.where(bottom,sign*x,np.where(roof,4-sign*x,2+y))
        routes.append((path,d[path]))
    return dict(score=Score(),hero=Hero("lead",300,635),post=post,floor=floor,top=top,
                x=x,y=y,z=z,side=side,corn=np.flatnonzero(cube.corners & (z>0)),
                grain=cube.rng.random(cube.n).astype(np.float32),routes=routes,
                room=room, pane=(up*5)%1, out=outside[post], up=up,
                taps=np.zeros(20), awake=np.zeros(20), shake=np.zeros(20),
                shots=[],feet=0.,walk=0.,day=0.,base=0, dawn=0, count=0,
                k=9., clap=9., note=9.,pitch=.5, foot=1, clock=0.)


def light(rgb,i,col,a):
    take = np.flatnonzero(a>.01)
    rgb[i[take]] += col*a[take,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",300,635),shots=[],day=0.,base=0,dawn=0,count=0,
                  k=9.,clap=9.,note=9.,feet=0.,walk=0.,clock=0.)
        for key in ("awake","taps","shake"):
            st[key].fill(0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    st["clock"] += dt
    st["k"] += dt
    st["clap"] += dt
    st["note"] += dt
    if s.drop:
        st.update(base=e.beats,dawn=s.drops,day=1.,k=0.)
        if f.track and f.track.phrases and f.track.elapsed is not None:
            ps=f.track.phrases
            st["dawn"]=max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                              for j,p in enumerate(ps) if p.time<=f.track.elapsed+.16*s.span))
        st["shake"][:] = 1.-.7*st["awake"]
        st["awake"][:] = 1.
    dawn = st["dawn"]
    n = e.beats-st["base"]
    act = (s.scene+dawn)%4
    flare = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,flare)
    dusk = f.pad["sleep"].held
    target = max(flare, s.storm if dawn and s.calm<5 else 0.)*(not dusk)
    st["day"] += (target-st["day"])*(1-np.exp(-dt/1.6))
    day = st["day"]
    if e.kick or s.drop:
        st["foot"] *= -1
        st["k"] = 0.
    if e.snap:
        st["clap"] = 0.
    k,slap = st["k"],st["clap"]
    st["walk"] += dt*f.knob["stride"]*(.19+.19*go+.22*e.thump)
    street = .69*np.sin(st["walk"])
    st["feet"] += (street-st["feet"])*(1-np.exp(-dt/.27))
    lamp = st["feet"]
    bass = min(1.,.67*e.rumble+.54*f.audio.bass)
    # A repeated pitch goes back to the same pane. If already awake, knock
    # next door. Peas take longer to reach the higher floors.
    st["shake"] *= np.exp(-dt/.54)
    st["awake"] *= np.exp(-dt/(.42 if dusk else 12.+14*day))
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.165 and st["note"]>.2) or f.pad["pfft"].pressed or s.drop:
        st.update(note=0.,pitch=h.pitch,count=st["count"]+1)
        hand = int(lamp>0)
        if n//8%2:
            hand = st["count"]%2
        row = min(4,int(h.pitch*5))
        if st["awake"][5*hand+row]>.52:
            row = (row+2+st["count"]%3)%5
        dest = 3.95 if s.drop else 1.36+.32*row
        start = lamp*(2*hand-1)
        st["shots"] = st["shots"][-4:]+[[hand,5*hand+row,start,dest,0.,False]]
    for shot in st["shots"]:
        hand,room,start,dest,age,landed = shot
        age += dt/(.26+.12*(dest-start))
        shot[4]=age
        if age>=1 and not landed:
            shot[5] = True
            st["shake"][room] = 1.
            st["taps"][room] += 1
            if st["taps"][room]>=2 or day>.48:
                st["awake"][room] = 1.
                st["taps"][room]=0
                st["awake"][room+10]=.76
    st["shots"] = [shot for shot in st["shots"] if shot[4]<1.45]
    # Windows open bottom-up to the bass. Each snare kicks a bank of blinds
    # down the opposite way. In the last chorus they open out from the centre.
    i,r,u = st["post"],st["room"],st["pane"]
    face = st["z"][i]>0
    front = np.where(face,1.,.31*((r+n//8)%3==0)).astype(np.float32)
    up = st["up"]
    bank = (r//5)%2
    wake = np.maximum(st["awake"][r],day*(.52+.48*flare))
    knock = st["shake"][r]
    wave = np.abs(up+bank*.17-1.43*k)
    ripple = (wave<.135)*(k<1.)*go
    shutters = abs(1-up-.15*(1-bank)-1.32*slap)
    row = (r%5)
    phase = .6*st["clock"]+row*1.57+bank*np.pi
    width = (.22+.14*np.sin(phase)+.15*go+.19*bass+.12*day)*f.knob["blinds"]
    window = abs(u-.5)*2 if dawn>=3 or act==2 else np.where(bank==n//8%2,u,1-u)
    open_ = (window<width)&(u>.09)&(u<.91)
    sash = (u>.43)&(u<.53)
    lit = open_ & (~sash | st["out"])
    light(rgb,i,c["slate"],lit*front*(wake<.31)*(.81+.28*go))
    light(rgb,i,c["glass"],lit*front*(wake<.31)*(.28+.58*ripple))
    light(rgb,i,c["yolk"],lit*front*(wake>.31)*wake*(.85+.34*go))
    light(rgb,i,c["brass"],(shutters<.084)*(slap<.9)*front*go*.88)
    light(rgb,i,c["brass"],ripple*front*(.53+.4*bass))
    light(rgb,i,c["flame"],(abs(u-.5)<.24)*knock*front*.67)
    # Her boots, the long tube, then the shock of the heel travelling
    # backwards into the side streets. The candle keeps walking in the break.
    i = st["floor"]
    x,z = st["x"][i],st["z"][i]
    side = st["side"][i]
    curb = ~side & (z>0)
    foot = lamp+st["foot"]*.15
    gap = abs(x-foot)
    light(rgb,i,c["slate"],curb*(abs(x-lamp)<.35)*.72)
    light(rgb,i,c["glass"],curb*(abs(gap-1.52*k)<.2)*(k<1)*go*.8)
    light(rgb,i,c["brass"],side*(abs(z-.82+2.18*k)<.25)*(k<.86)*go)
    light(rgb,i,c["yolk"],curb*(abs(x-lamp)<.154)*.95)
    light(rgb,i,c["flame"],curb*(abs(x-lamp)<.066)*(1.+h.level))
    # Daybreak travels across the lintel, splits into two solar discs on
    # the return and breaks into flat moving bands along the roof beams.
    i = st["top"]
    x,z,side = st["x"][i],st["z"][i],st["side"][i]
    u = np.where(side,z,x)
    near = ~side & (z>0)
    t = st["clock"]
    axis = abs(x)*2-.8 if dawn==2 else x
    sun = abs(axis-.64*np.sin(s.since*np.pi/(4 if dawn>=3 else 8)))
    brass = np.abs(np.sin((3.7+1.5*(dawn>=3))*u+st["walk"]*2.8+.62*bass+2.3*side))
    bars = (brass<.47+.17*flare) & (side|(z>0))
    light(rgb,i,c["slate"],near*(brass<.59)*(1-day)*(.46+.34*e.air))
    light(rgb,i,c["brass"],bars*day*.93)
    light(rgb,i,c["yolk"],near*(sun<.33+.19*flare)*day*1.19)
    light(rgb,i,c["flame"],near*(sun<.145)*day*1.12)
    i = st["corn"]
    high = st["y"][i]>0
    steps = (st["x"][i]>0)==(st["foot"]>0)
    light(rgb,i,c["slate"],~high*steps*(.34+.59*e.thump)*go)
    light(rgb,i,c["yolk"],high*(f.cube.diagonals[i]|steps)*(.19+.74*day+.24*e.air))
    light(rgb,i,c["flame"],(st["grain"][i]>.47)*flare*e.crack)
    wind = np.clip(s.togo/9,0,1)
    rgb *= (.18+.82*wind)*s.light*(.81+.19*flare)
    for hand,room,start,dest,age,landed in st["shots"]:
        i,d = st["routes"][hand]
        along = min(1.,age)
        gap = start+(dest-start)*(1.42*along-.42*along**2)-d
        strength = min(1.,(1.45-age)*2.3)*s.hero_light
        # An unlit band in front makes the white projectile legible in daylight.
        rgb[i[(gap>-.23)&(gap<.25)]] *= .08
        light(rgb,i,c["brass"],(gap>.10)*(gap<.29)*strength*.62)
        light(rgb,i,c["pea"],(abs(gap)<.081)*strength*1.6)
    rgb *= min(1.,.15+3.5*f.energy)
