"""If We Ever. Each sung promise clicks a brass and a rose lock onto the bridge.
Their weight bends the rail and a single ivory key slips down into the river.
At the break the bridge parts in the middle. Locks pour over both ends and
spring apart in gold as they fall. The snare skips across their reflections.
The river remembers. At the second break the reflections climb out of it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "If We Ever", "artist": "High Contrast, Diane Charlemagne", "bpm": 173.0, "seconds": 307}
SWATCHES = {"rose": "#ff1553", "brass": "#ff820a", "gold": "#ffcf50",
            "key": "#fff2c5", "river": "#008986", "foam": "#35ffdf"}
KNOBS = {"weight": Knob(1., .2, 1.6), "current": Knob(1., .35, 1.9)}
PADS = {"throw key": Pad("fire", "key"), "upstream": Pad("toggle", "foam")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Unfold both halves of the bridge. Distance runs from the broken centre,
    # over the lip of the bridge, down its pier and back to midstream.
    cross = np.abs(x) < np.minimum(np.abs(y), np.abs(z))
    pier = cube.posts | (cube.corners & (np.abs(y)<np.abs(x)))
    path = np.where(pier, 2-y, np.where(y>0, np.abs(x), 4-np.abs(x)))
    ix = np.flatnonzero((cross | pier | cube.corners) & (z>0))
    bed = np.flatnonzero(cube.rails & (y<0) | cube.corners & (y<0) | cube.posts & (y<-.42))
    back = np.flatnonzero((z<0) & (pier | cube.corners))
    cable = np.flatnonzero(cube.rails & (y>0) & ~cross)
    return dict(score=Score(), hero=Hero("voice", 370, 1130), ix=ix, d=path[ix], side=np.sign(x[ix]),
                lane=(z[ix]-.9)*.73, bed=bed, wave=(1-z[bed])+np.abs(x[bed])+.42*(1+y[bed]),
                heel=np.abs(x[bed])+.72*(1-z[bed])+np.maximum(0,y[bed]+.87),
                depth=np.where(z[bed]>.68,1.,.53).astype(np.float32),
                back=back, height=y[back], cable=cable, rail=z[cable], hand=np.sign(x[cable]),
                count=0, key=9., note=9., snap=9., kick=9., flow=0., start=0, verse=0, voice=0., t=0., pitch=.5)


def put(rgb, i, col, strength):
    j = np.flatnonzero(strength>.01)
    rgb[i[j]] += col*strength[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",370,1130), count=0,key=9.,note=9.,snap=9.,kick=9.,flow=0.,start=0,verse=0,voice=0.,t=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["t"] += b
    if s.drop:
        st.update(start=e.beats,flow=0.,count=0,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12) or s.drops
    n = e.beats-st["start"]
    switch = n//8%2
    act = (s.scene+st["verse"]-1)%4
    falling = s.drops and (s.storm>.53 or s.since<16) and s.calm<6
    rise = bool(st["verse"] and st["verse"]%2==0) ^ f.pad["upstream"].active
    launch = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,launch)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["note"] += b
    st["key"] += b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.2 and st["note"]>.4):
        st.update(note=0.,pitch=h.pitch,voice=st["voice"]+1)
        if not falling:
            st["count"] = min(12,st["count"]+1)
        if st["voice"]%4==1 or falling:
            st["key"] = 0.
    if f.pad["throw key"].pressed or s.drop:
        st["key"] = 0.
    st["flow"] += b*f.knob["current"]*(.16+.24*drive+.25*e.rumble)
    t = st["flow"]
    k,a = st["kick"],st["snap"]
    i,d,side = st["ix"],st["d"],st["side"]
    front = 4-d if rise and falling else d
    ring = np.exp(-st["note"]/.46)
    if not falling:
        # The cable bows across the strips, deepest at midspan. Each new
        # pair joins the outside of the row. One half catches light first.
        weight = st["count"]/12*f.knob["weight"]
        sag = (1-np.minimum(d,1)**2)*weight
        rail = np.abs(st["lane"]+.07*sag)
        put(rgb,i,c["brass"],(rail<.021)*(d<1.08+.32*weight)*(.40+.23*e.thump))
        u = side*d*(5.4-.68*sag)+.5
        place = np.floor(u+.5)
        order = np.abs(place-.5)*2-(place>0)
        body = (order<max(1,st["count"])) & (d<1.13)
        tooth = u-place
        for sign,col in ((1,"rose"),(-1,"brass")):
            put(rgb,i,c[col],body*(abs(tooth-sign*.205)<.117)*(.56+.35*ring))
        put(rgb,i,c["key"],body*(order==max(0,st["count"]-1))*ring)
        # Water holds a broken upside-down print of the promise.
        refl = (d>2.98) & (np.cos(26*d+side*3*np.sin(t))>.48)
        put(rgb,i,c["rose"],refl*(.22+.38*h.level))
    else:
        # Three-, two- and four-pair cascades. A black space opens between
        # the two colours as the shackle springs loose halfway down.
        stagger = (.25 if switch else -.25)*side
        if n//16%2:
            stagger += .24*side*np.sin(2.2*t)
        spacing = (.86,1.28,.70,1.05)[act]
        q = front/spacing-t/spacing+stagger
        burst = np.clip((front-1.05)*.83,0,1)
        split = .13+.17*burst
        for sign,col in ((1,"rose"),(-1,"brass")):
            offset = q-sign*split
            dist = abs(offset-np.rint(offset))
            mask = np.clip((.075+.026*launch+.015*e.rumble-dist)*45,0,1)
            mask *= front > .22+.45*launch
            put(rgb,i,c[col],mask*(.94-.54*burst))
            put(rgb,i,c["gold"],mask*burst*(.58+.38*e.crack))
        if s.since<2.5:
            gap = front-.28-1.56*s.since
            put(rgb,i,c["key"],(gap<.12)*np.clip(1+gap/.45,0,1))
        j = st["back"]
        echo = st["height"]*(1 if rise else -1)-t*.72
        put(rgb,j,c["brass"],(abs(echo-np.rint(echo))<.069)*(.38+.28*e.rumble)*drive)

    # The bass lifts the river, the kick splits a bow wave in two and
    # each snare sends a skipping stone from the piers across the top.
    j,w = st["bed"],st["wave"]
    ripple = np.sin(8*w-4*t+1.2*np.sin(3*w+st["t"]*.45))
    put(rgb,j,c["river"],(ripple> .81-.34*e.rumble)*st["depth"]*(.50+.55*drive+.36*e.rumble))
    kick = abs(st["heel"]-2.9*k)
    put(rgb,j,c["foam"],np.clip((.28-kick)*8,0,1)*max(0.,1.12-k)*drive)
    j = st["cable"]
    flight = st["rail"]+3.1*a-1
    put(rgb,j,c["rose"],(abs(flight)<.30)*max(0.,1.3-a)*drive)
    put(rgb,j,c["gold"],(np.sin(st["rail"]*13+st["hand"]*switch)>.73)*(.14+.58*e.air)*drive)
    put(rgb,i,c["rose"],(abs(d-1.13+1.7*a)<.34)*max(0.,1-a)*drive)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1+.4*launch)*(1-.21*h.shine)

    # A bright bow, narrow shaft and two teeth. The key falls faster
    # through air than through water, then tumbles away from the pier.
    age = st["key"]
    if age<4.5:
        dist = .24+min(2.4,1.6*age)+.55*max(0.,age-1.5)
        gap = front-dist
        face = (side>0)==bool((st["voice"]//4)%2)
        shape = (abs(gap)<.115)*1.0 + ((gap<-.13)&(gap>-.59)&(st['lane']>0))*.36
        shape += ((abs(gap+.46)<.045)|(abs(gap+.30)<.045))*.58
        put(rgb,i,c["key"],shape*(face|bool(launch))*s.hero_light*min(1.,4.5-age))
    glint = abs(d-(.53+2.1*st["pitch"]))
    put(rgb,i,c["key"],(glint<.145)*ring*s.hero_light)
    rgb *= min(1.,.20+f.energy*3)
