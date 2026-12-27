"""A tawny owl trying to pass for bark. A wren hears the first whistle and
hops towards the sleeping bird. The finches and blackbird answer on their
own perches, pecking closer until the owl pulls its feathers in.
On the drop two great amber eyes snap wide in the silence between pecks.
The flock scatters and dives back in. Next time the owl stoops to the
floor and looks up at them. Finally its eyes take turns following the row."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chorus of Disapproval", "artist": "Rockwell", "bpm": 170.0, "seconds": 315}
SWATCHES = {"iris":"#ffa000", "bark":"#b44208", "glint":"#fff4a5",
            "wren":"#ebff13", "finch":"#ff5018", "jay":"#3e80ff"}
KNOBS = {"pupils":Knob(1.,.55,1.52), "wings":Knob(1.,.5,1.65)}
PADS = {"stare":Pad("hold","iris"), "scatter":Pad("fire","jay")}
# Perches share a corner, but each little bird has a different stride.
PERIOD = np.array([5,7,9,11,6,13,8,15], np.float32)
SPECIES = ("wren","jay","finch","wren","finch","jay","jay","wren")


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    paths = []
    for a,b in ((3,7),(7,3),(1,3),(5,7),(2,3),(6,7),(0,1),(4,5)):
        i,u = cube.route(a,b)
        paths.append((i,u))
    # The near edges of each eye curl round its truss joint in three dimensions.
    eyes = []
    for sign in (-1,1):
        i = np.flatnonzero((z>.16)&(x*sign>.14))
        eyes.append((i, (x[i]-sign)**2+(z[i]-1)**2, y[i], cube.diagonals[i]))
    rails = np.flatnonzero(cube.rails & (y<0))
    high = np.flatnonzero(cube.rails & (y>0))
    along = np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(), hero=Hero("lead",295,940), paths=paths, eyes=eyes,
                x=x,y=y,z=z, along=along, rails=rails, high=high,
                p=np.flatnonzero(cube.posts), 
                t=0., kick=9., snap=9., toss=99., note=9., pitch=.5, side=1,
                who=0, start=0, drop=0, ticks=np.arange(8)*.12, move=np.zeros(8),
                call=np.zeros(8), hop=np.zeros(8), blink=9., turn=0.)


def mark(rgb, i, tone, level):
    k = np.flatnonzero(level>.009)
    rgb[i[k]] += level[k,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",295,940),kick=9.,snap=9.,toss=99.,note=9.,
                  t=0.,start=0,drop=0,blink=9.,turn=0.)
        for key in ("call","move","hop"):
            st[key].fill(0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["t"] += b
    t = st["t"]
    if s.drop:
        st.update(start=e.beats,drop=s.drops,blink=9.)
        if f.track and f.track.phrase:
            st["drop"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)
        st["call"].fill(0.)
    n = e.beats-st["start"]
    act = (s.scene+st["drop"])%4
    other = n//8%2
    pair = n//16%2
    st["toss"] = 0. if s.drop or f.pad["scatter"].pressed else st["toss"]+b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["side"] *= -1
    fan = min(1.,max(0.,(13-s.since)/4))
    go = max(fan,s.drive)
    if not s.drops and s.togo<32:
        go *= .36+.5*e.lift
    awake = max(fan,s.storm if s.drops else 0.,float(f.pad["stare"].held))
    st["note"] += b
    st["blink"] += b
    st["call"] *= np.exp(-b/.68)
    st["hop"] *= np.exp(-b/.42)
    # Pitch selects a species. Repeated chirps swap perches.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.21 and st["note"]>.34):
        pick = (2,1,0)[min(2,int(h.pitch*3))]
        st["who"] = pick if pick!=st["who"] else (3,5,4)[pick]
        st.update(note=0.,pitch=h.pitch)
        st["call"][st["who"]] = 1.25
        st["hop"][st["who"]] = 1.
    if e.snap and st["blink"]>5 and s.since>8:
        st["blink"] = 0.
    st["ticks"] += b*4*(.54+.46*go)/PERIOD
    chirp = st["ticks"]>=1
    st["ticks"] %= 1
    now = chirp & (np.arange(8)<(1+int(7*max(go,e.lift,h.shine))))
    st["move"][now] = (st["move"][now]+1)%4
    st["hop"][now] = 1.
    st["call"][now] = np.maximum(st["call"][now],.48+.38*e.air)
    # A barred breast that contracts before the drop. The bass ruffles
    # alternate rows, and the kick lifts the two feet off their branch.
    i = st["p"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    shift = .14*np.sin(.56*t)+.17*e.thump
    feather = y*(3.3+.8*pair) + .13*x + .21*np.sin(2.3*t) + .32*e.rumble
    feather -= np.floor(feather)
    side = np.where((x>0)==bool(other),1.,.13+.68*go)
    height = .51+.20*e.rumble-.27*e.lift
    breast = (abs(y-shift)<height)*(feather<.36+.15*e.rumble)
    strength = side*np.where(z>0,.94,.19*go)*(.86-.31*awake)
    mark(rgb,i,c["bark"],breast*strength)
    mark(rgb,i,c["iris"],breast*(feather<.15)*strength*(.44+.52*e.rumble))
    # The kick throws an arc up each post then lets it fall under gravity.
    k = min(1.,st["kick"]*.94)
    reach = -.73 + 4*k*(1-k)*(1.06+.36*e.rumble)
    claws = (abs(y-reach)<.175)*(abs(y-reach)>.046)
    mark(rgb,i,c["iris"],claws*go*max(0.,1.1-k)*np.where(z>0,1.,.52))
    i = st["rails"]
    a = abs(st["along"][i])
    branch = abs(a-(.62-.43*e.thump)) < .12+.15*e.rumble
    mark(rgb,i,c["bark"],branch*(.35+.65*go)*np.where(st["z"][i]>.4,1.,.13))
    mark(rgb,i,c["iris"],branch*(abs(a-.42)<.19)*(st["z"][i]>0)*go*(.28+.58*e.thump))
    # One snare fans out the wing on that side. Later it answers in reverse.
    i = st["high"]
    d = st["along"][i]*st["side"]
    if pair:
        d = 1.-2*abs(d)
    wing = abs(d+.76-1.58*min(1.,st["snap"]*1.32))
    mark(rgb,i,c["jay"],(wing<.36*f.knob["wings"])*max(0.,1-st["snap"])*go)
    rgb *= (.17 if s.since<.94 else 1.)*s.light*(.16+.84*np.clip(s.togo/8,0,1))
    # Hops advance in groups of four. A dive pulls the whole flock away.
    fly = max(0.,1-abs(st["toss"]-1.75)/.86)
    quiet = s.since<.94
    for j,(i,u) in enumerate(st["paths"]):
        if quiet or (j>1 and st["who"]!=j and (go<.38 or (j%2==other and st["call"][j]<.42 and not fly))):
            continue
        step = st["move"][j]
        if act==2 or (act==3 and j%2):
            step = 3-step
        spot = .19+.14*step+.17*st["hop"][j]
        if j in (0,1):
            spot = .14+.085*step+.11*st["hop"][j]
        spot = spot*(1-fly)+.92*fly
        dist = u-spot
        call = st["call"][j]
        solo = j==st["who"]
        if solo:
            call = max(call,h.level)
        width = (.029+.042*call+.018*go)*f.knob["wings"]
        body = np.clip((width-abs(dist))*65,0,1)
        tail = (dist<-width-.02)*(dist>-width-.055-.065*call)*.48
        power = (.24+.32*go+.56*call+.26*fly)*(1. if j<4 else .83)
        mark(rgb,i,c[SPECIES[j]],(body+tail)*power*s.hero_light)
        if solo:
            mark(rgb,i,c["glint"],(abs(dist)<.038)*call*s.hero_light)
    # Eyes have black pupils and a crescent of reflected light. The second
    # stare drops down the two front posts and rises back to its perch.
    dive = 0.
    if st["drop"]==2 and s.since<8:
        dive = min(1.,s.since/1.8,(8-s.since)/1.8)
    elif act==3 and s.since>10:
        dive = .5-.5*np.cos(np.pi*(n%8+f.audio.beat)/4)
    st["turn"] += (dive-st["turn"])*(1-np.exp(-b/.16))
    for j,(i,dx,y,diagonal) in enumerate(st["eyes"]):
        sleepy = j!=other
        wide = max(awake, .18 if sleepy else .44+.16*h.level)
        if st["blink"]<.66 and (st["drop"]<3 or j==other):
            wide *= 1-.92*np.sin(st["blink"]*np.pi/.66)
        home = .96-1.92*st["turn"]
        r = np.sqrt(dx+(y-home)**2)
        pupil = (.18+.065*(1-e.rumble))*f.knob["pupils"]
        radius = pupil + (.247+.09*e.rumble+.15*fan)*wide
        rim = (r<radius)&(r>pupil)
        if wide<.58:
            rim &= (y>home-.19)
        iris = wide*(.81+.19*e.thump)*s.hero_light
        rgb[i[r<pupil]] *= .04
        if wide>.64:
            rgb[i[(r>=radius)&(r<radius+.13)]] *= .05
            rgb[i[rim]] *= .18
        mark(rgb,i,c["iris"],rim*iris)
        mark(rgb,i,c["glint"],rim*(r<pupil+.085)*iris)
        mark(rgb,i,c["glint"],(r<pupil)*diagonal*(y>home)*iris)
    rgb *= min(1.,.17+3.6*f.energy)
