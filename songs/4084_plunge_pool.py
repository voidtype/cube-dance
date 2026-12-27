"""Slider. Notes shove a hollow yellow float along the green water chute
and pop a jet up the opposite bank. At the drop a gate vanishes under it.
It hurtles down the jamb and skips across the pool with a curling wake.
Then it's a race, then an upside-down splash across the roof. In the
verse the lift chain ratchets it back to the top for another go."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Slider","artist":"Koji Kondo","bpm":175.82,"seconds":169}
SWATCHES = {"flume":"#09c742", "stripe":"#9df714", "raft":"#ffbb00",
            "pool":"#0095df", "jet":"#73ffeb", "foam":"#fffdd7"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    long = cube.rails & (abs(x)>abs(z))
    front = np.flatnonzero((z>0)&~long)
    high = y[front]>0
    # Half laps in units of a beam. Each starts at a lip, goes
    # down a fall, across the pool and back up the other side.
    u = np.where(cube.posts[front],.5-.63*y[front],np.where(high,0.,1.))
    w = np.where(cube.corners[front],0.,.5+.63*x[front])
    side = x[front]>0
    crossing = cube.rails[front]
    path = np.where(crossing,np.where(high,4-w,1+w),np.where(side,3-u,u))
    return dict(score=Score(),hero=Hero("lead",680,1340),front=front,path=path.astype(np.float32),
                x=x,y=y,z=z,post=cube.posts[front],rail=crossing,top=high,side=side,
                long=np.flatnonzero(long),back=np.flatnonzero(cube.posts & (z<0)),
                diag=cube.diagonals[front],t=0.,start=0,run=0,last=0.,age=9.,step=0.,
                jump=0.,note=0,k=9.,slap=9.,direction=1,low=0.,spout=np.zeros((2,8),np.float32))


def paint(rgb,i,c,v):
    j = np.flatnonzero(v>.009)
    if j.size:
        at,w = i[j],v[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[at,channel] += c[channel]*w


def bar(d,w):
    return np.clip(.5+(w-abs(d))*60,0,1)


def wrap(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(start=0,run=0,last=0.,age=9.,step=0.,jump=0.,note=0,
                  k=9.,slap=9.,low=0.,hero=Hero("lead",680,1340))
        st["spout"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st["start"],st["run"],st["step"],st["jump"] = e.beats,s.drops,0.,0.
        if f.track and f.track.phrase:
            st["run"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    st["t"] += dt
    st["age"] += dt
    st["k"] = 0. if e.kick or s.drop else st["k"]+dt
    st["slap"] = 0. if e.snap else st["slap"]+dt
    if e.snap:
        st["direction"] *= -1
    n,run = e.beats-st["start"],st["run"]
    swap,split,scene = n//8%2,n//16%2,n//32%4
    rush = min(1.,max(0.,(10.-s.since)/2))
    go = max(s.drive,rush)
    race = run and (s.storm>.6 or rush)
    backflip = run>=3 or (scene==2 and race)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.125))
    low,t,k,a = float(st["low"]),st["t"],st["k"],st["slap"]
    # Detect a change of pitch inside a slurred run too. Keep the
    # previous notes in eight separate water valves on each jamb.
    jets = st["spout"]
    jets *= np.exp(-dt/.76)
    if h.note or (h.on and abs(h.pitch-st["last"])>.103 and st["age"]>.24):
        st["age"],st["last"] = 0.,h.pitch
        st["note"] += 1
        st["jump"] += .09+.145*h.pitch
        valve = min(7,max(0,int(8*h.pitch)))
        bank = int(st["step"]%4<2) ^ swap
        if jets[bank,valve]>.58:
            bank ^= 1
        jets[bank,valve] = 1.
    push = st["jump"]*(1-np.exp(-dt/.095))
    st["jump"] -= push
    # Gravity through the fall, a fast skim, then a slow lift.
    q = st["step"]%4
    speed = (.22+.39*q if q<1 else .55 if q<2 else .125 if q<3 else .28)
    st["step"] += (speed*dt+push)*(.32+.68*go) if race else .08*dt+.62*push
    if s.since<2.6:
        st["step"] = 2.1*(s.since/2.6)**1.65
    bob = .046*np.sin(2.7*t)
    pos = st["step"]%4
    if not race:
        # The chain carries the tube up and rocks it over the gate.
        pos = (1.-.116*(n%8)-.09*min(1.,k*2.5)) if s.togo>8 and go>.36 else .03+bob
    if swap:
        pos = 3-pos
    if backflip:
        pos += 2
    power = (.36+.42*go+.19*rush)
    shade = .18+.82*min(1.,max(0.,s.togo/8))
    # Four jets of water from the depth rails, split by the clap.
    # With the boom the pool sends a second crest towards the audience.
    j = st["long"]
    z = st["z"][j]
    top = (st["y"][j]>0) ^ bool(backflip)
    left = st["x"][j]<0
    wave = z+.77-min(1.,k*1.23)*1.54
    fall = z-.75+min(1.,a*1.38)*1.5
    foam = bar(fall,.154+.10*rush)*top*max(0.,min(1.,(1-a)*3))
    paint(rgb,j,c["jet"],foam*go*.67)
    paint(rgb,j,c["pool"],bar(wave,.19+.15*low)*(~top)*go*max(0.,min(1.,(1-k)*4)))
    if split or rush:
        paint(rgb,j,c["flume"],bar(z-.4*np.sin(t*2),.152)*(left ^ top)*go)
    # Bubbles in the lift behind the rider.
    j = st["back"]
    lift = st["y"][j]*(2. if split else 1.25)-.52*t+st["x"][j]*.32
    paint(rgb,j,c["pool"],bar(lift-np.rint(lift),.083+.038*rush)*go*(.45+.26*rush))
    i,u = st["front"],st["path"]
    # Green chute with staggered lime expansion joints. Bass bends each
    # length like a hose. The opposite bank stays clear for the tune.
    rail,post,side = st["rail"],st["post"],st["side"]
    y,x = st["y"][i],st["x"][i]
    roof = st["top"] ^ bool(backflip)
    bank = side==bool(swap ^ int(bool(backflip)))
    v = y if not backflip else -y
    joint = v*(2.55 if scene!=3 else 3.6)+.21*np.sin(5*v-3*t)+.37*low
    mask = post & (bank | (rush>.1))
    paint(rgb,i,c["flume"],bar(joint-np.rint(joint),.246)*mask*power)
    paint(rgb,i,c["stripe"],bar(joint-np.rint(joint)+.13,.061)*mask*power)
    # A kick separates two wakes. A handclap knocks the chequered
    # starting gate from one end of the roof to the other.
    gap = abs(x)-.79*min(1.,k*1.48)
    ripples = bar(gap,.13+.115*low)*max(0.,1.-k)
    water = x*1.68+.32*np.sin(t*2.1)+.26*v
    pool = rail & ~roof
    paint(rgb,i,c["pool"],bar(water-np.rint(water),.188+.086*low)*pool*power)
    paint(rgb,i,c["jet"],ripples*pool*go*.55)
    gate = (x*st["direction"]+.74-min(1.,a*1.64)*1.48)
    checks = x*3.6+.5*swap
    paint(rgb,i,c["stripe"],bar(checks-np.rint(checks),.192)*rail*roof*power)
    paint(rgb,i,c["foam"],bar(gate,.175)*rail*roof*go*.58*max(0.,1.-a))
    lip = ~(rail | post)
    paint(rgb,i,c["flume"],lip*(st["diag"] ^ roof)*(bank | (rush>.1))*power)
    if rush:
        # Rim of the splash spreads from the two bottom bends.
        radius = abs(wrap(u-1.5-(2 if backflip else 0)))
        d = radius-(.14+.94*(s.since%2))
        paint(rgb,i,c["jet"],bar(d,.225)*rush*.73)
    rgb *= shade*s.light
    valve = np.clip(((y+.8)*5.1).astype(int),0,7)
    spray = jets[side.astype(int),valve]*post
    paint(rgb,i,c["jet"],spray*s.hero_light)
    paint(rgb,i,c["foam"],(spray>.55)*spray*s.hero_light*.59)
    # Hollow inner tube. Keep a real black hole between the yellow
    # rims. A second tube cuts across the first one's spray.
    twin = race and ((run==2 and not split) or (run>=3 and not swap) or scene==1)
    for r in range(1+int(bool(twin))):
        center = pos if not r else 3-pos+.17*np.sin(t)
        dist = wrap(u-center)
        behind = dist*(-1 if (swap ^ r) else 1)
        width = .265+.062*low+.089*rush
        hull = bar(dist,width)
        hole = bar(dist,.058+.027*h.level)
        froth = (behind < -width)*np.clip(1+(behind+width)/(.34+.42*go),0,1)
        paint(rgb,i,c["pool"],froth*power*shade*s.light)
        space = bar(dist,width+.054)
        idx = np.flatnonzero(space>.01)
        rgb[i[idx]] *= (1.-space[idx,None])
        edge = bar(abs(dist)-width+.045,.038)
        paint(rgb,i,c["raft" if not r else "stripe"],hull*(1-hole)*s.hero_light*(.62+.36*go+.18*h.level))
        paint(rgb,i,c["foam"],edge*s.hero_light*.58*max(h.level,np.exp(-st["age"]/.34)))
    # Soft shoulders on bright overlaps retain the hue of the water.
    rgb /= 1.+.32*rgb
    rgb *= .16+.84*min(1.,3*f.energy)
