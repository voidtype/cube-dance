"""Levels. Four communicating vessels with blue and gold liquids.
A note tips a measure into the left tube. Its surface plunges and the other
three jump, overshoot and level out. The kick works the pump, a clap knocks
bubbles loose and the bass sends a slug of blue through the manifold.
The voice holds the water at the lip. All four overflow onto the roof at
the drop, first in blue, then in gold, then in two opposing tides."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Levels - Original Version", "artist": "Avicii", "bpm": 126.0, "seconds": 338}
SWATCHES = {"cobalt":"#143bff","ink":"#081eaa","gold":"#ffb208","lemon":"#fff6a2","fizz":"#7cdcff"}
KNOBS = {"slosh":Knob(1.,.28,1.65),"volume":Knob(1.,.58,1.26)}
PADS = {"pour":Pad("fire","gold"),"spill":Pad("fire","fizz")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Left front, right front and their partners behind.
    tube = ((x>0)+2*(z<0)).astype(int)
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero((cube.rails|cube.corners)&(y<0))
    roof = np.flatnonzero((cube.rails|cube.corners)&(y>0))
    u = np.where(abs(x)<abs(z),x,z)
    depth = np.where(z>.64,1.,np.where(z<-.64,.064,.112)).astype(np.float32)
    return dict(score=Score(),hero=Hero("lead",310,925),post=post,floor=floor,roof=roof,
                tube=tube,depth=depth,u=u,x=x,z=z,level=(y[post]+.78)/1.56,
                outer=abs(x[post])>.90,diag=cube.diagonals,
                offset=np.zeros(4),speed=np.zeros(4),fill=.19,colour=np.zeros(4),
                time=0.,kick=9.,clap=9.,age=9.,pitch=.5,delta=0.,low=0.,pour=[],
                start=0,act=0,spilt=99.,notes=0,side=0,feed=.0)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += c*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,925),fill=.19,time=0.,kick=9.,clap=9.,age=9.,
                 pitch=.5,delta=0.,low=0.,pour=[],start=0,act=0,spilt=99.,notes=0,side=0,feed=0.)
        v["offset"][:] = v["speed"][:] = v["colour"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["spilt"] += b
    if s.drop:
        v.update(start=e.beats,act=s.drops,notes=0,side=0)
        if f.track and f.track.phrase:
            phases = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (i==0 or phases[i-1].kind!="chorus")
                                 for i,p in enumerate(phases) if p.time<=(f.track.elapsed or 0)+.1*s.span))
    if s.drop or f.pad["spill"].pressed:
        v.update(spilt=0.,fill=1.,pour=[])
        v["offset"][:] = v["speed"][:] = 0.
    n = e.beats-v["start"]
    act,age = v["act"],v["spilt"]
    wide = max(0.,min(1.,(10-age)/2))
    go = max(wide,s.drive,.62*e.drive)
    lift = max(e.lift,max(0.,1-s.togo/24))
    v["kick"] = 0. if s.drop or e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["side"] ^= 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    k,clap,low = v["kick"],v["clap"],v["low"]
    v["age"] += b
    # The lead changes pitch without necessarily falling silent. Count a
    # settled change once, also hearing repeated attacks on the same pitch.
    change = h.on and abs(h.pitch-v["pitch"])>.104
    v["delta"] = v["delta"]+b if change else 0.
    note = h.note or (v["delta"]>.088 and v["age"]>.244)
    if note or f.pad["pour"].pressed or s.drop:
        v.update(pitch=h.pitch,age=0.,notes=v["notes"]+1,delta=0.)
        side = (v["notes"]-1)%2 if act>=2 or n//8%2 else 0
        gold = f.pad["pour"].pressed or (v["notes"]//3+act+n//16)%2==0
        v["pour"] = v["pour"][-3:]+[[0.,side,gold,h.pitch,False]]
        v["feed"] = min(.24,v["feed"]+.065)
    v["feed"] *= np.exp(-b/2.3)
    v["colour"] *= np.exp(-b/2.1)
    for q in v["pour"]:
        q[0] += b
        if q[0]>=.18 and not q[4]:
            q[4] = True
            # The impact displaces exactly as much as the others receive.
            amp = (1.28+.75*q[3])*f.knob["slosh"]
            v["speed"] += amp/3
            v["speed"][q[1]] -= 4*amp/3
            v["colour"][q[1]] = float(q[2])
    # Damped equalisation, substepped so it remains stable on a slow frame.
    steps = max(1,int(b*14)+1)
    for _ in range(steps):
        dt = b/steps
        v["speed"] -= (24*v["offset"]+2.9*v["speed"])*dt
        v["offset"] += dt*v["speed"]
    target = .14+.148*go+.146*low+v["feed"]+.13*h.held
    if act and not s.storm>.56:
        target = max(target,.40+.36*h.held)
    target += (.988-target)*lift
    v["fill"] += (target-v["fill"])*(1-np.exp(-b/(2.2 if age<4 else .78)))
    surge = .18*max(0.,1-k/.67)*go
    top = np.clip((v["fill"]+surge)*f.knob["volume"]+
                  v["offset"]*(1-.82*lift)+.028*h.level*np.sin(t*11+np.arange(4)),.06,1.)
    if age<1.:
        top = np.maximum(top,1.-age*.14)

    # The low plumbing has a central piston and two plugs pulled by the bass.
    i = v["floor"]
    u = abs(v["u"][i])
    near = v["depth"][i]
    piston = abs(u-min(1.,k*1.84))
    band = abs(u-.82*low)<.17
    add(rgb,i,c["cobalt"],band*near*(.38+.53*low))
    add(rgb,i,c["gold"],(piston<.194)*near*max(0.,1-k)*(.39+.52*go))
    add(rgb,i,c["ink"],(u>.8)*(~v["diag"][i])*near*(.37+.45*go))

    # Blue glass, a darker stripe on the inside. Gold floats on the blue.
    i = v["post"]
    y,tube = v["level"],v["tube"][i]
    gap = top[tube]-y
    near = np.where(tube<2,1.,.24+.055*wide)
    inner = ~v["outer"]
    # Seen through the hollow glass, the rear meniscus is stronger
    # than the liquid. The front stripe splits as the pressure rises.
    glass = np.where(tube<2,1-.48*inner,.3+.44*wide)
    notch = (gap>.15) & (gap<.215+.065*low)
    water = (gap>0)*(~notch)*glass*near*(.54+.27*go+.15*wide)
    layer = (gap<.28*v["colour"][tube]) & (gap>0)
    if act==2 and age<8:
        layer = ~layer
    add(rgb,i,c["cobalt"],water*(~layer))
    add(rgb,i,c["gold"],water*layer)
    add(rgb,i,c["fizz"],(abs(gap)<.034+.017*e.thump)*near*(.54+.31*go))
    # The clap detaches a pair of bubbles in each vessel.
    if clap<1.1:
        up = y-.98*clap-.13*inner-.06*(tube%2)
        pair = (abs(up)<.044)|(abs(up+.235)<.028)
        add(rgb,i,c["lemon"],pair*near*(.32+.44*go)*max(0.,1.1-clap)*np.where(tube%2==v["side"],1.,.40))

    # Overflow fans from the four corners, then slaps back and forth
    # across the tray. Later drops launch crossing waves in different inks.
    i = v["roof"]
    u = v["u"][i]
    edge = 1-abs(u)
    near = v["depth"][i]
    if age<16 or s.storm>.51:
        near = np.where(v["z"][i]>.64,1.,.28 if age<2 else .084)
        if act==1:
            wave = edge
        elif act==2:
            wave = .5+.5*u*(1-2*(n//4%2))
        else:
            wave = abs(u-.32*np.sin(1.57*t)*np.sign(v["z"][i]))
        cross = abs(wave-min(1.1,.19+1.3*k))
        pool = (edge<min(1.2,.25+age*1.82))*(1-.37*v["diag"][i])
        wash = max(0.,min(1.,(3.2-age)/2.2))
        add(rgb,i,c["gold" if act%2==0 else "cobalt"],pool*wash*near)
        add(rgb,i,c["cobalt" if act%2==0 else "gold"],(cross<.192)*near*(.43+.49*wide)*max(0.,1-k))
        if act>=3:
            add(rgb,i,c["fizz"],(abs(wave-.91+min(clap,1.))<.125)*near*e.crack)
    hat = min(1.,e.air*2.4)*max(0.,1-abs(f.audio.beat-.5)*5)
    add(rgb,i,c["fizz"],(abs(u*4-np.rint(u*4))<.125)*near*hat)
    rgb *= (1-.21*h.shine)*s.light*(.15+.85*min(1.,max(0.,s.togo/8)))

    # Every attack gets a bright lip on the front rail and its own descending jet.
    for age,side,gold,pitch,_ in v["pour"]:
        j = v["post"]
        plane = (tube==side) | ((tube==1-side) & (act>=3) & v["outer"])
        head = (1.02-2.44*age)
        jet = (abs(y-head)<.172)*plane
        bright = max(0.,1-age/.78)*s.hero_light
        add(rgb,j,c["lemon" if gold else "fizz"],jet*bright*1.08)
        mouth = (v["x"][i]*(2*side-1)>.63-.22*pitch)&(v["z"][i]>.78)
        add(rgb,i,c["gold" if gold else "cobalt"],mouth*bright)
    v["pour"] = [q for q in v["pour"] if q[0]<.78]
    # Keep simultaneous glints in the glass from bleaching the liquid.
    np.minimum(rgb,.79,out=rgb)
    rgb *= min(1.,.22+3.8*f.energy)
