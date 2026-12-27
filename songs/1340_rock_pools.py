"""Two rock pools on the sill, one honey and one blue. A sunspot turns inside each
square and a trickle keeps trying to bridge the dry stone. The low end moves the
shoreline, the kick sends out rings and the snare tears foam off the crest. High
tide frees the two lights to dance on the same wave, passing through one another
on the return. Every clear note flicks one ahead and sends a wake after it."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Song For Lovers", "artist": "Bachelors of Science", "bpm": 175, "seconds": 387}
SWATCHES = {"deep": "#083cda", "sea": "#00bbc5", "sun": "#ffac16",
            "foam": "#80ffdf", "pearl": "#fcffd0"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    pools = []
    for k, side in ((1,-1),(5,1)):
        i = cube.corner[k]
        angle = np.arctan2(y[i]+1, x[i]-side)
        pools.append((i,angle,~cube.diagonals[i],z[i]>1))
    # Unroll only the front square. A moving glint rounds a corner on its outside face.
    rim = np.concatenate([cube.corner[k] for k in (1,3,5,7)] +
                         [cube.paths[k] for k in (1,3,5,7)])
    a, b = x[rim], y[rim]
    u = np.where(np.abs(a)>np.abs(b),np.where(a>0,1.5+.5*b,3.5-.5*b),
                 np.where(b<0,.5+.5*a,2.5-.5*a)) % 4
    shore = np.flatnonzero(cube.posts)
    ribs = np.concatenate([cube.paths[k] for k in (0,1,2,3,8,9,10,11)])
    q = np.where(np.abs(x)<np.abs(z), x, z)[ribs]
    return dict(score=Score(), voice=Hero("lead",295,575), sea=Hero("bass",48,190),
                pools=pools, rim=(rim,u), shore=(shore,x[shore],y[shore],z[shore]),
                ribs=(ribs,q,y[ribs],z[ribs],g.grain[ribs]), grain=g.grain, t=0.,
                ring=9., foam=9., jump=9., glide=0., side=0, drift=0., release=0.,
                crest=0., pitch=.5, anchor=0, marks=[])


def tint(rgb, i, colour, level):
    j = np.flatnonzero(level>.006)
    a = level[j].astype(np.float32)
    w = i[j]
    for k in range(3):
        rgb[w,k] += a*colour[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h, bass = st["voice"], st["sea"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(t=0.,ring=9.,foam=9.,jump=9.,glide=0.,drift=0.,release=0.,
                  crest=0.,anchor=0,marks=[])
    if s.drop:
        st.update(anchor=e.beats,glide=0.,release=1.,ring=0.,foam=0.)
    st["t"] += dt
    t = st["t"]
    phrase = (e.beats-st["anchor"])//8
    act = (s.scene + 2*(s.drops>=2))%4
    for k, hit in (("ring",e.kick),("foam",e.snap),("jump",h.note)):
        st[k] = 0. if hit else st[k]+dt
    if h.note:
        st["side"] ^= 1
        st["pitch"] = h.pitch
    alive = min(1., 3.2*f.energy)
    surge = min(1.,max(0.,(13-s.since)/4))
    go = max(s.drive,surge)
    flood = max(surge,min(go,max(0.,(s.storm-.38)*1.8)))
    st["release"] += (flood-st["release"])*(1-np.exp(-dt/1.7))
    free = st["release"]
    st["drift"] += dt*(.24+.47*go+.28*bass.pitch)
    st["crest"] += (max(bass.level,e.rumble)-st["crest"])*(1-np.exp(-dt/.24))
    low = st["crest"]
    ebb = min(1.,.22+.092*max(0.,s.togo))
    ring, foam = st["ring"], st["foam"]
    # A leaning waterline rocks from side to side. In the second sea the
    # reflected half moves in opposition and the snare throws spray underneath.
    i,x,y,z = st["shore"]
    wave = np.sin(st["drift"] + 1.55*x + z*(1.1 if phrase%2 else .48))
    height = -.85+.22*(1+wave)+go*(.17+.79*low+.16*wave)
    if act in (1,3):
        height += .27*x*np.cos(t*.75)
    if act>=2:
        height *= np.sign(x)
    gap = y-height
    broad = .14+.115*go+.22*surge
    water = np.clip((broad-np.abs(gap+.07))*15,0,1)
    tint(rgb,i,c["deep"],water*(.44+.32*low+.17*surge)*(.79+.21*z))
    crest = np.clip((.069+.047*low-np.abs(gap-.10))*18,0,1)
    tint(rgb,i,c["sea"],crest*(.45+.44*go))
    if ring < 1.18:
        r = np.abs(np.abs(gap)-.12-1.34*ring)
        tint(rgb,i,c["foam"],np.clip((.118-r)*19,0,1)*(.38+.48*go)*(1-.78*ring))
    # The two tongues at the sill reach across on a phrase, then dry up.
    i,u = st["rim"]
    reach = .07+.18*(.5+.5*np.sin(t*.72))+.16*h.shine+.05*low
    for n, colour in enumerate(("sun","sea")):
        v = u if n==0 else 1-u
        v = np.where(v>3.5,v-4,v)
        tongue = np.clip((reach-v)*28,0,1)*(v>.06)*(.49+.28*low)
        tint(rgb,i,c[colour],tongue*(1-free))
        j, angle, square, outside = st["pools"][n]
        tint(rgb,j,c[colour],square*outside*(.60+.18*e.thump)*(1-free))
        dot = np.cos(angle - (1-2*n)*(t*1.6+2*h.shine))
        tint(rgb,j,c["pearl"],(dot>.76)*outside*(.84+.2*h.level)*(1-free))
    # Ripple across the four rails. The snap breaks it into two curling combs.
    i,q,y,z,grain = st["ribs"]
    v = q if phrase%2 else -q
    if act in (1,2):
        v = np.abs(v)*2-1
    lap = np.sin(.74*st["drift"]+1.3*y+z)
    path = v - .57*lap
    tide = np.clip((.10+.10*go+.11*surge-np.abs(path))*12,0,1)
    bank = np.where(y>0,.14+.69*go,.48+.26*go)
    tint(rgb,i,c["sea"],tide*bank*(.86+.14*z)*((y<0) if free<.45 and not phrase%2 else (y>0)))
    if foam<1.26:
        spray = np.abs(v - (1.75*foam-.90)*np.sign(y))
        edge = np.clip((.19+.072*go-spray)*12,0,1)
        fleck = np.where(grain>.47,1.,.08)
        tint(rgb,i,c["foam"],edge*fleck*((y>0) | (free>.48))*(1-.71*foam)*(.37+.55*go))
    if surge:
        # The rims disappear under a curling breaker with a yellow underside.
        lip = np.abs(q-.8*np.sin(s.since*.88+y))
        tint(rgb,i,c["sun"],np.clip((.17-lip)*16,0,1)*surge*.79*(y<0))
    rgb *= alive*ebb*s.light*(1-.22*h.shine)
    # Paired suns. Each call pushes one ahead, its companion then catches up.
    st["glide"] += dt*(.055+.22*free+.12*low*go)*(-1 if act in (1,3) else 1)
    step = (.18+.38*st["pitch"])*np.exp(-st["jump"]/.63)
    i,u = st["rim"]
    for n,colour in enumerate(("sun","foam")):
        direction = 1 if n==0 else -1
        if act<2:
            p = st["glide"]+n*2+.44*direction*np.sin(.48*t)
        else:
            p = direction*st["glide"]+n+.34*np.sin(.9*t)
        p = p + direction*step*(n==st["side"])
        home = n-direction*(.17+.53*h.level+.18*np.sin(.61*t+n))
        centre = home + free*((p-home+2)%4-2)
        if h.note and n==st["side"]:
            st["marks"].append((centre,t,n))
        d = np.abs((u-centre+2)%4-2)
        attack = (n==st["side"])*max(h.level,1-3*st["jump"])
        size = .071+.043*go+.055*attack+.068*surge
        light = np.clip((size-d)*52,0,1)
        rgb[i[d<size+.043]] *= .10
        tint(rgb,i,c[colour],light*(.56+.3*free+.28*attack)*alive*s.hero_light)
        tint(rgb,i,c["pearl"],(d<.026+.024*attack)*(.52+.45*attack)*alive*s.hero_light)
    st["marks"] = [m for m in st["marks"][-2:] if t-m[1]<1.2]
    for p,born,n in st["marks"]:
        age = t-born
        r = np.abs(np.abs((u-p+2)%4-2)-age*.48)
        tint(rgb,i,c[("sun","foam")[n]],(r<.043)*(.46-.28*age)*alive*s.hero_light)
    np.minimum(rgb,.94,out=rgb)
