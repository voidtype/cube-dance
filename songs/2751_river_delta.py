"""Get By. A turquoise river noses up against purple clay. Each sung attack
sends silver water round the obstruction, splitting it into finer channels.
The kick breaks the bank and the snare throws spray up the other side.
At the first drop the streams spread from the centre of the front sill into
a wide delta. The second is an incoming tide. The last opens both ways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Get By - Delta 174 Mix", "artist": "Delta Heavy, Delta 174", "bpm": 174.0, "seconds": 257}
SWATCHES = {"pool": "#00589f", "current": "#00efa5", "silver": "#adfff0",
            "clay": "#992164", "bank": "#602260"}
KNOBS = {"flow": Knob(1., .38, 1.85), "fork": Knob(1., .25, 1.65)}
PADS = {"flood": Pad("fire", "current"), "dam": Pad("hold", "clay")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Distances in edge lengths along the channels. One river across
    # the lintel branches into two falls, then four mouths and a tide pool.
    across = abs(x)<abs(z)
    post = cube.posts
    top = cube.rails & (y>0)
    floor = cube.rails & (y<0)
    front = (z>0) & (post | (cube.rails & across) | cube.corners)
    run = np.zeros(cube.n,np.float32)
    for line in cube.runs:
        run[line] = cube.rng.uniform(-1,1)
    # Phase offset across neighbouring strips grows downstream like a fan.
    route = np.where(top, np.where(across, (1+x)*.5, (1+z)*.5-1),
                     np.where(post, (1-y)*.5+(x>0), 2+(1-z)*.5))
    route = np.where(floor & across, 1.5+.5*x, route)
    route = np.where(cube.corners, (x>0)*1.+(y<0),route)
    rim = np.where(across, np.where(z>0, abs(x)*.5, 2-abs(x)*.5), 1-z*.5)
    rim = np.where(cube.corners, np.where(z>0,.5,1.5),rim)
    river = np.flatnonzero(top | post | (cube.corners & (y>0)))
    delta = np.flatnonzero(floor | (cube.corners & (y<0)))
    return dict(score=Score(), hero=Hero("voice",305,1060), river=river, delta=delta,
                route=route[river], rim=rim[delta], front=front, stripe=run,
                side=np.sign(x), y=y, z=z, post=post[river], grit=cube.rng.random(cube.n).astype(np.float32),
                kick=9., spray=9., low=0., age=99., flow=0., flash=9.,
                level=0., bank=1, notes=[],  start=0, tide=0, split=0)


def add(rgb, i, col, a):
    k = np.flatnonzero(a>.012)
    rgb[i[k]] += a[k,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",305,1060), notes=[], age=99., low=0., 
                  kick=9., spray=9., flow=0., flash=9., start=0, tide=0, split=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["flood"].pressed:
        st.update(age=0., flow=0., start=e.beats, tide=st["tide"]+1, split=3)
        if s.drop and f.track and f.track.phrase:
            pp = f.track.phrases
            st["tide"] = max(s.drops,sum(p.kind=="chorus" and (not n or pp[n-1].kind!="chorus")
                         for n,p in enumerate(pp) if p.time <= (f.track.elapsed or 0)+s.span*.3))
    else:
        st["age"] += dt
    n,age,tide = e.beats-st["start"],st["age"],st["tide"]
    surge = min(1.,max(0.,(12-age)/4))
    drive = max(s.drive,surge)
    # In the heavy bridges the marked chorus has already gone. The live
    # sub keeps cutting fresh mouths in the bank until it actually recedes.
    st["low"] += (min(1.,1.4*e.rumble)-st["low"])*(1-np.exp(-dt/.16))
    low = st["low"]
    st["kick"] = 0. if e.kick or age==0 else st["kick"]+dt
    st["spray"] = 0. if e.snap else st["spray"]+dt
    if e.snap:
        st["bank"] *= -1
    st["flash"] += dt
    if h.note or (h.on and st["flash"]>.33 and abs(h.pitch-st["level"])>.18):
        st.update(flash=0., level=h.pitch, split=min(3,st["split"]+1))
        st["notes"] = [(0.,h.pitch)]+st["notes"][:1]
    if e.beat and s.calm>4:
        st["split"] = max(0,st["split"]-1)
    st["flow"] += dt*(.18+.32*drive+.24*low)*f.knob["flow"]*(.22 if f.pad["dam"].held else 1.)
    flow,k,a = st["flow"],st["kick"],st["spray"]
    fork = (.16+.27*st["split"])*f.knob["fork"]
    act = (s.scene+tide)%3
    mirror = n//8%2
    width = .073+.043*low+.023*surge
    i = st["river"]
    u,r = st["route"],st["stripe"][i]
    side,front = st["side"][i],st["front"][i]
    y = st["y"][i]
    offset = r*fork*(.04+.13*np.clip(u,0,2))
    # The wedge crosses the stream obliquely. On the posts its position
    # is set by the sub. Every other phrase holds one bank still.
    pos = .48+.24*np.sin(.91*flow)+side*(.28*low-.13)
    if n//16%2:
        pos = np.where(side>0,pos,.26+.43*e.thump)
    dist = np.where(st["post"],(1-y)*.5, u)-pos-.09*r
    dam = abs(dist)<(.043+.046*low+.16*f.pad["dam"].held)
    branch = np.where(st["post"], 1.+(1-y)*.5, u)
    water = u if act==0 else branch if act==1 else np.where(st["post"],2.-branch,u)
    lane = water + offset + .13*np.sign(r)*np.maximum(0,1.-abs(dist)*4)
    gap = (lane*(1+mirror*.5)-flow)
    gap = abs(gap-np.rint(gap))
    source = (side<0)&(y>.8)&(st["z"][i]>.02)
    depth = np.where(front,1.,np.where(source,.61,.06))
    if not tide and s.opened<16:
        depth *= np.where(front | source,1.,0.)
    tint = (.52+.26*drive+.18*surge)
    add(rgb,i,c["clay"],dam*depth*(.52+.44*low))
    add(rgb,i,c["pool"],(gap<width+.025)*(~dam)*depth*tint)
    add(rgb,i,c["current"],(gap<width*.65)*(~dam)*depth*tint*.79)
    # Snare throws a crest up one post and spray over the lintel.
    foam = (side==st["bank"]) | (act==2)
    head = abs(y+1.-2.3*min(1.,a*1.25))
    splash = (head<.28)*foam*depth*max(0.,1-a)*drive
    add(rgb,i,c["silver"],splash*(.36+.39*(st["grit"][i]>.46)))
    # The floor fans open. Silver tips on the outside strips arrive first.
    j = st["delta"]
    v,rs,sign = st["rim"],st["stripe"][j],st["side"][j]
    island = abs(v-.53-.19*rs-.14*low*sign-.12*e.thump)<.055
    going = v if tide%3!=2 else 2.-v
    if tide and tide%3==0:
        going = np.where(sign<0,2-v,v)
    lead = going-.23*rs*fork*(.4+v)
    wave = lead*(1.5 if act==2 else 1)-flow
    wave = wave-np.rint(wave)
    fan = np.maximum(0.,np.minimum(1.,(1.1+1.35*age-v)*3)) if surge else 1.
    waterline = (.084+.083*low+.096*surge)
    strength = (.26+.48*drive+.23*surge)*fan*np.where(v<.57,1.,.32+.68*max(surge,drive*low))
    mouth = (v<.59) | ((v<1.4) & (sign==st["bank"]) & (drive>.48)) | (surge>.05)
    strength *= mouth
    add(rgb,j,c["bank"],island*mouth*(.45+.54*drive))
    add(rgb,j,c["pool"],(abs(wave)<waterline)*(~island)*strength)
    add(rgb,j,c["current"],(abs(wave+.06)<waterline*.64)*(~island)*strength*.78)
    add(rgb,j,c["silver"],(abs(wave-.13)<.047)*(~island)*strength*.82)
    # Kicks force two channels apart, first through the clay, then out to sea.
    push = abs(v-(.12+1.58*min(k,1.))-.13*rs)
    add(rgb,j,c["current"],(push<.17)*max(0.,1-k*.95)*drive)
    if age<2:
        add(rgb,j,c["silver"],(abs(lead-age*1.16)<.16)*.79)
    shade = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= shade*s.light*(1-.26*h.shine)
    # Each syllable bifurcates on the lintel. The new pair diverges
    # according to its pitch, older forks travel down to the two banks.
    st["notes"] = [(d+dt,p) for d,p in st["notes"] if d<2.45]
    for d,p in st["notes"]:
        radius = d*(.74+.39*p)*f.knob["flow"]
        trail = abs(branch-.5+offset)-radius
        if d<1.6:
            bright = max(0.,1.-d/1.6)*front*s.hero_light
            add(rgb,i,c["silver"],(abs(trail)<.087)*bright*.86)
            add(rgb,i,c["current"],(abs(trail+.16)<.037)*bright*.62)
    np.minimum(rgb,np.array([.82,.56,.88],np.float32),out=rgb)
    rgb *= min(1.,.13+f.energy*3)
