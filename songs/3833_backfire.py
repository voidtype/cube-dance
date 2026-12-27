"""Flashback. A cutting torch walks along a seam. Bass pressure travels through
the hose, the lead cuts with a pointed turquoise flame and claps spit molten slag.
In the build the flame goes out and a white bead burns back through the rubber.
The valve slams and the hose tears open in reverse. Next time both ends blow."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Flashback","artist":"Wolfgang Gartner","bpm":128.0,"seconds":372}
SWATCHES = {"jet":"#00ffc4","gas":"#009894","hot":"#ff5406","core":"#f2fff9","rubber":"#a00832"}
KNOBS = {"oxygen":Knob(1,.42,1.65),"pressure":Knob(1,.5,1.6)}
PADS = {"pop":Pad("fire","hot"),"invert":Pad("toggle","jet")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    runs = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        runs[r] = cube.rng.uniform(-1,1)
    maps = {}
    for side in (-1,1):
        for up in (-1,1):
            # Measure from the nozzle round three sides of the audience square,
            # and then along the fourth edge to the valve behind the DJ.
            u,v = x*side,y*up
            front = z>.76
            supply = (abs(z)<=.76)&(u>0)&(v>0)
            i = np.flatnonzero(front|supply)
            hand = (~cube.posts)&front&(v>0)
            pipe = np.where(cube.posts,np.where(u<0,.5-.58*v,2.5+.58*v),
                            np.where(v<=0,1.5+.5*u,-.5-.5*u))
            pipe = np.where(supply,3.5-.58*z,pipe)
            d = pipe[i].astype(np.float32)
            face = hand[i]
            # Tape around the hose. The two margins of its longitudinal split.
            maps[side,up] = (i,d,face,runs[i],cube.diagonals[i],z[i]>.93,
                             cube.rng.random(len(i)).astype(np.float32),np.clip(np.floor(d).astype(int),0,3))
    j = np.flatnonzero(cube.posts&(z<0))
    return dict(hero=Hero("lead",305,680),score=Score(),maps=maps,j=j,level=y[j]*.6+.5,
                right=x[j]>0,rim=z[j]<-.92, first=0, drop=0, side=1, time=0., feed=.0,
                k=9.,a=9.,note=9.,pitch=.4,cut=.12,goal=.12,
                burst=99.,low=.0,flow=0.,scars=np.zeros(4,np.float32),hand=0)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",305,680),first=0,drop=0,k=9.,a=9.,note=9.,
                  pitch=.4,burst=99.,low=0.,flow=0.,feed=0.,hand=0)
        st["scars"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    t = st["time"]
    if s.drop:
        st.update(first=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            st["drop"] = sum(q.kind=="chorus" and (not m or parts[m-1].kind!="chorus")
                             for m,q in enumerate(parts) if q.time <= (f.track.elapsed or 0)+.14*s.span) or s.drops
    st["burst"] = 0. if s.drop or f.pad["pop"].pressed else st["burst"]+dt
    p = st["burst"]
    blow = max(0.,min(1.,(11-p)/3))
    second = st["drop"]>=2
    go = max(s.drive,blow)
    n = e.beats-st["first"]
    act = (s.scene+2*st["drop"])%6
    flip = (n//8)%2
    pair = (n//16)%2
    st["k"] = 0. if e.kick else st["k"]+dt
    st["a"] = 0. if e.snap else st["a"]+dt
    k,a = st["k"],st["a"]
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    low = min(1.,st["low"]*f.knob["pressure"])
    st["note"] += dt
    st["scars"] *= np.exp(-dt/2.4)
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.19 and st["note"]>.24):
        st.update(note=0.,pitch=h.pitch,hand=st["hand"]+1)
        st["scars"][st["hand"]%4] = 1.
        st["goal"] = .05+.36*h.pitch+.23*(st["hand"]%2)
    st["cut"] += (st["goal"]-st["cut"])*(1-np.exp(-dt/.13))
    st["flow"] += dt*(.12+.41*go+.33*low)
    note = max(h.level,np.exp(-st["note"]/.42))
    # As the lead cuts out the flame shrinks to a bead that advances into the hose.
    inside = min(1.,max(0.,1-s.togo/24)) if not blow else 0.
    st["feed"] += (inside-st["feed"])*(1-np.exp(-dt/.16))
    back = st["feed"]
    if s.togo>=24 and not blow:
        st["side"] = -1 if act in (1,4,5) else 1
    up = -1 if f.pad["invert"].active else 1
    i,d,head,lane,diag,outer,grain,idx = st["maps"][st["side"],up]
    # Two gas cylinders. Only a rim and a neck show on the black one.
    j,level = st["j"],st["level"]
    side = st["right"]==(st["side"]>0)
    fill = (level<.24+.56*low)&(level>.06)
    bottle = fill&((~side&st["rim"]) | (side & (level<.18)))
    rgb[j] = (bottle*(.33+.5*go))[:,None]*c["rubber"]
    rgb[j] += ((abs(level-.84)<.066)*(.27+.62*blow))[:,None]*c["gas"]
    # Pressure makes rings of exposed inner rubber travel against the flow.
    u = d if act not in (3,5) else abs(d-1.5)
    scale = (1.,1.5,2.,1.25,2.5,1.75)[act]
    band = u*scale+st["flow"]*(1 if pair else -1)+.077*lane
    seam = abs(band-np.rint(band))
    tube = ~head
    sheath = (seam<.118+.089*low)&tube
    skin = (sheath*(.33+.55*go))[:,None]*c["rubber"]
    # The kick punches through the coupling. Eight beats later it splits there.
    dist = abs(d-1.5) if flip else d
    wave = (1.5 if flip else 3.)*(1-min(1.,k*1.16))-dist
    rings = (abs(wave)<.11+.12*low)&tube
    skin += (rings*max(0.,1-k*.84)*(.24+.78*go))[:,None]*c["jet"]
    # Blisters mark the hose at old cuts. In the heavier sections they
    # creep down each length in turn, then stick in the corner lacing.
    old = st["scars"][idx]
    loc = .49+.34*np.sin(1.55*t+idx*1.57) if act%2 else .11+.23*low
    scars = abs(d-idx-loc)<(.05+.12*old+.08*low)
    skin += (scars*tube*old*go)[:,None]*c["hot"]
    skin += (tube*diag*low*go*(.33+.33*e.thump))[:,None]*c["hot"]
    # Pop, then ragged showers rolling down one post and skipping across the sill.
    from_tip = d if not pair else 3-d
    sparks = abs(from_tip-(.08+1.25*a*a+.16*lane))
    grit = (grain>.56) | (lane>.0)
    skin += (tube*grit*(sparks<.17+.12*go)*max(0.,1-.63*a)*(.42+.66*go))[:,None]*c["hot"]
    skin += (tube*(sparks<.11)*(grain>.71)*e.air)[:,None]*c["core"]
    # The valve stops the flame. The cut unzips backwards from the cylinder.
    if blow:
        split = np.minimum(3.96-d,d+.16) if second else 3.96-d
        tear = 2.56*p+.07+.14*lane-split
        burnt = tube&(tear>0)
        rip = np.sin(7*d-3.14*p+lane*1.5)
        skin[burnt] *= .26
        skin += (burnt*((outer & (rip>-.75)) | (rip>.12))*blow*(.71+.28*low))[:,None]*c["hot"]
        skin += (tube*(abs(tear)<.18)*blow)[:,None]*c["core"]
        skin += (burnt*~outer*(rip<-.47)*blow*.92)[:,None]*c["jet"]
        skin += (tube*(d>3.75)*blow)[:,None]*c["core"]
        # The shut-off jolt is felt at the front coupling before the tear reaches it.
        jolt = abs(d-2.94+.3*p)
        skin += (tube*(jolt<.29)*max(0.,1-p/.81))[:,None]*c["core"]
        skin += (head*(d<-.71)*max(0.,1-p/.57))[:,None]*c["hot"]
    shade = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    skin *= shade
    rgb *= shade
    # Torch body, dark collar, luminous cone and a very short white cutting point.
    tip = (st['cut']+.065*np.sin(1.57*t))*(1-back)
    path = -d-tip
    length = (.21+.16*go+.25*note)*f.knob["oxygen"]
    jet = path/length
    flame = head & (jet>0) & (jet<1-.37*abs(lane)+.05*np.sin(21*t+7*lane))
    fire = max(0.,1-back*9)*s.hero_light
    skin += (head*(path<-.07)*(.39+.41*go)*fire)[:,None]*c["gas"]
    skin += (flame*fire*(.62+.49*note))[:,None]*c["jet"]
    skin += (flame*(jet<.26)*fire*(.42+.75*note))[:,None]*c["core"]
    if back>.01 and not blow:
        gap = 3.89*back**1.55-d
        blister = (gap>0)&(gap<.32+low*.56)&tube
        skin += (blister*(.25+.47*go)*shade)[:,None]*c["hot"]
        skin += ((abs(gap)<.13+.08*note)*s.hero_light)[:,None]*c["core"]
    rgb[i] = skin
    rgb *= min(1.,4*f.energy)
