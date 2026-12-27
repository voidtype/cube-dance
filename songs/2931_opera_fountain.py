"""The Light. A luminous water thread bends from the fly tower over the proscenium,
down a front post and into a pool at the singer's feet. Every syllable is a lens
of lilac or apricot travelling inside the moonstone thread. The bass tips the pool,
kick sends rings out of it and the snare throws a fan of spray up its other bank.
At the drop the smooth bow breaks into beads. A second bow pours in from the
other side and, on the last chorus, they run uphill and meet over the audience."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Seba & Paradox ft. Kirsty Hawkshaw - The Light", "artist": "", "bpm": 175.0, "seconds": 152}
SWATCHES = {"opal": "#c4eaff", "iris": "#9541ff", "peach": "#ff8546",
            "pool": "#4824b6", "glint": "#fff7ed"}
KNOBS = {"flow": Knob(1.,.3,2.), "beads": Knob(1.,.55,1.7)}
PADS = {"splash": Pad("fire","peach"), "uphill": Pad("toggle","iris")}


def bow(cube, path, lane, secondary):
    # Keep each elbow just once, including its diagonally laced glass.
    idx, dist = [], []
    for leg,(u,v) in enumerate(zip(path,path[1:])):
        i,t = cube.route(u,v)
        keep = ~np.isin(i,cube.corner[u]) if leg else np.ones(len(i),bool)
        idx.append(i[keep])
        dist.append(leg+t[keep])
    i = np.concatenate(idx)
    d = np.concatenate(dist)
    # The stream accelerates as it turns downwards. Each strip has a separate
    # optical path, so a patch of colour splits into a pair of smaller caustics.
    bend = np.maximum(d-2,0)
    delay = d-.35*bend*bend
    outer = (np.abs(cube.xyz[i])>1.24).sum(axis=1)
    strand = np.where(outer>=2,1.,np.where(outer==1,.64,.28)).astype(np.float32)
    main = (strand>.8) | ((strand>.55)&(lane[i]>.72))
    gain = (.57+.43*strand)*np.where((d<.85)&(strand<.8),.13,1.).astype(np.float32)
    keep = ((d<1)|(d>2.02)) if secondary else slice(None)
    return i[keep],delay[keep].astype(np.float32),strand[keep],main[keep].astype(np.float32),gain[keep]


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    floor=np.flatnonzero((y<-.81)&~cube.posts)
    shore=np.where(abs(z)>abs(x),np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    # A different reflection at each rail and a fixed scatter angle per strip.
    lane=np.empty(cube.n,np.float32)
    for section in cube.runs:
        lane[section]=cube.rng.random()
    salt=cube.rng.random(cube.n).astype(np.float32)
    spray=np.flatnonzero(cube.edges & (salt<.47))
    seeds=np.where(cube.posts,y,np.where(abs(x)<abs(z),x,z))[spray]*3.3+4*lane[spray]
    return dict(score=Score(),hero=Hero("voice",273,1060), x=x,y=y,z=z, lane=lane,
                floor=floor, shore=shore[floor], posts=np.flatnonzero(cube.posts),
                bows=[[bow(cube,path,lane,j) for path in ([2,3,7,5],[6,7,3,1])] for j in range(2)],
                spray=spray, salt=salt[spray],
                seeds=seeds, speed=.65+.76*lane[spray],
                run=0.,clock=0.,start=0,side=0,split=0.,tint=.35,sub=0.,
                notes=[],kick=9.,snap=9.,turn=0,note=9.,pitch=.5,bank=1)


def paint(rgb,i,colour,a):
    j=np.flatnonzero(a>.008)
    ii, mag=i[j],a[j].astype(np.float32,copy=False)
    for ch in range(3):
        rgb[ii,ch]+=colour[ch]*mag


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",273,1060), notes=[],kick=9.,snap=9.,run=0.,
                  split=0.,side=0,start=0,sub=0.,turn=0,note=9.,bank=1)
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, side=(s.drops-1)%2, split=1.,turn=s.drops)
    n=e.beats-st["start"]
    fan=max(0.,min(1.,(11-s.since)/3))
    go=max(s.drive,fan)
    st["clock"]+=b
    st["sub"]+=(e.rumble-st["sub"])*(1-np.exp(-b/.22))
    sub=float(st["sub"])
    step=n//8%4
    act=(n//32+st["turn"])%3
    side=st["side"] ^ (n//32%2)
    uphill=(s.drops>=4 and step in (0,3)) ^ f.pad["uphill"].active
    st["snap"]+=b
    if e.snap or f.pad["splash"].pressed:
        st.update(snap=0.,bank=-st["bank"])
    st["kick"]=0. if e.kick or s.drop else st["kick"]+b
    k,snap=st["kick"],st["snap"]
    target=max(fan,(.24,.72,.45)[act]*go if s.drops else .16*go)
    if s.togo<8:
        target=0.
    st["split"]+=(target-st["split"])*(1-np.exp(-b/1.25))
    split=float(st["split"])
    st["run"]+=b*f.knob["flow"]*(.16+.16*go+.14*sub+.08*e.thump)
    run=float(st["run"])
    st["note"]+=b
    if h.note or (h.on and st["note"]>.38 and abs(h.pitch-st["pitch"])>.17):
        st.update(note=0.,pitch=h.pitch)
        st["notes"]=st["notes"][-3:]+[[run,h.pitch]]
    st["tint"]+=(h.pitch-st["tint"])*(1-np.exp(-b/1.8))*h.shine
    x,y,z=st["x"],st["y"],st["z"]

    # The pool is measured along the pavement from the foot of the bow.
    # A full kick sends the near bank over the corner and down both sides.
    i=st["floor"]
    u=st["shore"]-(1-2*side)+float(.16*np.sin(.61*st["clock"]))
    r=np.abs(u-8*np.rint(u/8))
    breadth=.47+.86*sub+.29*np.sin(1.1*st["clock"])
    ripples=np.sin(10*r-4.9*run+3*st["lane"][i])
    depth=np.clip((breadth-r)*3.8,0,1)*(.41+.37*ripples)
    paint(rgb,i,c["pool"],depth)
    paint(rgb,i,c["iris"],(ripples>.27)*depth*(.32+.48*go))
    if k<1.76:
        gap=r-2.72*k
        ring=np.clip((.30-abs(gap))*11,0,1)*min(1.,1.76-k)
        paint(rgb,i,c["peach"],ring*(.37+.47*go))
        paint(rgb,i,c["opal"],(abs(gap)<.087)*ring*.46)
    # Snare. A fan separates by launch speed and folds back under gravity.
    i=st["posts"]
    hgt=-1+(.18+.18*sub)+.09*np.sin(3.5*run+3*x[i])
    paint(rgb,i,c["pool"],(y[i]<hgt)*(z[i]>0)*(.33+.41*go))
    if snap<2.3:
        p=snap/2.3
        rise=4*p*(1-p)*(.83+1.02*st["lane"][i])
        gap=y[i]+1-rise
        spray=np.clip((.19-abs(gap))*12,0,1)*(1-p*p)
        spray*=(x[i]*st["bank"]>0) | (z[i]>0)
        paint(rgb,i,c["peach"],spray*(.45+.45*go))
        paint(rgb,i,c["glint"],spray*(abs(gap)<.063)*.42)
    # Fine droplets are visible in the dark between the big arcs on a break.
    if split>.4:
        i=st["spray"]
        phase=st["seeds"]+run*st["speed"]
        beads=(abs(phase-np.rint(phase))<.115)&(st["salt"]<.19+.28*fan)
        paint(rgb,i,c["iris"],beads*split*(.43+.3*e.air))
    hold=.16+.84*min(1.,max(0.,s.togo/8))
    rgb*=hold*s.light
    # The voice is carried downstream. The bow separates into a string of
    # large beads, then the reflected stream catches them between the gaps.
    for j in range(2):
        secondary=max(fan,go*.63 if step==2 and s.drops else 0.)
        if j and secondary<.14:
            continue
        i,delay,strand,main,gain=st["bows"][j][side^j]
        # Two streams share a lintel. Only the main stream colours the lintel.
        weight=secondary if j else 1.
        u=2.65-delay if uphill^bool(j and act==1) else delay
        advect=u-run+.12*(1-strand)
        scale=(2.7 if step<2 else 3.8)*f.knob["beads"]
        q=advect*scale+.42*j
        bead=abs(q-np.rint(q))
        liquid=np.clip((.185+.048*sub-bead)*18,0,1)
        # Keep one unbroken filament until it breaks. The others resolve
        # into beads first, with black air between them.
        line=main*max(0.,1-1.5*split)+liquid*(.24+.76*split)
        surface=(.35+.19*np.cos(8*advect+1.84*strand)+.12*h.level)
        current=line*weight*gain
        mix=float(st["tint"])
        dye=c["peach"]*mix+c["iris"]*(1-mix)
        paint(rgb,i,dye,current*(.41+.19*go)*s.light*hold)
        paint(rgb,i,c["opal"],surface*current*(.54+.4*fan)*hold*s.light)
        if split>.3:
            paint(rgb,i,c["glint"],(bead<.08)*current*split*.54*s.light*hold)
        if j or not st["notes"]:
            continue
        # Each new lens appears above the audience, passes the elbow and then
        # sharpens into an apricot or violet rim just before it hits the water.
        for where,pitch in st["notes"]:
            age=run-where
            if age>1.95:
                continue
            gap=abs(u-(.99+age))
            near=np.flatnonzero((gap<.15+.05*pitch)&((strand>.55)|(liquid>.4)))
            ii=i[near]
            lens=np.clip((.15+.05*pitch-gap[near])*17,0,1)
            bright=lens*s.hero_light*(.24+.76*hold)*(1-split*.76*(1-liquid[near]))
            tint=c["peach"] if pitch>.42 else c["iris"]
            rgb[ii]=rgb[ii]*(1-.82*bright[:,None])+tint*bright[:,None]
            rgb[ii]+=c["glint"]*((gap[near]<.045)*bright*.67)[:,None]
    st["notes"]=[a for a in st["notes"] if run-a[0]<1.95]
    np.minimum(rgb,1.,out=rgb)
    rgb*=min(.93,.25+3*f.energy)
