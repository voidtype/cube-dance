"""A survey plane over Forgotten Fields. Each clear tone exposes a strip of
blue stubble and leaves a luminous green crop mark where a hedge used to be.
In the break only isolated stretches survive. At the drop the separate
hedges join into a map with pairs of ivory gateposts. Kick opens the gates,
snare folds a field back and bass pushes out fresh furrows. The next pass
turns the map on its side. The last reveals two sets of boundaries at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Forgotten Fields", "artist": "Mitekiss/Counter Culture", "bpm": 172.0, "seconds": 265}
SWATCHES = {"furrow":"#0054de", "hedge":"#00df76", "plane":"#ffe86b",
            "chalk":"#e1fff2", "ditch":"#008d85"}
KNOBS = {"altitude":Knob(1.,.5,1.7), "gates":Knob(1.,.48,1.65)}
PADS = {"survey":Pad("fire","plane"), "replant":Pad("hold","hedge")}


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    # Project onto the four survey legs. Corners belong to the leg the
    # plane is closest to, so the exposure continues right round the bend.
    m = np.maximum(abs(x),abs(y))+.0001
    u,v = x/m,y/m
    path = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,
                    np.where(v<=-abs(u),5-u,7+v)))*.5
    i = np.flatnonzero(z>.74)
    axis = np.argmin(abs(p),axis=1)
    along = np.choose(axis,(x,y,z))
    face = axis!=2
    edge = np.where(face, np.where(axis==0, (y<0)*2,1+2*(x<0)),4+(x<0)+2*(y<0))
    # Each parcel has a gate offset from its centre. On the truss the
    # inner chord carries the new plough lines and the outer one the hedge.
    outside = np.sum(abs(p),axis=1)-abs(along)>1.86
    return dict(score=Score(), hero=Hero("lead",323,780), x=x,y=y,z=z,
                axis=axis, along=along, edge=edge, face=face,
                outer=outside, front=i, path=path[i], lace=cube.diagonals,
                priority=np.where(z>.74,1.,np.where(face,.10,.39)).astype(np.float32),
                diagonal=(x*y>0), near=z>.73, flank=axis==2,
                blades=(x*.5+y*.5+.27*z,x*.5-y*.5+.27*z),
                offset=np.array([-.27,.32,.08,-.19,.29,-.32,.17,-.23],np.float32),
                time=0., turn=.18, wind=0., note=8., pitch=.48, side=0,
                kick=8., snap=8., run=0., start=0, passno=0, mapage=99.,
                bass=0., photo=np.zeros(8,np.float32), negatives=[])


def stamp(rgb,c,a,i=None):
    j = np.flatnonzero(a>.01)
    if j.size:
        k = j if i is None else i[j]
        v = a[j].astype(np.float32)
        for n in range(3):
            rgb[k,n] += c[n]*v


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",323,780),time=0.,turn=.18,wind=0.,note=8.,
                  kick=8.,snap=8.,start=0,passno=0,mapage=99.,negatives=[],bass=0.,run=0.)
        st["photo"].fill(0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    if s.drop:
        st.update(start=e.beats,passno=s.drops,turn=.02)
        if f.track and f.track.phrase:
            st["passno"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.11)
    if s.drop or f.pad["survey"].pressed:
        st["mapage"] = 0.
        st["photo"][:] = 1.
    age = st["mapage"]
    st["mapage"] += b
    number = st["passno"]
    n = e.beats-st["start"]
    mirror, cross = n//8%2, n//16%2
    act = (s.scene+number)%4
    fan = max(0.,min(1.,(12-age)/3))
    go = max(s.drive,.67*e.drive,fan)
    found = max(fan,float(f.pad["replant"].held),.75*s.storm if number else 0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["side"] ^= 1
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.17))
    bass = st["bass"]
    st["run"] += b*(.11+.47*bass)*(-1 if mirror else 1)
    # One shutter release per new tone. Each negative stays at its own
    # position on the ground, even after the plane has banked away.
    st["note"] += b
    st["photo"] *= np.exp(-b/(4.5+3*found))
    st["wind"] *= np.exp(-b/.32)
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.17 and st["note"]>.33):
        st.update(note=0.,pitch=h.pitch,wind=1.)
        j = int(st["turn"])%4
        st["photo"][j] = 1.
        st["photo"][4+j] = .85
        st["negatives"] = st["negatives"][-2:]+[[st["turn"],0.,h.pitch]]
    way = -1 if number==2 or (act==3 and cross) else 1
    st["turn"] = (st["turn"] + way*b*(.062+.14*go+.24*st["wind"]+.08*fan))%4
    edge,along = st["edge"],st["along"]
    depth = st["priority"]
    flank = st["flank"]
    near = st["near"]
    # Blue plough lines across each half-field. The rows bend through the
    # old hedges as the low end rolls over them. Keep the gate gaps clear.
    offset = np.roll(st["offset"],2 if number==2 else act)
    centre = offset[edge]*(1-2*mirror)
    dist = abs(along-centre)
    sweep = (1-min(1.,st["kick"]*1.48))**2
    gap = (.09+.30*sweep+.06*bass)*f.knob["gates"]
    gate = dist-gap
    rows = (dist if cross else along)*(2.1+.44*act)+st["run"] + st["y"]*.19
    rows -= np.floor(rows)
    ridge = (rows<.10+.09*bass)*(gate>.045)
    weight = (.32+.48*go)*depth
    stamp(rgb,c["furrow"],ridge*weight*(.55+.45*(~st["outer"])))
    # Every clap folds back a different field. Two blades cut on opposite
    # diagonals when the second map appears.
    blade = st["blades"][st["side"]]
    if number>=2 and cross:
        blade = 2*abs(blade)-1
    cut = abs(blade+1.05-2.32*min(1.,st["snap"]*1.21))
    stamp(rgb,c["ditch"],(cut<.20)*max(0.,1-st["snap"])*go*depth)
    stamp(rgb,c["chalk"],(cut<.065)*max(0.,1-st["snap"])*go*depth)
    # Broken Ls grow out from the field corners. The first survey closes
    # them across the top first, the next closes the vertical pair first.
    photo = st["photo"][edge]
    main = (st["axis"]==(number==2))
    delay = np.where(main,.0,.73) + .55*(1-st["z"])
    fill = np.clip(1.35+age*.84-delay-abs(along)*.42,0,1) if age<3 else 1.
    reach = (.11+.10*go+.19*photo+.14*bass)*(1-found)+found*fill*1.13
    field = (1-abs(along)<reach)&(gate>.075)
    thick = st["outer"]|st["lace"]|(photo>.67)
    if number>=3 and found>.56:
        thick |= (rows<.32)&(st["y"]<0)
    surveyed = (st["diagonal"]==bool(mirror)) | (photo>.58) | (found>.53)
    hedge = field & thick & surveyed & (~flank | (st["z"]>.36))
    power = (.32+.22*go+.58*found+.17*photo)*depth
    stamp(rgb,c["hedge"],hedge*power)
    # Kick hinges the two leaves apart and lights the gateposts.
    posts = (abs(gate)<.048+.029*sweep)&near&((st["axis"]==cross)|(found>.53)|(photo>.46))
    stamp(rgb,c["chalk"],posts*(.36+.32*go+.28*sweep))
    stamp(rgb,c["hedge"],(abs(gate+.08)<.063)*sweep*depth*go)
    rgb *= s.light*(.16+.84*np.clip(s.togo/8,0,1))*(1-.19*h.level)
    i,path = st["front"],st["path"]
    for pic in st["negatives"]:
        pic[1] += b
        delta = abs(path-pic[0])
        r = np.minimum(delta,4-delta)
        exposed = abs(r-.09-.32*min(1.,pic[1])) < .077+.067*pic[2]
        stamp(rgb,c["hedge"],exposed*max(0.,1-pic[1]/2.36)*s.hero_light,i)
    # Long yellow wings, bright cabin, a dark gap before the short tail.
    # The shutter spreads the wings, revealing the older ground underneath.
    d = (st["turn"]-path)*way
    d -= 4*np.rint(d*.25)
    beat = max(h.level,st["wind"])
    wings = (.095+.092*beat+.06*st["pitch"])*f.knob["altitude"]
    body = abs(d)<wings
    tail = abs(d-wings-.115)<.045
    rgb[i[(d>-wings-.04)&(d<wings+.19)]] *= .075
    stamp(rgb,c["plane"],(body|tail)*(.78+.27*beat)*s.hero_light,i)
    stamp(rgb,c["chalk"],(abs(d)<.041+.051*beat)*s.hero_light,i)
    rgb *= min(1.,.19+3.6*f.energy)
