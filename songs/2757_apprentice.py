"""Protege. A plain stone shaft on the left, a little gold chisel on the
right. Carasel's syllables cut the groove, snares send chips skidding down
the lintel and the bass pushes leaves out of the stone. At the drop the
carving turns under its own power and a blue fracture splits the other post.
The return of the master leaves the tool hanging still. On the second drop
the cutting runs backwards and the vines invade the master's work too.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Protege", "artist": "DJ Hybrid, Carasel", "bpm": 175.0, "seconds": 286}
SWATCHES = {"stone": "#8b919e", "honey": "#ffb000", "chisel": "#fff0ac",
            "leaf": "#ff6a00", "fault": "#1443ff", "ice": "#69bfff"}
KNOBS = {"twist": Knob(1., .5, 1.6), "leaves": Knob(1., .15, 1.75)}
PADS = {"carve": Pad("fire", "chisel"), "split": Pad("fire", "fault")}


def setup(cube):
    x,y,z = cube.xyz.T
    i = np.flatnonzero(cube.posts)
    # Actual azimuth around the section of the truss. Adjacent strips on
    # a column show different portions of the same carved line.
    xx,zz = abs(x[i]),abs(z[i])
    angle = np.arctan2(zz-(zz.max()+zz.min())*.5,xx-(xx.max()+xx.min())*.5)/(2*np.pi)
    v = (y[i]-y[i].min())/np.ptp(y[i])
    j = np.flatnonzero(cube.rails)
    across = abs(x[j])<abs(z[j])
    u = np.where(across,x[j],z[j])
    u = u/abs(u).max()
    q = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("voice",300,1120), posts=i, v=v, angle=angle,
                right=x[i]>0, near=z[i]>0, rails=j, u=u, top=y[j]>0,
                across=across, lintel=across & (z[j]>0), chaff=cube.rng.random(j.size).astype(np.float32),
                corners=q, cap=y[q]>0, pupil=x[q]>0, close=z[q]>0, cross=cube.diagonals[q],
                kick=9., snap=9., tap=9., cut=.12, tool=.12, pitch=.3,
                age=99., split=99., step=0, turn=0., move=0., low=0., start=0, visit=0)


def lay(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += colour*amount[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",300,1120), kick=9., snap=9., tap=9.,
                  cut=.12, tool=.12, pitch=.3, age=99., split=99., step=0, turn=0.,
                  move=0., low=0., start=0, visit=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, age=0., visit=s.drops, turn=0., move=0., cut=1.)
        if f.track and f.track.phrase:
            pp = f.track.phrases
            st["visit"] = max(s.drops,sum(p.kind=="chorus" and (not n or pp[n-1].kind!="chorus")
                              for n,p in enumerate(pp) if p.time <= (f.track.elapsed or 0)+.3*s.span))
    else:
        st["age"] += dt
    age,n = st["age"],e.beats-st["start"]
    second = st["visit"]>1
    surge = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,surge)
    dance = max(surge,s.storm if s.drops and s.calm<4 else 0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["split"] = 0. if s.drop or f.pad["split"].pressed else st["split"]+dt
    st["tap"] += dt
    act = (s.scene+second)%4
    answer = n//8%2
    if h.note or f.pad["carve"].pressed or (h.on and st["tap"]>.31 and abs(h.pitch-st["pitch"])>.16):
        st["step"] += 1
        st.update(tap=0., pitch=h.pitch)
        st["cut"] = min(1.,st["cut"]+.043)
        st["tool"] = (.12+.76*h.pitch) if dance>.55 else min(.94, st["cut"])
        if dance<=.55 and st["cut"]>=.98:
            # Return down the completed groove, nicking leaves into it.
            tooth = st["step"]%12
            st["tool"] = .11+.125*abs(tooth-6)+.08*h.pitch
        if f.pad["carve"].pressed:
            st["tool"] = (st["step"]%5+1)/6
        st["move"] += .24 if answer else .15
    if s.calm>5:
        st["cut"] = max(.16,st["cut"]-.049*dt)
    st["low"] += (min(1.,1.38*e.rumble)-st["low"])*(1-np.exp(-dt/.12))
    low,k,a = st["low"],st["kick"],st["snap"]
    if e.kick:
        st["move"] += .19*go
    twist = st["move"]*(1-np.exp(-dt/.13))
    st["move"] -= twist
    direction = -1 if (n//16%2)^second else 1
    st["turn"] += direction*f.knob["twist"]*(twist+dt*(.055+.18*go+.32*dance))
    rot = st["turn"]
    chip = max(0.,1.-a/1.2)
    blow = np.exp(-k/.47)
    tap = np.exp(-st["tap"]/.55)
    fissure = max(0.,1-st["split"]/3.)
    # Capitals and plinths. The old post stays rectangular as the new
    # one flowers through the diagonal lacing on each hit.
    q,cap,pupil,front = st["corners"],st["cap"],st["pupil"],st["close"]
    cross = st["cross"]
    young = pupil & front
    old = ~pupil & front
    lay(rgb,q,c["stone"],old*(~cross)*(.39+.24*blow)*(1-dance))
    lay(rgb,q,c["honey"],young*(cross==cap)*(.36+.42*low+.18*go))
    lay(rgb,q,c["leaf"],young*(cross!=cap)*(.68*blow+.46*chip)*go)
    lay(rgb,q,c["fault"],old*(cross!=cap)*max(dance,fissure)*(.54+.42*low))
    lay(rgb,q,c["ice"],old*cross*(cap==(answer==1))*chip*go*.72)
    lay(rgb,q,c["honey"],(~front)*cross*(cap==pupil)*surge*.55)
    # Floor stones lock into place in opposing ranks on the kick. The
    # top frieze echoes the rotation of the cut, swelling on the bass.
    j,u,top = st["rails"],st["u"],st["top"]
    view = st["lintel"]
    rel = (1.-u)*.5
    blocks = abs(u*2.5-np.rint(u*2.5))
    wedge = abs(abs(u)-min(1.,1.28*k))<.28
    weight = np.where(view,1.,np.where(~st["across"] & (u>-.25),.66*go,0.))
    floor = (~top)*weight
    lay(rgb,j,c["leaf"],floor*wedge*max(0.,1-k)*go)
    lay(rgb,j,c["stone"],floor*(blocks<.13)*(.47+.31*blow)*(1-.65*dance))
    lay(rgb,j,c["fault"],floor*(blocks<.18+.09*low)*(u<0)*dance)
    leaf = u*(2 if act<2 else 3)+rot*.48
    rib = abs(leaf-np.rint(leaf))
    reach = .115*st["step"] if not s.drops else 1.
    carving = top & (rel<reach) & (rib<(.044+.117*low)*f.knob["leaves"])
    if second and dance>.5:
        # A jagged seam runs out from the master, severing the frieze.
        crack = view & top & (u<min(.86,age*.93-1.+.21*low))
        carving &= ~crack
        lay(rgb,j,c["fault"],crack*(rib>.19)*(.68+.24*low))
        lay(rgb,j,c["ice"],crack*(rib>.39)*(.41+.22*blow))
    lay(rgb,j,c["honey"],carving*weight*(.44+.38*go+.18*surge))
    # Snare flings two sizes of chip, first across the front and then
    # round the return. A few bits of dust hang behind the larger flakes.
    path = np.where(answer,1-rel,rel)
    lag = a*1.34-path-.18*st["chaff"]
    shard = (abs(lag)<.145) | ((lag>.15)&(lag<.41)&(st["chaff"]>.73))
    lay(rgb,j,c["chisel"],top*shard*weight*chip*(.48+.45*go))
    # The cut is a true spiral. Leaf pairs bulge on opposite sides of
    # each groove, opening wider as the bass rolls through.
    i,v,angle = st["posts"],st["v"],st["angle"]
    near,right = st["near"],st["right"]
    loops = 4 if dance>.5 else 1+int(st["cut"]*2.6)
    u = v*loops-angle-rot
    if act==3:
        u = abs(v-.5)*loops-angle-rot
    thread = abs(u-np.rint(u))
    buds = np.sin(2*np.pi*(v*2+angle+rot*.29))
    stem = thread<.092+.053*low+.053*dance
    foliage = (thread>.2)&(thread<.2+.22*st["low"]*f.knob["leaves"]) & (buds>.04)
    depth = np.where(near,1.,.58*dance)
    cut = right & (v<st["cut"]+.05)
    if second and dance>.5:
        cut |= (~right) & (v<min(.82,age*.13)) & (thread<.17)
    lay(rgb,i,c["honey"],cut*stem*depth*(.76+.25*go))
    lay(rgb,i,c["leaf"],cut*foliage*depth*(.52+.41*low))
    # The master returns. The crack opens on alternating strips all
    # the way down, then the pieces slip past each other with each kick.
    split = max(fissure,dance)
    fall = min(1.,st["split"]*.84)
    fault = (1-v < fall+.08) & (~right)
    shift = np.floor(v*7+.28*angle+blow*.54+rot*.21)
    broken = ((shift.astype(int)%2)==(angle>0))
    steady = (~right)&near&(angle>0)
    lay(rgb,i,c["stone"],steady*(.31+.17*low)*(1-split))
    lay(rgb,i,c["fault"],fault*broken*depth*split*(.71+.32*low))
    edge = abs(1.-v-fall)<.13
    lay(rgb,i,c["ice"],edge*(~right)*depth*fissure)
    skid = abs(v-(1.-min(1.,k*1.36)))<.16
    lay(rgb,i,c["ice"],skid*(~right)*depth*go*max(0.,1-k))
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # Hammer and chisel. A sharp square on the working height and a
    # short second stroke that jumps off the post on every syllable.
    gap = abs(v-st["tool"])
    head = (gap<.09+.038*low) & near & right
    dust = (abs(gap-.43*(1-tap))<.043)&right&near
    lay(rgb,i,c["chisel"],head*(.41+.43*tap+.16*h.level)*s.hero_light)
    lay(rgb,i,c["honey"],dust*tap*s.hero_light)
    np.minimum(rgb,np.array([1.,.64,.98],np.float32),out=rgb)
    rgb *= min(1.,.14+3*f.energy)
