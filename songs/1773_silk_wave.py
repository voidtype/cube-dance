"""Wind through corn silk. Separate green filaments hang at different lengths
from the top of the frame. A pitched sound catches pollen on one tuft and
a lemon bead slips down the wet silk to set a kernel of orange gold.
The kick bucks the stalks, the low growl fattens the kernels and snare gusts
strip pollen off the tassels. At the chorus the field rolls over in one wave,
every thread runs together and the cobs ripen from the ground up. After
the still air of the break the heads nod against each other, shedding grain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Silk Wave", "artist": "KOAN Sound", "bpm": 176.0, "seconds": 272}
SWATCHES = {"leaf": "#008843", "silk": "#77ff91", "grain": "#ff9209",
            "pollen": "#ffed4c", "dew": "#ffffc2"}
KNOBS = {"breeze": Knob(1., .25, 2.), "cob size": Knob(1., .45, 1.4)}
PADS = {"pollinate": Pad("fire","pollen"), "harvest": Pad("hold","grain")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Each real strip is a separate strand, with its own curl and flight time.
    stem = np.flatnonzero(cube.posts)
    top = np.flatnonzero((y > .75) & ~cube.posts)
    root = np.flatnonzero((y < -.75) & ~cube.posts)
    lane = g.lane.astype(np.float32)
    bank = ((x[stem]>0)*2 + (lane[stem]>.50) + (z[stem]<0)*4).astype(int)
    u = np.where(abs(x)<abs(z),x,z)
    # Wrap the tassels round the top front corners onto the two depth rails.
    arc = np.where(abs(x)<abs(z),x,np.sign(x)*(2-z))
    return dict(score=Score(), hero=Hero("lead",325,1120), g=g, stem=stem,
                y=g.up[stem], phase=6.283*lane[stem], bank=bank,
                left=np.sign(x[stem]), lane=lane, arc=arc[top], top=top,
                root=root, u=u[root], rear=z[stem]<0,
                time=0., wind=0., lift=9., puff=9., gust=9., start=0,
                age=np.full(8,20.,np.float32), ripe=np.zeros(8,np.float32),
                note=0, last=.5, wait=9., direction=1., growth=0., after=np.zeros((cube.n,3),np.float32))


def light(rgb,i,tone,a):
    j = np.flatnonzero(a>.018)
    if j.size:
        rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    st,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        st["age"][:] = 20.
        st["ripe"][:] = 0.
        st['after'].fill(0.)
        st.update(lift=9.,puff=9.,gust=9.,start=0,note=0,wait=9.,growth=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b,g = s.ear,f.dt/s.span,st["g"]
    st["time"] += b
    for key in ("lift","puff","gust","wait"):
        st[key] += b
    if s.drop:
        st.update(start=e.beats,growth=0.)
    if e.kick or s.drop:
        st["lift"] = 0.
    if e.snap or s.drop:
        st["puff"] = 0.
        st["direction"] *= -1
    n = e.beats-st["start"]
    turn = 1 if (n//8)%2 else -1
    duet = n//16%2
    act = (n//32+int(s.drops>0))%3
    crest = min(1., max(0.,(12-s.since)/3))
    go = max(s.drive,crest)
    bass = min(1.,1.13*e.rumble)
    st["wind"] += b*k["breeze"]*(.26+.43*go+.36*bass)
    wind = st["wind"]
    # On the return of the drums after the chorus the husks open downwards.
    picking = f.pad["harvest"].held or (s.drops and s.since>36 and go>.46 and act!=1)
    st["growth"] += ((.17+.44*go+.22*float(bool(s.drops)))-st["growth"])*(1-np.exp(-b/4))
    age,ripe = st["age"],st["ripe"]
    age += b
    ripe *= np.exp(-b/(3. if picking else 8.))
    ripe[(age>=.81)&(age<.81+b)] = 1.
    if h.note or (h.on and st["wait"]>.27 and abs(h.pitch-st["last"])>.16):
        st.update(wait=0.,last=h.pitch,note=st["note"]+1)
        which = (st["note"]%2)*2+int(h.pitch>.4)
        age[which] = 0.
        if duet or go>.6:
            age[which+4] = -.21
        if act==2 and go>.5:
            age[which^3] = -.13
    if s.drop or f.pad["pollinate"].pressed:
        st["gust"] = 0.
        age[:] = np.array([0.,-.09,-.19,-.25,-.44,-.56,-.65,-.77])
    elif crest and e.beat and n%2==0:
        age[::2] = 0.
        age[1::2] = -.28
    # Tassels bend together in the wind, narrow to their tips, and blow apart.
    i,a = st["top"],st["arc"]
    lane = st["lane"][i]
    bow = .29*np.sin(wind+4*lane)+.2*np.sin(.37*wind-2*lane)
    centre = .79+.26*np.sin(.54*wind)
    gap = abs(abs(a+bow)-centre)
    plume = np.clip((.39+.14*go-gap)*3,0,1)
    front = (g.z[i]>.45)
    light(rgb,i,c["leaf"],plume*front*(.7+.28*bass))
    light(rgb,i,c["silk"],plume*(lane<.36)*front*(.56+.37*h.level))
    # A gust starts at one end of the lintel and shakes the other a beat later.
    flow = a*st["direction"]+1.62-3.45*st["puff"]
    dust = (g.grain[i]>.43-.25*crest)*np.clip(1.35-abs(flow)*1.45,0,1)
    light(rgb,i,c["pollen"],dust*(.49+.30*go)*front)
    if crest:
        light(rgb,i,c["grain"],(abs(np.sin(6*a+wind+lane*3))<.51)*crest*(g.z[i]>-.5))
    # Stalks. The tall ones bow first, the low ones follow. A beat kicks a
    # fold up a leaf, leaving the next section exposed to the light.
    i,y,p,bank = st["stem"],st["y"],st["phase"],st["bank"]
    rear = st["rear"]
    lean = st["left"]*(1.4 if duet else .38)
    wave = np.sin(wind+lean+p*.42)
    silk_end = .58+.14*wave+.109*np.cos(p+.47*wind)-.14*go
    strand = np.clip((y-silk_end)*6+.3,0,1)
    depth = np.where(rear, (.16+.42*go)*((st["left"]==turn) | (crest>.1)), 1.)
    # As the cobs fill, the silk draws back to reveal the new rows.
    strand *= np.clip(1.-crest*min(1.,st["gust"]/4)*(1.34-y*.65),0,1)
    sheen = np.clip(.6+.46*np.cos(7*y+p+wind),0,1)
    light(rgb,i,c["leaf"],strand*depth*(.49+.54*sheen))
    light(rgb,i,c["silk"],strand*sheen*depth*(.43+.23*h.shine)*(p<4.2))
    lift = st["lift"]
    fold = y-1.44*lift+.08*wave
    light(rgb,i,c["silk"],np.clip((.175-abs(fold))*8,0,1)*(~rear)*(.32+.48*go))
    # Gold kernels grow in staggered rows, dark furrows between. Only the
    # threads struck by a bead can ripen right to the tip outside the chorus.
    row = 7.5*y+.42*np.sin(p)+.24*wave
    full = .115+.11*bass+.067*ripe[bank]+.05*crest
    tall = st["growth"]*(.36+.26*bass+.38*ripe[bank])
    if crest or st["gust"]<6:
        rise = min(1.,st["gust"]/4)
        tall = np.maximum(tall,.13+.75*rise-.095*st["left"]*turn)
    height = y if not picking else y+.19*(1+np.sin(wind+lean))
    grain = (height<tall)*(abs(row-np.rint(row))<full*k["cob size"])
    light(rgb,i,c["grain"],grain*depth*(.49+.5*go+.25*crest))
    light(rgb,i,c["pollen"],grain*depth*ripe[bank]*.24)
    # Husks at ground level split from the centre under the weight of the sub.
    j,u = st["root"],st["u"]
    q = abs(u)-.18-.47*bass-.11*np.sin(.7*wind+st["lane"][j]*4)
    close = (g.z[j]>.74) | ((g.z[j]>-.54)&(g.x[j]*turn>0))
    leaf = np.clip((.27-abs(q))*7,0,1)*close
    light(rgb,j,c["leaf"],leaf*(.6+.65*go))
    light(rgb,j,c["grain"],(abs(q)<.093)*close*(.26+.73*go))
    if crest or picking:
        seeds = abs(np.sin(12*u+wind+3*st["lane"][j]))<.52
        light(rgb,j,c["grain"],seeds*(.51+.48*crest)*(g.z[j]>-.6))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/9)))*(1-.18*h.shine)
    # The head of each bead is almost white with a long fine lemon tail.
    t = age[bank]*(1+.08*np.sin(p))
    d = y-(.96-.78*t**2)
    bead = np.clip(1-abs(d)/.13,0,1)*(t>=0)*(t<1.17)
    tail = np.clip(1-d/.36,0,1)*(d>0)*(t>=0)*(t<1.23)
    light(rgb,i,c["pollen"],np.maximum(bead,tail*.71)*s.hero_light*np.where(rear,.36,1.))
    light(rgb,i,c["dew"],bead*s.hero_light*(~rear))
    rgb *= min(1.,.22+f.energy*3.4)
    # Filaments retain a little light between successive shakes.
    np.minimum(rgb,1.,out=rgb)
    after = st["after"]
    after += (rgb-after)*(1-np.exp(-b/.18))
    rgb *= .40
    rgb += .60*after
