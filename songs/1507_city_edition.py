"""The City Life late edition. A proof creeps out of the left roller and folds
overhead. A pitched coral stop-press bell catches it between headlines.
The first drop sends the whole web hurtling through the press, a quire blown
out on each snare. The second prints from the opposite end in negative and
the final edition opens into a centrefold, printed from both sides at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "City Life", "artist": "Logistics", "bpm": 174.0, "seconds": 271}
SWATCHES = {"paper": "#dce9ff", "print": "#555eac", "bell": "#ff3758", "ink": "#31259c",
            "fold": "#ff9b87"}
KNOBS = {"feed": Knob(1.,.25,1.8), "column": Knob(1.,.5,1.45)}
PADS = {"stop press": Pad("hold","bell"), "extra": Pad("fire","paper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    run = np.flatnonzero((z>.7)&(cube.posts|cube.corners|(cube.rails&(y>0)&(abs(x)<abs(z)))))
    post = cube.posts | (cube.corners & (np.abs(y)<np.abs(x)))
    u = np.where(post | (y<0), np.where(x<0,1+y,5-y), 3+x)
    base = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0)&(abs(x)>=abs(z)))
    back = np.flatnonzero(cube.posts & (z<0))
    # A bundle exits right, skirts the floor and meets the next one.
    out = np.where(abs(x)<abs(z),np.where(z>0,1-x,5+x),np.where(x>0,z-1,3-z))
    return dict(hero=Hero("lead",305,1080),score=Score(),run=run,base=base,roof=roof,back=back,
                u=u[run], ribbon=(z[run]>.90), diag=cube.diagonals[run], edge=x[run],
                out=out[base], front=z[base]>.72, cyl=z[roof], flank=np.sign(x[roof]),
                stack=y[back], half=np.sign(x[back]), rolls=0., kick=9., cut=9., note=9.,
                page=0,verse=0,start=0,star=2.,pitch=.5, fling=9.)


def lay(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",305,1080),rolls=0.,kick=9.,cut=9.,note=9.,fling=9.,page=0,verse=0,start=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,rolls=0.,verse=s.drops)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12) or s.drops
    n = e.beats-st["start"]
    flip = n//8%2
    spread = n//16%2
    rush = min(1.,max(0.,(10-s.since)/2))
    go = max(rush,s.drive)
    press = s.storm>.55 and s.drops>0
    reverse = st["verse"]==2
    centre = st["verse"]>=3 and press
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["cut"] = 0. if e.snap else st["cut"]+b
    st["fling"] = 0. if e.snap or s.drop or f.pad["extra"].pressed else st["fling"]+b
    st["note"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.13 and st["note"]>.24):
        st.update(note=0.,pitch=h.pitch,page=st["page"]+1)
        # Pitch addresses the bell along the rim, from low on a post to
        # dead centre on top. Consecutive strikes alternate the ends.
        st["star"] = 3+(1 if st["page"]%2 else -1)*(2.57-2.32*h.pitch)
    stop = f.pad["stop press"].held
    ring = max(float(stop),np.exp(-st["note"]/.49))
    halt = stop or (st["note"]<(.085 if press else .23))
    k,a = st["kick"],st["cut"]
    gear = (.32,.54,.39,.65)[s.scene%4]
    if not halt:
        st["rolls"] += b*f.knob["feed"]*(.095+gear*go+.29*e.thump+.25*press)
    feed = st["rolls"]
    i,u = st["run"],st["u"]
    where = 6-u if reverse else u
    if centre:
        where = 3-abs(u-3)
    # Wide margins, a blank masthead cut across all lanes and two
    # differently justified text columns. The bass widens the ink bars.
    length = (2.06,1.61,2.46,1.84)[(s.scene+int(spread))%4]
    p = (where-feed)/length
    p -= np.floor(p)
    line = p+.021*st["ribbon"]*(1-2*flip)
    text = line*(9 if spread else 7)
    ink = abs(text-np.rint(text))<(.105+.115*e.rumble)*f.knob["column"]
    heading = (p>.065)&(p<.235)
    blank = (p>.29)&(p<.395+.07*e.rumble)
    body = (p<.80+.085*rush)&(p>.04)&~blank&~st["diag"]
    white = body & (~ink | heading)
    grey = body & ink & ~heading
    if reverse and press:
        white,grey = grey|(heading&body),white&~heading
    gap = abs(text-np.rint(text))
    grey &= gap>.108 if not (reverse and press) else gap<.34
    if not press and not s.drops and s.opened<16:
        body_end = min(6.,2.4+feed)
        white &= u<body_end
        grey &= u<body_end
    strength = (.32+.30*go+.36*rush)*(.90+.1*st["ribbon"])
    lay(rgb,i,c["paper"],white*strength)
    lay(rgb,i,c["print"],grey*(.44+.33*go))
    lay(rgb,i,c["ink"],st["diag"]*(p<.50)*(.4+.53*e.rumble))
    # The kick swings the roller from the back of the machine into
    # the web. The snare slices across the roof and ejects folded pages.
    j = st["roof"]
    gap = abs(st["cyl"]+1-3.25*k)
    lay(rgb,j,c["bell"],(gap<.45)*go*(k<.9))
    lay(rgb,j,c["print"],(abs(st["cyl"]-.29*st["flank"])<.12+.16*e.rumble)*(.35+.46*go))
    cut = abs((u-3)*(1-2*flip)+1.33-4.05*a)
    lay(rgb,i,c["bell"],(cut<.42)*go*(a<.7))
    lay(rgb,i,c["fold"],(cut<.13)*go*(a<.7))
    j,v = st["base"],st["out"]
    if reverse:
        v = 2-v
    if centre:
        v = 1-abs(v-1)
    low = st["front"]
    at = st["fling"]
    fly = 3.56*at-v
    pages = ((fly>0)&(fly<.56)) | ((fly>.68)&(fly<.84)) | ((fly>.94)&(fly<1.04))
    lay(rgb,j,c["paper"],pages*(.32+.68*low)*(v>-.28)*min(1.,max(0.,1.84-at))*(.64+.34*go))
    # Inky pools race inwards beneath the press, squeezed on the kick.
    pool = abs(abs(v-1)-(.17+.64*e.rumble-.29*e.thump))
    lay(rgb,j,c["ink"],(pool<.125+.095*e.rumble)*low*(.55+.45*go))
    lay(rgb,j,c["bell"],(abs(v-1)<.82*e.thump)*low*go)
    if press:
        j = st["back"]
        size = .17+.17*(n%4)+.31*rush
        pile = (st["stack"]<size-.82)&(np.sin(22*st["stack"]+st["half"]*flip)>0)
        lay(rgb,j,c["print"],pile*(.44+.43*go))
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*(1-.32*ring)
    # A solid coral banner with a thin salmon rule. Break the paper
    # on both sides of it so it reads as a single stop-press signal.
    d = abs(u-st["star"])
    if s.since<1.4:
        d = abs(abs(u-3)-2.11*s.since) if not reverse else abs(abs(u-3)-2.91+2.11*s.since)
        ring = 1.
    elif centre or spread and press:
        d = np.minimum(d,abs(u-6+st["star"]))
    wide = .20+.24*ring+.10*h.level+.12*rush
    active = (d<wide+.12)
    rgb[i[active]] *= 1-.97*ring
    lay(rgb,i,c["bell"],(d<wide)*(.35+.82*ring+.23*h.level)*s.hero_light)
    lay(rgb,i,c["fold"],(abs(d-wide-.086)<.032)*ring*s.hero_light)
    rgb *= min(1.,.14+3.5*f.energy)
