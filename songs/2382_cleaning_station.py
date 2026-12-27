"""A grouper holds its mouth wide for a red and white cleaner shrimp. Its bassy
cheeks swell, the gills fan on the snare, and Lizzie's voice flicks the shrimp
from tooth to tooth. The jaws shut over it before the drop. Eight dancers shoot
out, bow together, then take turns. On the next launch they go sideways along
the lips and out through the gills before curling back onto the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Blast Off!", "artist": "Lazy Rich & Hirshee feat. Lizzie Curious", "bpm": 128.0, "seconds": 396}
SWATCHES = {"scale": "#24867b", "lip": "#44e4ae", "shell": "#ff1b14", "silk": "#fff3dc"}
KNOBS = {"gape": Knob(1., .5, 1.45), "feelers": Knob(1., .35, 1.65)}
PADS = {"leap": Pad("fire", "silk"), "bow": Pad("hold", "shell")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # Each of eight corners owns half of each beam touching it.
    axis = np.abs(cube.xyz).argmin(1)
    post, lip, gill = [np.flatnonzero((axis == i) & cube.edges) for i in (1, 0, 2)]
    limbs = []
    for i, u, v in ((post,y,z), (lip,x,y), (gill,z,x)):
        limbs.append((i, 1-np.abs(u[i]), (abs(v[i])>1.15), (z[i]>0)))
    # Clockwise distance from the middle of the upper lip around the mouth.
    j = np.flatnonzero((z>.95) & (axis!=2) & cube.edges)
    arc = np.where(axis==0, np.where(y>0,x,4-x), np.where(x>0,2-y,6+y))
    return dict(hero=Hero("voice",290,840), score=Score(), x=x, y=y, z=z, limbs=limbs,
                front=j, arc=arc[j], trim=np.flatnonzero(cube.corners), cross=cube.diagonals,
                t=0., click=9., clap=9., leap=9., step=0, target=0., origin=0, bass=0., cast=0)


def add(rgb,i,colour,level):
    on = np.flatnonzero(level>.012)
    rgb[i[on]] += colour*level[on,None]


def render(f,rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(click=9., clap=9., leap=9., step=0, bass=0., cast=0, hero=Hero("voice",290,840))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st.update(origin=e.beats,cast=s.drops)
        if f.track and f.track.phrase:
            st["cast"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.07)
    n = e.beats-st["origin"]
    st["t"] += b
    st["click"] = 0. if e.kick or s.drop else st["click"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.13))
    kick, snap, low = st["click"], st["clap"], st["bass"]
    st["leap"] += b
    if h.note or f.pad["leap"].pressed or s.drop:
        st["step"] += 1
        tooth = (0, 2, 1, 3, 5, 4, 6, 7)[st["step"]%8]
        st.update(leap=0.,target=tooth+.42*(h.pitch-.5))
    t, age = st["t"], st["leap"]
    solo = max(h.level,np.exp(-age/.44))
    launch = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive,launch)
    crowd = max(launch, s.storm if s.drops else 0.)
    close = max(0.,min(1., 1-s.togo/8))
    x,y,z = st["x"],st["y"],st["z"]
    # A heavy jaw. The green line retreats towards the corners on each kick,
    # leaving only the hooked tips and the outer row of teeth visible.
    i, d, outside, near = st["limbs"][0]
    gap = (.30+.52*np.exp(-kick/.28)+.17*np.sin(t*.9))*f.knob["gape"]*(1-close)
    cheek = (abs(abs(y[i])-gap)<.09+.14*low) | ((abs(y[i])>gap) & outside)
    edge = abs(abs(y[i])-gap)<.065+.07*e.thump
    add(rgb,i,c["scale"],(cheek*(.52+.45*low)*near))
    add(rgb,i,c["lip"],(edge*(.44+.51*e.thump)*np.where(near,1.,.20*go)))
    i, d, outside, near = st["limbs"][1]
    width = .21+.28*low+.32*np.exp(-kick/.32)
    lip = (abs(x[i])<width) & outside
    teeth = (abs(5*x[i]-np.rint(5*x[i]))<.19) & ~outside & (abs(x[i])<width)
    add(rgb,i,c["scale"],((lip*.78+teeth*(.41+.42*e.thump))*np.where(near,1.,.13*go)))
    # The flutter of the gill covers is independent of the jaw.
    i,d,outside,near = st["limbs"][2]
    g = z[i]-.22*np.sin(1.4*t+x[i])-.28*min(snap*2,1.)
    ribs = (abs(g*2.6-np.rint(g*2.6))<.076+.08*low) & (z[i]>-.12-.41*go)
    add(rgb,i,c["scale"],(ribs*(.31+.65*go)*(.69+.29*low)))
    flare = abs(z[i]-(.89-2.4*snap))<.195
    add(rgb,i,c["lip"],(flare*go*(.6+.3*outside)))
    tips = st["trim"]
    eye = st["cross"][tips] & (z[tips]>0) & ((y[tips]>0) | (snap<.35))
    add(rgb,tips,c["lip"],(eye*(.38+.39*e.crack)))
    rgb *= (1-.36*solo)*(1-.83*crowd)*(1-.74*close)

    # Eight shrimp. Each has a broad tail, two red bands, one white belt,
    # and long antennae on just one chord. Alternate which way they bow.
    if crowd>.08 or f.pad["bow"].held:
        mass = max(crowd,float(f.pad["bow"].held))
        branch = ((st["cast"]-1)+s.scene+n//16)%3
        if n%16>=8 and branch==2:
            branch = 0
        i,d,outside,near = st["limbs"][branch]
        sync = 1. if s.since<4 or f.pad["bow"].held else 0.
        delay = (1-sync)*(.32*((x[i]*y[i]<0) if n//8%2 else (z[i]<0)))
        bow = np.maximum(0.,1-np.abs(np.minimum(1.,kick-delay)-.28)*2.4)
        if f.pad["bow"].held:
            bow = 1.
        nose = .39+.36*bow+.09*low
        tail = nose-d
        paint = (tail>0)&(tail<.36)
        belt = paint & (abs(tail-.17)<.041)
        whisker = (tail<0)&(tail>-(.16+.11*np.sin(3*t+y[i]))*f.knob["feelers"])&outside
        weight = mass*np.where(near,1.,.69)*(.73+.26*launch)
        add(rgb,i,c["shell"],((paint & ~belt)*weight*1.33))
        add(rgb,i,c["silk"],((belt*.81+whisker*.75)*weight))
        caps = (~st["cross"][tips]) & (z[tips]>0) & ((x[tips]*y[tips]>0)==bool(n%2))
        add(rgb,tips,c["shell"],(caps*mass*(.45+.52*e.thump)))
    rgb *= s.light*(1-.43*close)*(1+.25*launch)

    # The soloist steps around the inside of the mouth, hanging on a held vowel.
    j = st["front"]
    way = 1 if n//8%2 else -1
    pos = st["target"]+way*(.32*np.sin(1.8*t)+.27*min(age*3,1.))
    u = ((st["arc"]-pos+4)%8-4)*way
    wide = .43+.15*solo
    shell = abs(u)<wide
    ring = (abs(u-.15)<.075)|(abs(u+.23)<.06)
    hair = (u>wide)&(u<wide+(.28+.2*np.sin(2*t))*f.knob["feelers"])&(z[j]>1.15)
    shine = (.78+.38*solo)*s.hero_light
    rgb[j[shell]] *= .09
    add(rgb,j,c["shell"],((shell & ~ring)*shine*1.3))
    add(rgb,j,c["silk"],((shell & ring | hair)*shine))
    rgb *= min(1.,.12+3*f.energy)
