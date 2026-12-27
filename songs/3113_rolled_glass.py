"""Grafix sets the glass paperweight rolling. A sung line lifts the loose leaves
and turns a copper spiral in cobalt glass. The rim rings on the kick. The snare
folds a sheet around it, but every scrap trapped under the glass stays still.
The first drop knocks it down onto the sill and sends the sheets flying in fans.
The next splits it into two marbles rolling on opposite sides of the window.
At the last drop they fuse, and the wind carries the heavy glass round the frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let Me Hold You - Grafix Remix", "artist": "Netsky, Hybrid Minds, Grafix",
        "bpm": 173.0, "seconds": 234}
SWATCHES = {"cobalt": "#0736ff", "pool": "#0087ff", "copper": "#ff3903",
            "leaf": "#ffc483", "rim": "#acdeff"}
KNOBS = {"wind": Knob(1.,.4,1.7), "twist": Knob(1.,.5,1.8)}
PADS = {"split glass": Pad("toggle","cobalt"), "page turn": Pad("fire","leaf")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero(z>-.18)
    # The lower sheet is permanently creased. Its crease never shifts through the ball.
    fixed = (abs(y+.53)<.043) | (abs(abs(y)-1.28)<.015)
    return dict(score=Score(), hero=Hero("voice",290,1040), x=x,y=y,z=z,
                depth=np.clip(.53+.47*z,.14,1.)*(z>-.78), near=i, fixed=fixed[i],
                wind=0., roll=0., spin=0., twist=0., push=0., note=9., pitch=.4,
                slam=99., kick=9., fold=9., hand=1, base=0, act=0, flight=0.,
                fan=0., release=0., ball=np.array([0.,1.23],np.float32))


def window(t):
    # Project a circular motion onto the four edges of the open window.
    x,y = np.sin(t), -np.cos(t)
    scale = 1.22/max(abs(x),abs(y))
    return np.array([x*scale,y*scale],np.float32)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",290,1040),wind=0., roll=0., spin=0., twist=0., push=0.,
                  note=9., slam=99., kick=9., fold=9., hand=1, base=0, act=0,
                  flight=0., fan=0., release=0., ball=np.array([0.,1.23],np.float32))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["fold"] = 0. if e.snap or f.pad["page turn"].pressed else st["fold"]+b
    st["note"] += b
    st["slam"] += b
    if e.snap or f.pad["page turn"].pressed:
        st["hand"] *= -1
    if f.pad["page turn"].pressed:
        st["fan"] = 1.
    st["fan"] *= np.exp(-b/2)
    if s.drop:
        st.update(slam=0.,base=e.beats,act=s.drops,roll=0.,flight=0.,push=0.,release=0.)
        if f.track and f.track.phrase:
            st["act"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["base"]
    slam = min(1.,max(0.,(11-st["slam"])/3))
    go = max(slam,s.drive,st["fan"])
    st["wind"] += (go-st["wind"])*(1-np.exp(-b/.68))
    wind = max(st["wind"],slam)
    way = -1 if st["act"]==2 else 1
    scene = (s.scene+st["act"])%3
    split = (st["act"]==2 and s.calm<5) ^ f.pad["split glass"].active
    kick, slap = st["kick"], st["fold"]
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.18 and st["note"]>.31):
        st.update(note=0.,pitch=h.pitch)
        st["push"] += .24+.2*h.pitch
    push = st["push"]*(1-np.exp(-b/.14))
    st["push"] -= push
    sung = max(h.level,np.exp(-st["note"]/.5))
    st["twist"] += way*f.knob["twist"]*(push+b*.65*h.level)
    st["spin"] += b*(.19+.62*h.level+.44*wind)
    st["flight"] += b*f.knob["wind"]*(.11+.87*wind+.24*h.level)*way
    air = st["flight"]
    # A syllable tips the sheets up by the window. The kick buckles their
    # spines. Each backbeat folds them sharply around a different diagonal.
    x,y,z = st["x"],st["y"],st["z"]
    tip = .22*np.sin(st["spin"])+.31*sung
    snare = np.exp(-slap/.6)
    crease = (x*st["hand"]+.46*z)
    fold = np.abs(crease+.52*np.sin(air*.68))
    rise = .24*np.cos(air+.67*z)+tip*x + snare*.39*fold
    loose = np.abs(np.abs(y-rise)-1.12) < (.054+.025*sung)
    sheet = loose*(.29+.36*sung)*st["depth"]
    if wind>.13 or st["fan"]>.01:
        # A fan of three leaves hinged along the draught. Their edges
        # turn in different planes, leaving the centre of the fan dark.
        turn = air*.53
        normal = y*np.cos(turn) + x*np.sin(turn) + z*.32
        hinge = x*np.cos(turn) - y*np.sin(turn)
        angle = .41+.3*e.rumble
        if scene==2:
            hinge = abs(hinge)-.6
        dist = abs(normal-.6*np.sin(air))
        fan = abs(dist-abs(hinge*angle))
        leaf = (fan<.074+.043*slam) | ((dist<.054) & (n//8%2==0))
        sheet = np.maximum(sheet, leaf*wind*st["depth"]*(.66+.32*slam))
        # The snare flattens one entire leaf and sends its fold out to the sides.
        sweep = abs(fold-(.02+2*slap))<.17
        sheet = np.maximum(sheet,sweep*max(0.,1-slap)*st["depth"]*go)
    # A few torn corners on the off beat.
    torn = f.cube.diagonals & (crease*st["hand"]>0)
    hat = max(0.,1-5*abs(f.audio.beat-.52))*min(1.,3*e.air)
    sheet += torn*hat*go*st["depth"]
    for channel in range(3):
        rgb[:,channel] = sheet*c["leaf"][channel]

    # The ball starts at the top, pinned to the edge so the voice always has
    # a visible core. Bass sets it rocking. Kicks advance it in discrete steps.
    if e.kick and not s.drop:
        st["release"] += way*(.17+.31*e.rumble)*go
    roll = st["release"]*(1-np.exp(-b/.18))
    st["release"] -= roll
    st["roll"] += roll
    if st["slam"]<1.:
        target = 0.
    elif st["act"]==0 or (s.calm>6 and not slam):
        target = np.pi+.74*np.sin(.41*st["spin"])
    elif st["act"]>=3:
        target = st["roll"]+.16*air
    elif scene==1:
        target = 1.26*np.sin(st["roll"]+.17*air)
    else:
        target = st["roll"]+.21*np.sin(air)
    if s.drop:
        st["ball"][:] = window(0.)
    st["ball"] += (window(target)-st["ball"])*(1-np.exp(-b/.27))
    i = st["near"]
    dx,dy,dz = x[i]-st["ball"][0],y[i]-st["ball"][1],z[i]-1.11
    if split:
        opposite = x[i]*st["ball"][0]+y[i]*st["ball"][1]<0
        dx[opposite] += 2*st["ball"][0]
        dy[opposite] += 2*st["ball"][1]
    radius = (.70 if split else 1.04)+.26*e.rumble+.18*slam
    if st["slam"]<2:
        radius += .19*np.sin(np.pi*st["slam"])*np.exp(-st["slam"])
    gap = np.sqrt(dx*dx+dy*dy+dz*dz)-radius
    # Hard contact. The kick rings propagate a little beyond the glass.
    wave = np.clip((.145-abs(gap-.94*kick))*14,0,1)*go*max(0.,1-kick)
    slap_edge = ((gap>0) & (gap<.36) & (dx*st["hand"]>0))*snare*go
    rim = np.clip((.118-abs(gap))*17,0,1)*(.44+.32*e.thump+.19*slam)
    inside = gap<0
    # Turn the twist through the plane of the sphere. Vowel pitch changes
    # its inclination. Only the paper trapped under clear bands is visible.
    angle = st["twist"]
    tilt = dx*np.cos(angle)+dy*np.sin(angle)
    curl = 4.5*tilt + 2.7*gap + .85*dz + angle + 1.7*st["pitch"]
    vein = np.cos(curl)
    copper = (vein>.23)*inside*(.61+.61*sung)
    clear = (vein<-.74) & inside
    frozen = clear*st["fixed"]*.54
    glass = inside*(vein>=-.74)*(vein<=.23)*(.73+.33*e.rumble+.29*slam)
    glint = (vein>.86)*copper*sung*.57
    # A pair of dark grooves at the rim cut the loose sheets cleanly.
    cover = gap<.18
    for k in range(3):
        rgb[i,k] = (rgb[i,k]*(~cover) + (rim+wave)*c["rim"][k] +
                    (frozen+slap_edge+glint)*c["leaf"][k] + copper*c["copper"][k] +
                    glass*(c["cobalt"][k]+.38*wind*c["pool"][k]))
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))*min(1.,.21+3*f.energy)
