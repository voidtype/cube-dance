"""The runner escapes the exit sign. Each sung attack springs the white
pictogram off the floor. The snare shoves an arrow across the lintel and
the bass bows the crash bar. At the drops the sign splits open, the man
becomes a moving hole, then two chase each other through reversed doors."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Run Ames", "artist": "Kimyan, Robert Manos", "bpm": 172.0, "seconds": 309}
SWATCHES = {"sign": "#00ed53", "depth": "#00795b", "shoe": "#52ffaf", "man": "#defff1"}
KNOBS = {"stride": Knob(1,.4,1.52), "doors": Knob(1,.3,1.55)}
PADS = {"escape": Pad("fire","shoe"), "negative": Pad("toggle","sign")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Separate the three rods so the arms and legs can swing independently.
    post = np.flatnonzero(cube.posts & (z>0))
    lane = np.where(z[post]<.91, -1, np.where(abs(x[post])<.91,1,0)).astype(np.float32)
    foot = np.flatnonzero(cube.rails & (z>abs(x)) & (y<0))
    lintel = np.flatnonzero(cube.rails & (z>abs(x)) & (y>0))
    wings = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    far = np.flatnonzero(cube.posts & (z<0))
    border = np.flatnonzero((z>.98) & ((abs(x)>.98) | (abs(y)>.98)))
    corners = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",285,660),x=x,y=y,z=z,
                post=post,lane=lane,foot=foot,lintel=lintel,wings=wings,far=far,
                border=border,corners=corners,clk=0.,step=0.,hand=1,hop=5.,
                kick=5.,snap=5.,gate=99.,start=0,verse=0,load=0.)


def mark(rgb,i,tone,a):
    a = np.asarray(a,np.float32)
    rgb[i] += tone*a[:,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,660),clk=0.,step=0.,hand=1,hop=5.,
                 kick=5.,snap=5.,gate=99.,start=0,verse=0,load=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    # The break returns a full eight bars before the first refrain.
    # Give the runner a second door there even if the deck calls both one phrase.
    echo = v.get('last',999.) < 32 <= s.since and not f.discontinuity
    v['last'] = s.since
    burst = s.drop or (echo and s.since<33 and s.drive>.35)
    if burst:
        v.update(start=e.beats,verse=s.drops)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    v["gate"] = 0. if burst or f.pad["escape"].pressed else v["gate"]+b
    v["kick"] = 0. if e.kick or burst else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["hop"] += b
    if h.note or burst:
        v["hop"] = 0.
        v["hand"] *= -1
    a,n = v["gate"],e.beats-v["start"]
    scene = (n//32+v["verse"])%4
    way = 1-2*((n//8+v["verse"])%2)
    both = (v["verse"]>=3 and a<16) or n//16%2
    launch = max(0.,min(1.,(11-a)/3))
    go = max(launch,s.drive)
    v["clk"] += b
    v["load"] += (e.rumble-v["load"])*(1-np.exp(-b/.13))
    v["step"] += b*(.13+.40*go+.42*e.thump)*f.knob["stride"]
    bass,step = v["load"],v["step"]
    k,r = v["kick"],v["snap"]
    x,y,z = v["x"],v["y"],v["z"]
    # The sign is a single outline. The seam splits from the middle out
    # and races down the tunnel. Every other escape turns the door over.
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind in ('intro','down','outro')) or s.calm>6
    gap = min(.94, (.07+.28*bass+.55*launch)*f.knob["doors"])
    i = v["border"]
    slit = np.where(abs(x[i])>abs(y[i]),abs(y[i]),abs(x[i]))
    mark(rgb,i,c["sign"],(slit>gap)*(slit<(.64 if quiet else .98))*(.25+.26*go))
    i = v["corners"]
    hinge = (np.sign(x[i]*y[i])==way)
    mark(rgb,i,c["sign"],((hinge & (x[i]*way>0 if quiet else True)) | (launch>.5))*(.36+.49*bass)*(.48+.52*go))
    i = v["wings"]
    depth = (1-z[i])*.5
    fold = (depth-(a*.68 if launch else .38*step)+.2*(y[i]>0))%1
    opening = (fold<.073+.086*go+.19*launch)
    mark(rgb,i,c["sign"],opening*(.24+.31*go+.41*launch))
    i = v["far"]
    retreat = abs(y[i]*np.sign(x[i])-.53*np.sin(step*np.pi))
    mark(rgb,i,c["depth"],(retreat<.09+.19*bass)*go*(not quiet))
    # Kick prints heel and toe in different lanes. In the quiet middle
    # a single pair waits just behind the sill.
    i = v["foot"]
    u = x[i]*way
    heel = (u-.44*int(step*2)+.37*(z[i]>.96))%.88
    sole = (heel<.18) | ((heel>.24)&(heel<.31))
    mark(rgb,i,c["depth"],sole*(.42+.52*go))
    if k<1:
        toe = abs(u+.82-1.86*k)
        mark(rgb,i,c["shoe"],(toe<.35)*(.37+.53*go)*(1-.67*k))
    # The sign's arrow has a hollow notch cut into the leading edge.
    i = v["lintel"]
    u = x[i]*way
    if scene==3:
        u = abs(u)*2-.8
    tip = -.23+1.03*min(1.,r*1.52) if r<1 else .8
    d = tip-u-.145*(y[i]<.94)
    arrow = ((d>0)&(d<.29)) | ((d>.39)&(d<(.48 if quiet else .85+.56*bass))&(z[i]>.94))
    mark(rgb,i,c["sign"],arrow*(.36+.44*go))
    mark(rgb,i,c["man"],arrow*(d<.36)*(.18+.71*e.crack))
    # The black cutout has a pale edge where it punches through the door.
    i,L = v["post"],v["lane"]
    side = np.sign(x[i])
    lead = side==v["hand"]*way
    run = np.sin(np.pi*2*step+side*(1.3 if both else .25))
    hop = .21*np.sin(np.pi*min(1.,v["hop"]/.86))
    u = y[i]*(-1 if scene==2 and a<16 else 1)
    base = -.65+.105*abs(run)+hop+.13*h.level
    height = u-base
    head = abs(height-1.04)<.117+.038*h.level
    torso = (height>.39)&(height<.84)&(L==0)
    arms = (abs(height-.66-.17*run*L)<.09)&(L!=0)
    legs = (height<.41)&(height>np.maximum(0,.31*run*L))&(L!=0)
    man = head | arms | legs | torso
    neg = (a<8 or (a<24 and scene==3)) != f.pad["negative"].active
    frame = (abs(u)<.41+.48*launch) & (~man)
    if neg:
        mark(rgb,i,c["sign"],frame*(.47+.38*launch))
    else:
        # A broad push bar swings up under pressure, opposite the runner.
        press = abs(u+.58-1.03*bass)<.135+.15*bass
        mark(rgb,i,c["sign"],press*(~lead)*(~man)*(.34+.53*go))
    if launch:
        # Two halves of the exit sign fly out from the break in the middle.
        for j in (v['foot'],v['lintel']):
            edge = abs(abs(x[j])-(.17+.62*(a%2)/2))
            mark(rgb,j,c['shoe'],(edge<.18)*launch*.75)
    ahead = min(s.togo,32-s.since if 24<s.since<32 else 99.)
    rgb *= s.light*(.15+.85*min(1.,max(0.,ahead/8)))
    voice = max(h.level,np.exp(-v["hop"]/.52))
    power = np.where(lead,1.,.54 if both and not quiet else .10)
    if neg:
        outline = abs(height-1.04)<.16
        mark(rgb,i,c["man"],outline*(~head)*(.6+.4*voice)*s.hero_light)
        mark(rgb,i,c["shoe"],(abs(height)<.064)*power*s.hero_light)
    else:
        mark(rgb,i,c["man"],man*power*(.41+.53*voice)*s.hero_light)
        mark(rgb,i,c["shoe"],head*power*.31*s.hero_light)
    rgb *= min(1.,.26+3*f.energy)
