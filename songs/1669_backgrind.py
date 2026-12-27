"""The End of Me. Every stroke feeds an oxblood block into a steel screw.
The bass catches a fresh tooth and extrudes the block in separate wriggling
threads. A snare shears the ends off. The screw kicks backwards on the drop
and spits a crooked lump through the hopper. The second jam splits it in two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The End of Me - N.Phect Remix", "artist": "Black Sun Empire, n.phect", "bpm": 174.0, "seconds": 327}
SWATCHES = {"iron":"#1267b8", "steel":"#8adfff", "meat":"#c40800",
            "grind":"#ff480d", "fat":"#ffc690"}
KNOBS = {"pitch": Knob(1.,.6,1.6), "extrude": Knob(1.,.55,1.55)}
PADS = {"reverse": Pad("toggle","steel"), "jam": Pad("fire","grind")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # On the face, u measures the route from the hopper to either end of the die.
    i = np.flatnonzero(z>.79)
    ax = abs(x[i])
    # Compress the top rail into half an edge and give each post a full one.
    u = np.where(cube.posts[i],1-y[i]*.5,np.where(y[i]>0,.5*ax,2-.5*ax))
    side = np.sign(x[i])
    lane = g.lane[i].astype(np.float32)
    # The turns of the screw wind around the fore-aft axis.
    j = np.flatnonzero(cube.rails & (z<.79) & (z>-.76))
    return dict(score=Score(),hero=Hero("bass",48,210),
                face=(i,u,side,lane,cube.diagonals[i],cube.corners[i]),
                shaft=(j,z[j],np.arctan2(y[j],x[j])), t=0., crank=0., kick=9.,
                cut=9., hit=9., tooth=0, jam=99., low=0., start=0, pair=False, feed=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,210), t=0., crank=0., kick=9., cut=9., hit=9.,
                 jam=99., low=0., start=0, feed=0., pair=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v.update(start=e.beats, crank=0., tooth=0, pair=s.drops%2==0)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["pair"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)>1
    n = e.beats-v["start"]
    if e.kick:
        v["feed"] = (v["feed"]+1)%16
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["cut"] = 0. if e.snap else v["cut"]+b
    v["jam"] = 0. if s.drop or f.pad["jam"].pressed else v["jam"]+b
    v["hit"] += b
    if h.note or (h.on and v["hit"]>.35 and abs(h.pitch-v["low"])>.23):
        v.update(hit=0., tooth=(v["tooth"]+1)%6,low=h.pitch)
    t,k,cut,jam = v["t"],v["kick"],v["cut"],v["jam"]
    burst = min(1.,max(0.,(10-jam)*.5))
    go = max(s.drive,burst)
    pull = min(1.,jam/1.3)
    paired = v["pair"] ^ bool(n//16%2)
    reverse = (jam<8 or s.drops and s.scene%3==1) ^ f.pad["reverse"].active
    bite = np.exp(-v["hit"]/.31)
    speed = .035+go*(.08+.22*h.level+.45*bite)+.29*burst
    v["crank"] += b*speed*(-1 if reverse else 1)
    turn = v["crank"]
    # Auger visible through four slots. Hats pick up the bright cutting lip.
    j,z,theta = v["shaft"]
    phase = 1.46*f.knob["pitch"]*z-theta/(2*np.pi)-turn
    ridge = abs(phase-np.rint(phase))
    rgb[j] = (c["iron"]*((ridge<.13+.055*go)*(.33+.56*go))[:,None]
              + c["steel"]*((ridge<.04)*(.19+.55*e.air))[:,None])
    i,u,side,lane,lace,end = v["face"]
    # Feed from the top centre. Each kick shortens the block and drives it down.
    raw = .415-.021*v["feed"]
    drive = .17*e.thump+.065*e.rumble
    extent = raw+drive
    if burst:
        gap = .19+.08*pull if paired else 0.
        extent = .58+.35*pull+.14*np.sin(11*u+side*5+turn*4)+.22*side*(not paired)
        block = (u>gap) & (u<extent)
    else:
        block = (u<extent) & (u>.085*drive)
    fat = np.sin(41*u+3*side+5*lane+t*.53)>.82
    raw_light = (.63+.25*go+.35*burst)*block
    out = c["meat"]*raw_light[:,None]
    out += c["grind"]*(raw_light*fat*(.36+.6*burst))[:,None]
    # The tamper has one bright lip. Under pressure it drives at both posts.
    lip = abs(u-extent-.04)
    out += c["steel"]*((lip<.037+.05*e.thump)*(.43+.45*go))[:,None]
    # Different lengths and flex for each physical strand. A cut leaves a real gap.
    start = .51+.16*np.sin(2*lane+side+t*.22)
    wiggle = .093*np.sin(7*lane+side*1.6+12*u+turn*5)
    length = (.38+.55*go+.36*e.rumble+.17*np.sin(18*lane+t*.41))*f.knob["extrude"]
    if jam<4:
        length *= max(.0,1.-pull)+max(0.,jam-2)*.48
    d = u-start-wiggle
    string = (d>0) & (d<length) & ~block & (~end | lace)
    slit = abs(d-1.27*cut)
    thick = np.sin((14+4*(n//8%2))*d+12*lane-9*turn+side*3)
    string &= (thick>-.31) & (slit>.14)
    out += c["grind"]*(string*(.46+.38*go+.23*burst))[:,None]
    out += c["fat"]*(string*(d>length-.08)*.72)[:,None]
    # The die has six holes on each half. When the auger jams they run
    # backwards, clamping shut from the middle on the first downbeat.
    hole = 12*u + .13*side
    die = (u>1.49) & (abs(hole-np.rint(hole))<.18+.11*burst)
    pressure = np.clip((u-1.5)*2.6+.25+.42*np.cos(6*turn+side*3*u),0,1)
    out += c["iron"]*(die*(.19+.51*go+.34*burst)*pressure)[:,None]
    if burst:
        lip = 2.-.54*min(1.,jam*.65)
        out += c["grind"]*((u>lip)*(~die)*burst*.91)[:,None]
    # Snare blade passes through both bundles then runs along the floor.
    knife = np.clip(1.4-abs(u-.52-1.64*cut)*12,0,1)
    out += c["steel"]*(knife*(.29+.62*go))[:,None]
    # A wedge of blue steel rotates to the next detent on each bass onset.
    q = side*u
    tooth = (v["tooth"]+min(1.,v["hit"]*3.5)*.18)/6
    pos = (tooth if not reverse else -tooth)+.06*np.sin(turn*5)
    phase = q*.25-pos
    if paired:
        phase *= 2
    dist = abs(phase-np.rint(phase))/(2 if paired else 1)
    gear = np.clip((.062+.048*h.level-dist)*65,0,1)
    bevel = (dist<.033)*(.36+.61*bite)
    dim = s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    if not s.drops and s.opened<24:
        dim *= .51+.49*s.opened/24
    rgb[j] *= dim
    out *= ((1-.91*gear)*dim)[:,None]
    out += (c["iron"]*gear[:,None]*(.64+.48*h.level)+c["steel"]*bevel[:,None])*s.hero_light
    if paired and burst:
        out *= (1.-.95*burst*(u<gap))[:,None]
    rgb[i] = out
    rgb *= min(1.,f.energy*3.8)
