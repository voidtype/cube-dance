"""Satisfaction. The buzz yanks a road drill down on the front post.
Two gloves grab the handles, a chrome bit bucks back, and a white fissure
advances one tooth with each bite. The kick rocks paving slabs and the clap
pulls the arms apart. At the drop a water main bursts under the other post,
hits the roof and rains back. Next it swaps sides, then both pipes let go."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Satisfaction", "artist": "Benny Benassi/The Biz", "bpm": 130.0, "seconds": 190}
SWATCHES = {"motor": "#ff3800", "grip": "#ff7914", "steel": "#cfecff",
            "water": "#00dfff", "pipe": "#00679d", "rust": "#aa1b00"}
KNOBS = {"stroke": Knob(1.,.4,1.38), "pressure": Knob(1.,.36,1.55)}
PADS = {"burst": Pad("fire","water"), "swap": Pad("toggle","motor")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    lane = np.empty(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = rng.random()
    # Keep the rear sparse. Outward rails carry the reflected traffic stripes.
    rim = cube.corners
    work = (z>.94) | ((z>-.9)&(abs(y)>1.19)) | ((z<-.94)&(abs(x)>1.21)&~rim)
    pieces = []
    flat = np.where(abs(x)<abs(z),x,z)
    for mask in (cube.posts, cube.rails&(y<0), cube.rails&(y>0), rim):
        i = np.flatnonzero(mask&work)
        pieces.append((i, np.zeros((len(i),3),np.float32), x[i], y[i], z[i], flat[i],
                       lane[i], (z[i]>.94), cube.diagonals[i]))
    return dict(score=Score(), riff=Hero("lead",305,636), sub=Hero("bass",52,214),
                pieces=pieces, impact=9., snap=9., kick=9., low=0., pitch=.5, depth=0.,
                note=0, slab=0, flip=1, stroke=0., spin=0., leak=99., start=0,
                drop=0, crack=0., clock=0., hand=0, rain=0.)


def add(layer, tone, amount):
    amount = amount.astype(np.float32,copy=False)
    for j in range(3):
        layer[:,j] += amount*tone[j]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(impact=9.,snap=9.,kick=9.,low=0.,pitch=.5,depth=0.,note=0,slab=0,flip=1,
                 stroke=0.,spin=0.,leak=99.,start=0,drop=0,crack=0.,clock=0.,hand=0,rain=0.,
                 riff=Hero("lead",305,636),sub=Hero("bass",52,214))
    h,sub = v["riff"],v["sub"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,drop=s.drops,slab=0,crack=1.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.45*s.span)
        v["drop"] = max(s.drops,v["drop"])
    n,number = e.beats-v["start"],v["drop"]
    scene = (s.scene+max(0,number-1))%4
    mirror = (number==2) ^ (n//16%2==1 and s.since>12) ^ f.pad["swap"].active
    way = -1 if mirror else 1
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["leak"] = 0. if s.drop or f.pad["burst"].pressed else v["leak"]+b
    k,a,age = v["kick"],v["snap"],v["leak"]
    gush = min(1.,max(0.,(12-age)/3))
    drive = max(s.drive,gush)
    wet = max(gush, s.storm*drive if number else 0.)
    v["low"] += (max(sub.level,.84*e.rumble)-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    if e.snap:
        v["flip"] *= -1
    if e.kick:
        v["slab"] = (v["slab"]+(3 if n//8%2 else 1))%4
    # Retrigger a bend in the sustained buzz, or the slap of the low
    # oscillator between kicks. The chrome piston recoils after every hit.
    v["impact"] += b
    bend = h.on and abs(v["pitch"]-h.pitch)>.175
    bite = h.note or ((bend or (sub.note and k>.18 and h.level>.19)) and v["impact"]>.22)
    if bite or s.drop:
        v.update(impact=0.,pitch=h.pitch,note=v["note"]+1,hand=1-v["hand"])
        v["crack"] = min(1.,v["crack"]+.085+.12*h.pitch)
        if not s.drop and v["depth"]>.985:
            v["crack"] = .11
    v["depth"] += (v["crack"]-v["depth"])*(1-np.exp(-b/.08))
    hit = np.exp(-v["impact"]/.23)
    buzz = max(hit,.77*h.level)
    v["spin"] += b*(1.6+1.9*h.pitch)*buzz
    shake = np.sin(2*np.pi*v["spin"])*.068*buzz
    v["stroke"] += (.43*hit+.15*h.level-v["stroke"])*(1-np.exp(-b/.055))
    stroke = v["stroke"]*f.knob["stroke"]
    v["rain"] += b*(.54+.75*low)*f.knob["pressure"]
    pressure = f.knob["pressure"]*wet
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hats = max(0.,1-abs(phase-.52)*5)*min(1.,3.4*e.air)
    # Drill body with black vents, a bare shaft on the outside strip and
    # a separate chisel. On the answering side the sub squeezes a hose.
    i,L,x,y,z,u,lane,front,diag = v["pieces"][0]
    L.fill(0)
    tool = x*way<0
    high = .38+.25*v["pitch"]+shake-stroke
    rel = y-high
    vents = ((rel>.12)&(rel<.19)) | ((rel>-.23)&(rel<-.15))
    body = tool & (abs(rel)<.385) & ~vents
    shaft = tool & (rel<-.39) & (y>-.64-stroke*.62) & (abs(x)>1.18)
    bit = tool & (abs(y+.61+stroke*.65)<.112)
    add(L,c["motor"],body*(.65+.53*buzz))
    add(L,c["steel"],tool*(abs(rel+.35)<.037)*hit*.88)
    add(L,c["grip"],body*(abs(rel)<.072)*(.42+.64*hit))
    add(L,c["steel"],shaft*(.43+.43*hit))
    add(L,c["steel"],bit*(.51+.55*buzz))
    add(L,c["motor"],tool*(abs(y+.94)<.055)*max(hit,.5*e.thump))
    hose = y*(2.1+1.32*low)+.13*lane+.32*v["depth"]
    teeth = abs(hose-np.rint(hose))<.09+.072*low
    add(L,c["rust"],~tool*teeth*(.4+.81*low)*drive)
    # Solid column for the first impact, then separate spurts. The last
    # break puts a second jet through the narrow spaces around the shaft.
    rise = min(1.,age*1.55)
    jet = (~tool | ((number>=3)&~body&~bit))&(y< -1.03+2.25*rise*min(1.,.64+.58*low+.4*gush))
    spray = y*(1.37+.6*(scene==1))-v["rain"]+lane*.29
    water = (abs(spray-np.rint(spray))<.18+.12*e.thump) | (age<1.35)
    add(L,c["water"],jet*water*pressure*.81)
    add(L,c["steel"],jet*(abs(spray-np.rint(spray))<.067)*pressure*.63)
    add(L,c["pipe"],jet*(z<1.17)*pressure*.65)
    # Second pipe punches through the road below the tool, then the
    # two streams trade height as the pump rocks on its mounts.
    if number>=3:
        head = min(.91,-1.1+2.4*rise-.45*e.thump)
        spout = tool & (y<head) & (abs(x)<1.16) & ~body
        add(L,c["water"],spout*pressure*.95)
        add(L,c["water"],tool*(abs(y-head)<.13)*pressure*.75)
    L *= np.where(front,np.float32(1.),np.float32(.37*drive))[:,None]
    rgb[i] += L

    # Four plates. Kick forces one up, opening a dark joint on either
    # side of it. The fissure switches between the two rows of the floor.
    i,L,x,y,z,u,lane,front,diag = v["pieces"][1]
    L.fill(0)
    edge = (1+way*u)*2
    plate = np.clip(edge.astype(int),0,3)
    gap = abs(edge-np.rint(edge))
    lift = max(0.,1-k/.85)
    slab = (plate==v["slab"]) | ((plate==(v["slab"]+2)%4)&(n//8%2==1))
    add(L,c["motor"],slab*(gap>.06)*(.32+.68*lift)*drive)
    add(L,c["grip"],(gap<.07+.13*lift)*drive*(.38+.56*e.thump))
    zig = ((edge*2.78).astype(int)%2)==(y<-1.15)
    split = edge<4*v["depth"]
    add(L,c["steel"],split*zig*(.4+.44*hit)*(1-.76*wet))
    add(L,c["water"],(~slab)*zig*(gap>.17)*pressure*(.59+.36*low))
    add(L,c["steel"],(abs(edge-4*v["depth"])<.15)*buzz)
    L *= np.where(front,np.float32(1.),np.float32(.68*drive))[:,None]
    rgb[i] += L

    # Elbows recoil on the clap. Off-beat hats expose a row of narrow
    # knuckle guards, spaced twice as far apart on the return phrase.
    i,L,x,y,z,u,lane,front,diag = v["pieces"][2]
    L.fill(0)
    swing = max(0.,1-a/.72)
    centre = -.29+.17*v["flip"]*swing+.09*np.sin(.75*v["clock"])
    offset = u*way-centre
    spread = .31+.23*swing+shake
    fist = abs(abs(offset)-spread)<.14+.055*buzz
    knuckles = abs(np.sin((18 if n//8%2 else 28)*offset))>.75
    add(L,c["grip"],fist*(.64+.33*buzz))
    add(L,c["steel"],knuckles*fist*(.3+.53*hats))
    add(L,c["rust"],(abs(offset)<spread)*(y>1.18)*(.45+.49*hit))
    add(L,c["motor"],(abs(abs(offset)-spread-.24)<.18)*swing*drive)
    add(L,c["steel"],knuckles*~front*hats*.73)
    runoff = abs(u*way-1+2*min(1.,max(0.,age-.52)))<.38
    rain = abs(u*1.64-v["rain"]*.55+lane*.42)
    add(L,c["water"],(runoff | (rain-np.floor(rain)<.21))*pressure*(age>.51)*~fist)
    L *= np.where(front,np.float32(1.),np.float32(.74*drive))[:,None]
    rgb[i] += L

    i,L,x,y,z,u,lane,front,diag = v["pieces"][3]
    L.fill(0)
    foot = y<0
    side = x*way<0
    add(L,c["motor"],foot*side*(diag | (y<-1.24))*(.32+.67*buzz))
    add(L,c["grip"],~foot*diag*(x*v["flip"]>0)*(.26+.71*swing)*drive)
    add(L,c["water"],~side*(foot | (age>.51))*(diag | (abs(x)>1.22))*pressure*.76)
    if number>=3:
        add(L,c["water"],side*~diag*(abs(y)>1.22)*pressure*.78)
    add(L,c["steel"],foot*~diag*(x*v["flip"]>0)*lift*drive*.54)
    rgb[i] += L
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(.3+.7*min(1.,3.6*f.energy))
