"""A crooked exchange booth. A plucked note ticks the green buy rate up or the brick
sell rate down. The bass presses a violet wad of cash into the till. Each time the
drawer fires back on a clap it has skimmed another note. At the run on the bank the
rates spin and the shutter jams halfway down. It pays a single copper coin, which
rolls along the counter, then up the walls as the whole business turns upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Forex", "artist": "Ivy Lab", "bpm": 172.0, "seconds": 291}
SWATCHES = {"buy": "#04d879", "sell": "#ff3214", "cash": "#ac37ff",
            "coin": "#ff8b24", "glint": "#ffdf9b"}
KNOBS = {"spread": Knob(1,.32,1.8), "roll": Knob(1,.33,2.1)}
PADS = {"refund": Pad("fire","coin"), "jam": Pad("hold","sell")}

# Five rows on the two visible rods. Each bit selects one rod of a digit.
TYPE = np.array([[3,3,3,3,3], [1,1,1,1,1], [3,1,3,2,3], [3,1,3,1,3],
                 [2,3,3,1,1], [3,2,3,1,3], [3,2,3,3,3], [3,1,1,1,1],
                 [3,3,3,3,3], [3,3,3,1,3]],np.int8)


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    side = np.abs(x)>np.abs(z)
    counters = np.flatnonzero(cube.rails & ~side & (z>0))
    drawer = np.flatnonzero(cube.rails & side)
    joint = np.flatnonzero(cube.corners & (z>0))
    # The coin travels along the front ledge, then rolls around the jambs.
    q = np.where(cube.posts | cube.corners,np.where(x>0,1.5+.5*y,3.5-.5*y),
                 np.where(y<0,.5+.5*x,2.5-.5*x))
    ring = np.flatnonzero((z>.71) & (~cube.rails | ~side))
    return dict(hero=Hero("lead",305,685),score=Score(),post=post, price=(.77-y[post])*2.6,
                bit=np.where((np.abs(x[post])>.90)^(x[post]>0),2,1),
                bank=(x[post]>0).astype(np.intp), far=(z[post]<0),
                counter=counters, cross=x[counters], upper=y[counters]>0,
                drawer=drawer, depth=z[drawer], top=y[drawer]>0, 
                corners=joint, brace=cube.diagonals[joint], crown=y[joint]>0,
                ring=ring, path=q[ring].astype(np.float32), rate=np.array([3742,6271]),
                age=np.full(2,9.), click=0, pitch=.5, kick=9., snap=9., low=0., base=0,
                notes=6, payout=99., spin=0., shutter=0., roll=0., act=0, time=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,685), click=0, kick=9., snap=9., low=0., base=0,
                 notes=6,payout=99.,spin=0.,shutter=0.,roll=0.,act=0,time=0.)
        v["age"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(act=s.drops,base=e.beats,notes=6,spin=0.,payout=99.,shutter=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["time"] += dt
    v["age"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["payout"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.095))
    bass = v["low"]
    k,clap = v["kick"],v["snap"]
    n = e.beats-v["base"]
    swap, invert = n//8%2, (n//16+v["act"])%2
    burst = max(0.,min(1.,(12-s.since)/4))
    rush = max(burst,s.drive)
    run = s.storm>.59 and v["act"]>0
    scene = (s.scene+v["act"])%3
    trill = h.on and min(v["age"])>.27 and abs(h.pitch-v["pitch"])>.16
    if h.note or trill or s.drop:
        v["click"] += 1
        v["pitch"] = h.pitch
        pick = (v["click"]+swap)%2
        v["age"][pick] = 0.
        v["rate"][pick] += (1-2*pick)*int((1+int(8*h.pitch)*11)*f.knob["spread"]+1)
    if e.snap and rush>.32:
        v["notes"] -= 1
    if v["notes"]<1 or f.pad["refund"].pressed or (s.drop and v["act"]>=2):
        v.update(notes=6,payout=0.,roll=0.)
    # Spin the two quote reels in opposition. Each sound lands on a different digit.
    v["spin"] += dt*(.08+.31*bass+burst*2.15+.36*run)
    bank, far = v["bank"],v["far"]
    travel = np.exp(-v["age"]/.21)
    spin = v["spin"] if burst else np.floor(v["spin"]*3)/3
    offset = (.57*travel+spin)*(1-2*np.arange(2))
    scale = v["price"]+offset.astype(np.float32)[bank]
    slot = np.floor(scale).astype(np.intp)%4
    frac = scale-np.floor(scale)
    digits = (v["rate"][:,None]//np.array([1000,100,10,1]))%10
    num = digits[bank,slot]
    row = np.minimum((frac*6).astype(np.intp),4)
    lit = ((TYPE[num,row]&v["bit"])>0)&(frac<.79)
    lit &= (row!=2)|(num!=0)
    hit = travel.astype(np.float32)[bank]*(slot==(v["click"]%4))
    # The grille falls fast, sticks, and kicks back a slat at a time.
    jam = burst or f.pad["jam"].held
    target = .53 if jam else .24 if run else 0.
    v["shutter"] += (target-v["shutter"])*(1-np.exp(-dt/(.23 if jam else 1.4)))
    edge = 4*v["shutter"]+.22*np.sin(7*s.since)*burst-.35*e.thump*run
    pos = v["price"] if v["act"]!=2 else 4-v["price"]
    bars = (pos<edge)&(np.cos(10*(pos-edge))>-.09)
    lip = (np.abs(pos-edge)<.226)&(v["shutter"]>.07)
    strength = np.where(far,.066+.072*rush+.13*burst,.94).astype(np.float32)
    price = lit*(pos>edge+.14)*(.51+.32*rush+.21*burst)
    strength *= np.where(far & (v["bit"]==1), .15, 1.).astype(np.float32)
    for j in range(3):
        color = np.where(bank==0,c["buy"][j],c["sell"][j])
        rgb[v["post"],j] = strength*(price*color+bars*c["cash"][j]*.83+lip*c["coin"][j]+hit*c["glint"][j])
    # Two amounts, one disappearing into the drawer, the other already short.
    x,y = v["cross"],v["upper"]
    out = y==bool(invert)
    pay = v["notes"] if v["payout"]>1.8 else 0
    count = np.where(out,pay,6)
    press = min(1.,k*2.3)
    back = min(1.,clap*2.7)
    dx = np.where(out,.5-.97*back,-.46+.88*press)-.18*bass*np.where(out,-1.,1.)
    if scene==2:
        dx *= -1
    along = (x-dx)*(1 if swap else -1)+.5
    bill = (along>0)&(along<count*.164)&(np.sin(38.3*along)>-.38)
    thick = .38+.38*bass+.22*burst
    cash = bill*thick
    stamp = (np.abs(x-dx)<.052)*(.33+.53*h.level)*(count>0)
    rgb[v["counter"]] += c["cash"]*cash[:,None]+c["glint"]*stamp[:,None]
    # In depth the till bangs shut on a kick and flies towards you on a snare.
    z = v["depth"]
    way = v["top"]==bool(invert)
    center = np.where(way,-.77+1.55*back,.81-1.54*press)
    piston = np.abs(z-center)
    weight = np.where(way,np.exp(-clap/.78),np.exp(-k/.79))
    slide = (piston<(.16+.31*bass+.1*burst))*weight*rush
    rgb[v["drawer"]] += c["cash"]*slide[:,None]
    rgb[v["drawer"]] += c["coin"]*((piston<.084)*slide)[:,None]
    # The hinges and the X that closes the booth.
    brace = v["brace"]
    slam = (v["crown"]==bool(invert))==brace
    lock = slam*(.025+.43*burst+.59*e.crack)*rush
    rgb[v["corners"]] += c["sell"]*lock[:,None]
    rgb[v["corners"]] += c["buy"]*((~slam)*(.014+.43*e.thump+.16*burst)*rush)[:,None]
    rgb *= s.light*(1-.74*max(0.,1-s.togo/9)**1.4)
    # Only one coin comes back. Seen edge on, its bright milled rim rocks to and fro.
    if v["payout"]<4.8:
        v["roll"] += dt*f.knob["roll"]*(.36+.36*rush)
        place = v["roll"]
        if v["act"]<2:
            place = .5-.43*np.cos(3.14159*place)
        elif v["act"]==2:
            place = 4-place
        d = np.abs(v["path"]-place%4)
        dist = np.minimum(d,4-d)
        face = np.abs(np.cos(place*13))
        coin = np.clip((.071+.141*face-dist)*39,0,1)*min(1.,4.8-v["payout"])
        glint = np.abs(dist-.054-.1*face)<.023
        p = v["ring"]
        rgb[p] = rgb[p]*(1-coin[:,None])+(c["coin"]+c["glint"]*glint[:,None])*(coin*s.hero_light)[:,None]
    np.minimum(rgb,.88+.08*burst,out=rgb)
    rgb *= min(1.,.22+3*f.energy)
