"""Get Deaded's cold store under ultraviolet tubes. A kick lurches six
black slabs along the rail and bass exposes a luminous edge on each one.
The first drop rips the rail in two. One row hangs from the roof and a
second row comes up from the floor, interlocking like teeth. Later the
snare hacks across both rows on a slant, and the bass folds them into four."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Get Deaded - Bassnectar Remix", "artist":"Noisia/Bassnectar", "bpm":176.0, "seconds":184}
SWATCHES = {"tube":"#79f6ff", "uv":"#4711f7", "cut":"#aeff00", "blade":"#dcffe6"}
KNOBS = {"swing":Knob(1,.25,1.7), "teeth":Knob(1,.55,1.6)}
PADS = {"chop":Pad("fire","blade"), "reverse":Pad("toggle","cut")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    m = np.maximum(abs(x),abs(z))
    a,b = x/m,z/m
    rail = np.where(abs(a)>abs(b),np.where(a>0,2-b,6+b),np.where(b>0,a,4-a))
    # One unit between hooks. Offset the inside chords of each truss so
    # the corner isn't a single block when a slit crosses the post.
    chain = .75*rail+.085*(m<.90)
    i = np.flatnonzero((z>-.51)|cube.posts)
    return dict(hero=Hero("bass",48,238),score=Score(),idx=i,
                chain=chain[i],x=x[i],y=y[i],z=z[i],post=cube.posts[i],
                lacing=cube.diagonals[i],outside=m[i]>.9,
                position=0.,goal=0.,swing=0.,velocity=0.,kick=5.,snap=5.,
                side=1,turn=1,low=0.,clock=0.,count=0,start=0,fall=99.,
                bite=5.,pitch=.5,weight=0.,cut=0.,rest=0.)


def show(rgb,i,c,level):
    j = np.flatnonzero(level>.012)
    rgb[i[j]] += c*level[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,238),position=0.,goal=0.,swing=0.,velocity=0.,
                  kick=5.,snap=5.,bite=5.,fall=99.,turn=1,side=1,start=0,count=0,
                  weight=0.,cut=0.,rest=0.,low=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    # Cueing in the middle of a verse skips the original rail break.
    # Recover its direction and eight-bar pattern from the deck grid.
    if st["count"]==0 and not s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
        past = [p for p in f.track.phrases if p.kind=="chorus" and p.end<f.track.elapsed]
        if past and f.track.phrase.kind!="chorus":
            ago = (f.track.elapsed-past[0].time)*(f.track.bpm or 176)/60
            st.update(count=1,turn=-1,start=e.beats-int(ago),fall=ago)
    # There is only one marked chorus. Listen for the weight returning
    # through the later bridges to drive the second and third collisions.
    st["rest"] = st["rest"]+b if e.drive<.48 else st["rest"]*.96
    reopen = st["count"] and s.since>29 and st["fall"]>24 and (e.drop or
             (st["rest"]>5 and e.kick and e.drive>.76))
    if s.drop or reopen:
        st.update(fall=0.,start=e.beats,turn=-st["turn"],count=st["count"]+1,
                  velocity=2.7,rest=0.,goal=round(st["position"])+.75)
    else:
        st["fall"] += b
    age = st["fall"]
    slam = min(1.,max(0.,(13-age)/5))
    n = e.beats-st["start"]
    swap, pair = n//8%2,n//16%2
    act = (n//32+max(0,st["count"]-1))%4
    go = max(s.drive,slam)
    st["weight"] += (go-st["weight"])*(1-np.exp(-b/.64))
    power = max(st["weight"],slam)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    chop = f.pad["chop"].pressed
    st["snap"] = 0. if e.snap or chop or s.drop else st["snap"]+b
    if e.snap or chop:
        st["side"] *= -1
    k,snap = st["kick"],st["snap"]
    kick = np.exp(-k/.46)
    bump = np.exp(-snap/.42)
    st["bite"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.21 and st["bite"]>.23):
        st.update(bite=0.,pitch=h.pitch,cut=1-st["cut"])
    hit = max(h.level,np.exp(-st["bite"]/.43))
    st["low"] += (hit*(.58+.42*h.pitch)-st["low"])*(1-np.exp(-b/.102))
    low = st["low"]
    tension = max(0.,1-s.togo/14)
    way = st["turn"]*(-1 if f.pad["reverse"].active ^ f.reverse else 1)
    # The conveyor lurches a half link on the kick and catches a pawl
    # on the bass in between. The lower ends trail on damped pendulums.
    if e.kick:
        st["goal"] += way*(.28+.25*go+.15*swap)*(1-.86*tension)
        st["velocity"] -= way*(.75+1.32*go)
    elif h.note and k>.22:
        st["goal"] += way*.18*low
    st["goal"] += way*b*(.035+.085*power+.17*slam)
    st["position"] += (st["goal"]-st["position"])*(1-np.exp(-b/.17))
    st["velocity"] = (st["velocity"]-10.6*st["swing"]*b)*np.exp(-2.65*b)
    st["swing"] = np.clip(st["swing"]+b*st["velocity"],-.56,.56)
    swing = st["swing"]*f.knob["swing"]
    i,x,y,z,rail = st["idx"],st["x"],st["y"],st["z"],st["chain"]
    front = z>.7
    split = st["count"] and (power>.35 or age<20 or e.drive>.57)
    tooth = (.14+.23*low)*st["side"] if pair else 0.
    # The seam in the middle opens like a mouth. In the double row,
    # successive strips of each slab ride on alternate chains.
    line = y-tooth*x
    if split and act==2:
        line = abs(line)-.43
    bottom = line<0
    distance = 1-abs(line) if split else .5*(1-y)
    if split:
        travel = np.where(bottom,-st["position"]+.5,st["position"])
        lean = np.where(bottom,-swing,swing)
    else:
        travel,lean = st["position"],swing
    # Slabs come together two at a time when the snare hits. Cut-outs
    # on the posts are tilted, so even a stopped chain shows a gap.
    pitch = 1. if act!=3 else 1.5
    q = pitch*rail-travel-distance*(lean+.36+.28*low)
    index = np.rint(q)
    offset = q-index
    sign = 1-2*(index.astype(int)&1)
    offset += .133*bump*sign
    gap = abs(offset)
    light = np.where(front,1.,np.where(z>-.5,.52,.28*power))
    room = light*np.where((y>0)|bool(split),1.,.24+.5*power)
    if not split:
        room *= (z>-.1)
    width = (.062+.031*power+.049*slam)*(1-.83*tension)
    slit = gap<width
    shine = .37+.2*power+.14*slam
    show(rgb,i,c["tube"],slit*room*shine)
    show(rgb,i,c["uv"],(gap>=width)*(gap<width+.066)*room*(.54+.36*power))
    # Foot of the rail. Kick launches two piston shoes towards the
    # posts, alternating with the overhead catches every other phrase.
    run = abs(x) if not swap else 1-abs(x)
    shoe = (abs(run-.08-1.14*k)<.245)&(y<-.70)&front
    show(rgb,i,c["uv"],shoe*max(0.,1-k)*(.56+.68*go))
    catch = st["lacing"] & front & ((x>0)^(y>0)^bool(swap))
    show(rgb,i,c["tube"],catch*(.21+.48*kick)*power)
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,e.air*4)
    show(rgb,i,c["tube"],(y>.74)*(z<.69)*(abs(np.sin(16*z))<.48)*hat*.8)
    # A shearing stroke. Change the rake of the guillotine as the
    # drums change, with a wide dark kerf immediately behind the blade.
    rake = .74 if act in (0,3) else -.45
    blade = y+rake*x*st["side"]-1.45+3.65*snap
    force = max(0.,1-snap)*(.29+.48*power)
    if force:
        chip = i[(blade>.19)&(blade<.57)]
        rgb[chip] *= 1-.94*force
        show(rgb,i,c["blade"],(abs(blade)<.20)*light*force)
    if slam:
        jaw = abs(abs(y)-min(.87,.12+age*.48))
        show(rgb,i,c["cut"],(jaw<.111)*front*slam*.92)
        show(rgb,i,c["uv"],(z<.7)*(~st["post"])*(gap<.24)*slam*.84)
    rgb *= s.light*(1-.77*tension**2)
    # The bass reveals the cut face, first at the left edge of a slab
    # then at the right. Pitch sets how far the cut reaches down the post.
    edge = offset*(1-2*st["cut"])*np.where(bottom,-1,1)
    thick = (.05+.118*low+.069*slam)*f.knob["teeth"]
    flesh = (edge>width)&(edge<width+thick)
    colour = c["cut"] if split else c["tube"]
    show(rgb,i,colour,flesh*room*(.33+.60*hit)*s.hero_light)
    notch = abs(abs(y)-(.14+.52*st["pitch"]+.09*low))
    show(rgb,i,colour,(notch<.057+.079*hit)*st["post"]*front*hit*.75*s.hero_light)
    rgb *= min(1.,.15+f.energy*2.85)*(.84+.13*slam)
