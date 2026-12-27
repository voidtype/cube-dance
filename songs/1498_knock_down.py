"""Knock Down. The waist of a hollow concrete tower is held by a few red bolts.
Each grind of bass kinks it further and lights the next charge under its skirt.
The rim buckles on the drop and sits down into the floor, blowing dust back up
the four columns. The break rebuilds it with a fault down the middle. The two
halves of the second tower go down separately, one beating against the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Knock Down", "artist": "Joe Ford", "bpm": 172.0, "seconds": 304}
SWATCHES = {"cement": "#a5aac0", "lime": "#ffeedb", "fuse": "#ff0e00",
            "dust": "#dc7126", "oxide": "#922010"}
KNOBS = {"twist": Knob(1.,0.,2.), "dust": Knob(1.,.1,1.6)}
PADS = {"demolish": Pad("fire","fuse"), "rebuild": Pad("hold","cement")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    post = np.flatnonzero(cube.posts)
    top = np.flatnonzero((cube.rails|cube.corners)&(y>0))
    base = np.flatnonzero((cube.rails|cube.corners)&(y<0))
    # Order the detonators from the centre of the crowd rail to the rear.
    dist = np.where(abs(z)>abs(x),np.where(z>0,abs(x),4-abs(x)),2-z)
    width = abs(x)+abs(z)
    rank = (width[post]-width[post].min())/np.ptp(width[post])
    return dict(hero=Hero("bass",48,255), score=Score(), post=post, top=top, base=base,
                y=y[post], side=np.sign(x[post]), front=z[post]>0, rank=rank, dist=dist,
                face=np.where(z>.67,1.,np.where(z>-.67,.56,.29)).astype(np.float32),
                hand=np.sign(x), grit=cube.rng.random(cube.n).astype(np.float32),
                start=0,verse=0,boom=99.,clock=0.,kick=9.,slap=9.,charge=0,grind=9.,strain=0.,pitch=.3)


def add(rgb,i,tone,amount):
    l = np.flatnonzero(amount>.01)
    rgb[i[l]] += amount[l,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",48,255),start=0,verse=0,boom=99.,kick=9.,slap=9.,charge=0,grind=9.,strain=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    st["boom"] += b
    if s.drop:
        st.update(verse=s.drops,start=e.beats,boom=0.)
        if f.track and f.track.phrase:
            st["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12) or s.drops
    if f.pad["demolish"].pressed:
        st["boom"] = 0.
    if f.pad["rebuild"].held:
        st["boom"] = 99.
    second = st["verse"]>0 and st["verse"]%2==0
    age = st["boom"]
    big = min(1., max(0.,(10-age)/2))
    n = e.beats-st["start"]
    turn = 1-2*(n//8%2)
    double = (n//16%2)==1
    act = (s.scene+int(second))%4
    wreck = (s.drops and s.storm>.57 and s.calm<5 and not f.pad["rebuild"].held) or big>0
    power = max(big,s.drive)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    st["grind"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["grind"]>.24):
        st.update(grind=0.,charge=(st["charge"]+1)%8,pitch=h.pitch)
    st["strain"] += (h.level-st["strain"])*(1-np.exp(-b/.14))
    bass = st["strain"]
    k,a = st["kick"],st["slap"]
    hit = np.exp(-st["grind"]/.42)
    t = st["clock"]
    # Each section is cast between two formwork joints. As the bass bites,
    # the thin inner strips at the waist slide out of alignment.
    i,y,side = st["post"],st["y"],st["side"]
    view = st['front'].astype(np.float32)
    lean = side*(.08+.32*bass)*turn*f.knob["twist"]
    if age<6:
        delay = 1.44*(side<0) if second else .25*side+.25
        fall = np.clip((age-delay)/(2.35 if second else 2.75),0,1)**1.72
        crown = .92-1.76*fall
        lean = lean*np.cos(4*age)
    elif wreck:
        step = (side*turn>0) if (double or second) else 1.
        # Aftershock. The kick drops a slab, the bass hoists it back up.
        crown = .32+.40*bass+lean-.95*step*np.exp(-k/.41)
        if act==2:
            crown = .42*np.sin(t*1.57+side)+lean-.51*e.thump
        elif act==3:
            crown = .74-1.32*abs(np.sin(t*.77+lean))
    else:
        crown = .88-.21*e.thump+lean*.26
    waist = .18+lean
    radius = .09+.84*(y-waist)**2
    shutter = (st["rank"]<radius)&(y<crown-.10)
    joint = (y+.25*lean)*(4 if double else 3)
    rib = abs(joint-np.rint(joint))
    if not wreck or age<3.8:
        add(rgb,i,c["cement"],shutter*(rib>.115)*view*(.22+.18*power+.18*e.thump))
        add(rgb,i,c["oxide"],(rib<.046)*(y<crown)*view*(.46+.5*bass))
    else:
        # Torn reinforcing rods exposed underneath the descending slabs.
        rebar = (y<crown-.23)&(st["rank"]<.34)&(rib>.16)
        add(rgb,i,c["oxide"],rebar*view*(.4+.74*bass))
    rim = abs(y-crown)
    add(rgb,i,c["cement"],(rim<.155+.14*big)*view*(.64+.39*power))
    add(rgb,i,c["lime"],(rim<.068)*view*(.3+.66*e.thump+.45*big))
    # Compressing air, then a gritty outward roll with a hard leading edge.
    wave = (age-2.3) if 2.3<age<5.6 else k
    pos = -1.02+wave*(1.28 if age<6 else 2.34)
    behind = pos-y+.14*side*turn+.25*st["grit"][i]
    cloud = np.clip(1-behind/(.54+.48*big),0,1)*(behind>0)
    add(rgb,i,c["dust"],cloud*(view+.30*(~st['front']))*(.27+.73*power)*f.knob["dust"]*(1.26 if wreck else .65))
    # The snare opens a fracture from one side of the rim. Alternating
    # eighths of the circumference fold away in the first two beats.
    j = st["top"]
    u = st["dist"][j]
    face = st['face'][j]*(u<1.48)
    sector = np.floor(u*2)
    missing = ((sector+double)%2==0)&(st["hand"][j]==turn)
    if age<3:
        ledge = (age<.42+.49*(sector%3)+.44*(st["hand"][j]>0))
    elif wreck:
        ledge = (abs(u-.94-.42*np.sin(t*.8))<.36)
    else:
        ledge = (u<1.11)&(~missing | (s.opened<8))
    add(rgb,j,c["cement"],ledge*face*(.29+.18*power+.51*big))
    cut = abs(u-3.46*a-.12)
    add(rgb,j,c["lime"],(cut<.45)*face*max(0.,1.35-a)*power)
    add(rgb,j,c["fuse"],(cut<.18)*(u<1.6)*power*(a<1.2))
    j = st["base"]
    u = st["dist"][j]
    tooth = u*2
    cell = np.floor(tooth)
    lead = (cell==st['charge']%3)&(st['hand'][j]==(1 if st['charge']%2 else -1))
    live = (u<1.65) & (cell<=st['charge']) & (abs(tooth-cell-.5)<.155)
    add(rgb,j,c["fuse"],live*(.54+.38*e.thump))
    if wreck:
        spread = abs(u-(.33+1.92*e.rumble))
        add(rgb,j,c["dust"],(spread<.36+.14*big)*(u<2.15)*st["face"][j]*(.65+.6*bass))
        add(rgb,j,c["fuse"],(u<.21+1.22*e.thump)*(.36+.46*power))
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/8)))*(1-.18*hit)
    # The broken waist is a red-hot jagged slit, echoed by the active charge.
    g = abs(y-waist-.18*(st["rank"]-.5))
    hot = (.33+.56*bass+.34*hit)*view*s.hero_light*min(1.,max(0.,s.togo/2))
    add(rgb,i,c["fuse"],(g<.08+.18*bass)*hot)
    add(rgb,i,c["lime"],(g<.052)*hit*view*s.hero_light)
    add(rgb,j,c["lime"],lead*(.3+.71*hit)*s.hero_light)
    rgb *= min(1.,.14+f.energy*3.2)*(1+.32*big)
