"""Save the World. The singer is the combination to a blue seed vault. Every
syllable slips a new tumbler into place as rust eats through the door from outside.
The kick blows the two halves apart. Saffron packets shoot out of cold storage
and Knife Party's growls cut a different row of acid green wheat with each bite.
The second release grows down from the roof as well, interlocking like shears."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Save The World - Knife Party Remix", "artist":"Swedish House Mafia, Knife Party",
        "bpm":125.0, "seconds":313}
SWATCHES = {"ice":"#238aff", "snow":"#b4f4ff", "rust":"#e43e0c",
            "grain":"#ffad09", "shoot":"#83ff04", "leaf":"#08a827"}
KNOBS = {"frost":Knob(1.,.4,1.55), "stalk":Knob(1.,.5,1.45)}
PADS = {"barrage":Pad("fire","grain"), "invert":Pad("toggle","shoot")}


def setup(cube):
    x,y,z = cube.xyz.T
    posts = np.flatnonzero(cube.posts)
    horizontal = cube.rails & (abs(z)>1.)
    face = np.flatnonzero(horizontal & (z>0))
    side = np.flatnonzero(cube.rails & ~horizontal)
    shelf = np.flatnonzero(horizontal & (z<0) & (y<0))
    corners = np.flatnonzero(cube.corners & (z>0))
    # The fracture surface cuts across the three different rods of each beam.
    lane = np.where(abs(x)<1.16,0,np.where(abs(z)<1.16,1,2))
    return dict(score=Score(), voice=Hero("voice",393,970), growl=Hero("bass",68,349),
                x=x,y=y,z=z,posts=posts,face=face,side=side,shelf=shelf,corners=corners,
                lane=lane[posts], cross=cube.diagonals[corners],
                crack=(.09*np.sin(28*x+11*z+8*y)+.05*np.cos(37*y+7*x)).astype('f'),
                kick=9.,clap=9.,pitch=.5,word=9.,tooth=0,shot=9.,hit=9.,turn=1,
                freeze=0.,clock=0.,pressure=0.,bar=0,second=False)


def paint(rgb,i,tone,value):
    k = np.flatnonzero(value>.01)
    rgb[i[k]] += tone*value[k,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",393,970),growl=Hero("bass",68,349),
                  kick=9.,clap=9.,pitch=.5,word=9.,tooth=0,shot=9.,hit=9.,turn=1,
                  freeze=0.,clock=0.,pressure=0.,bar=0,second=False)
    h,g = st["voice"],st["growl"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g.hear(f.audio,e,f.dt,s.span)
    st["clock"] += b
    t = st["clock"]
    st["word"] += b
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.19 and st["word"]>.23):
        st.update(word=0.,pitch=h.pitch,turn=-st["turn"])
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["hit"] += b
    st["shot"] += b
    if s.drop:
        st.update(bar=e.beats,second=s.drops%2==0,tooth=0)
        if f.track and f.track.phrase:
            # A fresh cue into the second chorus should still open the roof.
            st["second"] = any(p.kind=="chorus" and p.end<f.track.phrase.time
                               for p in f.track.phrases)
    if g.note or s.drop:
        st["hit"] = 0.
        st["tooth"] += 1
    n = e.beats-st["bar"]
    block,flip = n//8%2,n//16%2
    act = s.scene%4
    blast = np.clip((10-s.since)/2,0,1)
    live = max(s.drive,blast)
    crop = bool(s.drops and (s.storm>.62 or s.drive>.57 or blast))
    if (crop and (e.kick or s.drop)) or f.pad["barrage"].pressed:
        st["shot"] = 0.
    st["pressure"] += (max(g.level,e.rumble)-st["pressure"])*(1-np.exp(-b/.09))
    st["freeze"] += ((1-min(1.,s.togo/32))-st["freeze"])*(1-np.exp(-b/1.2))
    low,k,cl = st["pressure"],st["kick"],st["clap"]
    pop = max(np.exp(-st["word"]/.37),h.level)
    bite = max(np.exp(-st["hit"]/.35),.73*g.level)
    second = st["second"] ^ f.pad["invert"].active
    turn = st["turn"]
    # Seed shelf. The sealed packets have different labels and stay put.
    i = st["shelf"]
    x = st["x"][i]
    packet = ((x+1)*9).astype(int)
    for j,col in enumerate(("shoot","grain","rust","snow")):
        paint(rgb,i,c[col],(packet%4==j)*(abs(x*9-np.rint(x*9))<.17)*(.21 if crop else .48))
    # The far and near gates are linked by rails. During the song's build the
    # deadbolts withdraw to the back. At release they become seed cannons.
    i = st["side"]
    u,x,y = st["z"][i],st["x"][i],st["y"][i]
    flight = st["shot"]
    if flight<1.18:
        front = -.92+flight*3.45
        if second:
            front = 1.-abs(front-1.)
        delta = front-u-.17*np.sign(x*y)
        paint(rgb,i,c["grain"],np.clip(1.2-abs(delta)*2.2,0,1)*(.62+.29*blast))
        paint(rgb,i,c["shoot"],(delta>.24)*(delta<.93)*(np.sin(19*delta)>-.2)*.68)
    if not crop:
        bolt = .64-1.31*st["freeze"]-.56*e.thump
        paint(rgb,i,c["ice"],(abs(u-bolt)<.11+.115*low)*(.18+.38*live))
    # Blue lintel separates from the threshold. After release, the kick
    # ploughs a furrow and the snare sends the husks flying across the roof.
    i = st["face"]
    x,y = st["x"][i],st["y"][i]
    top = y>0
    edge = abs(x)
    if not crop:
        cut = .19+.44*e.thump+.19*np.sin(t*.37)*np.sign(y)
        sill = (edge>cut)&(edge<cut+.43*f.knob["frost"])
        fault = x*turn+st["crack"][i]+.23*np.sign(y)
        rust = (fault<-.74+.18*(s.scene%5)+1.21*st["freeze"])
        paint(rgb,i,c["ice"],sill*(~rust)*(.39+.33*live))
        paint(rgb,i,c["rust"],sill*rust*(np.cos(23*fault)>-.51)*.67)
        paint(rgb,i,c["snow"],(abs(edge-cut)<.083)*(.28+.38*pop))
    else:
        if second:
            top = ~top
        split = min(1.,k*1.85)
        d = abs(edge-(split if not block else 1-split))
        paint(rgb,i,c["grain"],(~top)*(d<.31)*max(.15,1-k))
        paint(rgb,i,c["leaf"],(~top)*(d>.35)*(edge<.18+.76*low)*.84)
        thresh = abs(x*(1-2*flip)-min(1.,cl*2.9-1.))
        paint(rgb,i,c["grain"],top*(thresh<.51)*max(0.,1-cl))
        paint(rgb,i,c["shoot"],top*(np.cos(15*x+st["tooth"])>.34)*(.34+.47*bite))
    # Each corner has two pieces. The cross stays frozen as its case corrodes.
    i = st["corners"]
    cross = st["cross"]
    rank = (st["x"][i]>0)*2+(st["y"][i]>0).astype(int)
    selected = (rank+n//4)%4
    if not crop:
        rot = selected < (1+int(3*st["freeze"]))
        paint(rgb,i,c["ice"],cross*(~rot)*(.32+.37*low))
        paint(rgb,i,c["rust"],(~cross)*rot*(.28+.52*e.crack))
    else:
        pair = (st["x"][i]*st["y"][i]>0)==bool((n//2+block)%2)
        if second and blast:
            pair = st["y"][i]<0
        paint(rgb,i,c["shoot" if second else "grain"],cross*(pair|bool(blast))*(.38+.47*e.crack+.14*blast))
        paint(rgb,i,c["grain" if second else "leaf"],(~cross)*(~pair)*(.37+.55*low))
    # Tall door halves. A vocal note puts the white notches on opposite
    # sides of the centreline. Pitch determines their separation.
    i = st["posts"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    near = z>0
    lane = st["lane"]
    side = np.sign(x)
    if not crop:
        notch = (.16+.61*st["pitch"])*turn*side
        fissure = y+st["crack"][i]+.23*side
        rust = fissure<(-.97+.31*(s.scene%4)+1.26*st["freeze"])
        panel = abs(y-notch)
        solid = (panel>.24)&(panel<.24+(.34+.17*low)*f.knob["frost"])
        power = np.where(near,1.,.14*live)
        paint(rgb,i,c["ice"],solid*(~rust)*power*(.41+.24*low))
        paint(rgb,i,c["rust"],solid*rust*(np.sin(18*fissure)>-.6)*power*.72)
        back = abs(y-(.81-1.64*min(1.,cl*1.5))*side)
        paint(rgb,i,c["snow"],(back<.16)*power*max(0.,.54-cl))
        rgb *= s.light*max(.13,min(1.,s.togo/8))*(.48+.34*min(1.,s.opened/32))
        paint(rgb,i,c["snow"],(panel<.08+.10*pop)*near*(.39+.51*pop)*s.hero_light)
    else:
        # One blade per rod, pruned independently. Alternate banks of
        # blades bite from above in the second release, then swap halves.
        direction = np.ones_like(y)
        if second:
            direction = np.where((lane==block)&(x*turn>0),1.,-1.)
        elif act in (1,3):
            direction = np.where((x<0)^bool(flip),1.,-1.)
        seq = (lane+st["tooth"]+2*(x>0)+block)%3
        tip = (.43+.35*(2-seq)+.63*low+.33*bite)*f.knob["stalk"]
        tip = np.minimum(1.97,tip+.34*blast+.16*np.sin(t*1.9+side))
        behind = tip-(1+direction*y)
        width = .27+.19*low+.27*blast
        blade = (behind>0)&(behind<width)
        barbs = (behind>width+.12)&(np.sin(behind*(16 if flip else 23))>.41)
        strength = np.where(near,1.,.20+.28*blast)
        paint(rgb,i,c["leaf"],barbs*strength*(.43+.52*live))
        paint(rgb,i,c["shoot"],blade*strength*(.58+.46*bite))
        paint(rgb,i,c["grain"],(abs(behind)<.095)*strength*(.44+.54*bite))
        if s.since<2.:
            # Fragments of blue door fly apart from its centre seam.
            ice = abs(abs(y)-.9*s.since)<.33
            paint(rgb,i,c["ice"],ice*near*max(0.,1.-s.since*.56))
        rgb *= s.light*(.8+.2*blast)
    rgb *= min(1.,.21+f.energy*3.6)
