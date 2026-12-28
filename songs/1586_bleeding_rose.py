"""Passing Me By. Four inks climb wet paper. The grey tide line leads,
three stains almost draw level, then a syllable sends the rose past them.
Kicks re-wet the blots below and the snare spatters their leading edges.
At the hook the rose slips clean over the top and out of sight. The three
left behind bleed upwards. Next time she leaves a counterprint on the way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Passing Me By", "artist":"The Pharcyde", "bpm":174.12, "seconds":301}
SWATCHES = {"navy":"#303da9", "rust":"#c63419", "olive":"#a6b128",
            "rose":"#ff0a69", "petal":"#ff9cba", "damp":"#a39b98"}
KNOBS = {"wick":Knob(1,.52,1.65), "bleed":Knob(1,.48,1.45)}
PADS = {"overtake":Pad("fire","rose"), "counterprint":Pad("toggle","olive")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Each post is a strip of paper folded onto the rails at both ends.
    # Follow the fibres up and around the lip, then across the lintel.
    side = np.abs(z)<np.abs(x)
    bend = np.maximum(0.,.91-np.minimum(abs(x),abs(z)))
    coord = np.where(a.post,y,np.sign(y)*(.79+bend+.34*(abs(y)-.88)))
    grain = a.grain
    fibre = .082*(a.lane.astype(np.float32)-.5)+.044*np.sin(13*coord+4*x+2*z)+.052*(grain-.5)
    strips = []
    for sign in (-1,1):
        i = np.flatnonzero((x*sign>0)&(z>0))
        strips.append((i,coord[i]+fibre[i],grain[i],side[i]))
    floor = np.flatnonzero((y<-.73)&~cube.posts)
    sky = np.flatnonzero((y>.73)&~cube.posts)
    return dict(hero=Hero("voice",290,1090),score=Score(),strips=strips,sky=sky,
                floor=floor,dx=x[sky],dz=z[sky],fleck=grain[sky],grain=grain[floor],
                rim=np.where(side[floor],z[floor],x[floor]),z=z[floor],
                phase=0.,clock=0.,rose=.14,low=0.,note=9.,leap=0.,pitch=.4,
                kick=9.,snare=9.,send=99.,scene=0,hand=0,copy=0)


def stain(rgb,i,tone,w):
    j = np.flatnonzero(w>.014)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,1090),phase=0.,clock=0.,rose=.14,low=0.,
                 note=9.,leap=0.,kick=9.,snare=9.,send=99.,scene=0,hand=0,copy=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    if s.drop or f.pad["overtake"].pressed:
        v.update(send=0.,phase=.65,rose=.76,scene=e.beats,copy=v["copy"]+1)
        if s.drop and f.track and f.track.phrase:
            v["copy"] = max(s.drops,sum(q.kind=="chorus" and
                (not a or f.track.phrases[a-1].kind!="chorus")
                for a,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.3*s.span))
            v["hand"] = v["copy"]%2
    else:
        v["send"] += b
    age = v["send"]
    n = e.beats-v["scene"]
    strength = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,strength)
    voice = h.note or (h.on and v["note"]>.34 and abs(h.pitch-v["pitch"])>.22)
    v["note"] += b
    if voice:
        v.update(note=0.,pitch=h.pitch,leap=.19+.20*h.pitch)
    leap = v["leap"]*(1-np.exp(-b/.15))
    v["leap"] -= leap
    k,j,low = v["kick"],v["snare"],v["low"]
    t = v["clock"]
    pull = f.knob["wick"]
    bleed = f.knob["bleed"]
    # The long wet front travels on a different time scale to the
    # syllables. A new sheet reverses the race left to right.
    v["phase"] += b*pull*(.037+.027*go+.017*low)
    if v["phase"]>=1 and age>=8:
        v.update(phase=0.,hand=1-v["hand"],rose=.06)
    if age<8:
        v["phase"] = min(.95,v["phase"])
    progress = v["phase"]
    v["rose"] += (progress+.06-v["rose"])*(1-np.exp(-b/1.25))+leap*.54
    leader = min(.99,v["rose"])
    act = (n//32+v["copy"])%3
    high = -.72+1.52*progress
    rose = -.70+1.56*leader
    if age<8:
        rose = .51+1.42*age
    power = (.65+.27*go+.21*strength)*(.25+.75*min(1.,s.togo/8))
    bloom = .65*np.exp(-v["note"]/.38)+.35*h.level
    # The foot of the paper. A kick squashes each round pool wide,
    # and its pitted edge draws back more slowly than the centre.
    i,r = v["floor"],v["rim"]
    pools = ("olive","navy","rust","rose")
    if v["hand"]==0:
        pools = pools[::-1]
    depth = np.where(v["z"]>.73,1.,np.where(v["z"]<-.73,.06,.37+.29*go))
    for a,name in enumerate(pools):
        centre = (a-1.5)*.48+.055*np.sin(t*.51+a)
        d = abs(r-centre+.07*(v["grain"]-.5))
        width = .074+.064*low+.169*np.exp(-k/.43)
        patch = np.clip(1.32-d/width,0,1)
        if age<8:
            if name=="rose":
                continue
            patch *= .21+.61*e.thump
        elif a%2==n//8%2:
            patch *= .12+.82*e.thump
        stain(rgb,i,c[name],patch*power*depth*(.59+.58*e.thump))
    # A dry brush of dots breaks free from the wet line on each snare.
    i,x,z = v["sky"],v["dx"],v["dz"]
    reach = 1.05-1.45*min(1.,j*.72)
    grain = v["fleck"]
    spray = np.clip(1.2-abs(abs(x)-reach+.28*(grain-.5))/.38,0,1)
    stain(rgb,i,c["damp"],spray*(grain>.35)*max(0.,1-j*.74)*power*(z>0))
    # The three slower pigments separate instead of mixing to white.
    for side,(i,u,dust,fold) in enumerate(v["strips"]):
        here = side==v["hand"]
        wet = high+.24+.054*np.sin(t*.31+side*2.2)
        band = abs(u-wet)
        stain(rgb,i,c["damp"],np.clip(1.6-band/.059,0,1)*power*.56)
        if not here:
            pigments = (("olive",.02),("rust",.56)) if act!=1 else (("rust",.02),("navy",.56))
        else:
            pigments = ((("navy" if act!=1 else "olive"),.34),)
        for name,gap in pigments:
            peak = high-gap+.15*low+.09*np.sin(t*.47+gap*9)
            if age<8:
                peak = .58-gap+.60*min(1.,age*.32)+.18*np.sin(age*2+side*2)
            dist = peak-u
            length = (.34+.29*low+.17*go+strength*(.77+.29*fold))*bleed
            smear = np.clip(1-dist/length,0,1)*np.clip(1.2+dist/.12,0,1)
            if gap>.5:
                smear *= (dist>-.12)
            stain(rgb,i,c[name],smear*power*(.68+.32*dust))
            edge = abs(dist+.44*min(1.,j))
            stain(rgb,i,c[name],(edge<.11)*max(0.,1-j)*power)
        # A print left by the second pass peels down from the far lip.
        if not here and v["copy"]%2==0 and age<8:
            print_gap = abs(u-(1.23-1.85*(age/8)**1.6))
            print_ink = np.clip(1.5-print_gap/.19,0,1)
            rgb[i] *= 1-.93*print_ink[:,None]
            stain(rgb,i,c["rose"],print_ink*power)
        if here or f.pad["counterprint"].active:
            # Each word pulls out one vivid tip with a translucent trail.
            delta = (rose if here else rose-.34)-u
            fresh = np.clip(1.4-abs(delta)/(.126+.092*bloom),0,1)
            stem = np.clip(1-delta/(.38+.4*bloom),0,1)*(delta>0)
            dye = np.maximum(fresh,.68*stem)*(.85+.36*bloom)
            rgb[i] *= 1-.70*np.minimum(1,dye[:,None])
            stain(rgb,i,c["rose"],dye*s.hero_light)
            stain(rgb,i,c["petal"],fresh**3*bloom*.77*s.hero_light)
    rgb *= s.light
    if age<8:
        # For one beat the rose flies over the lip. Its absence leaves
        # three long, combed-out fans stretching back along the ceiling.
        i = v["sky"]
        x = x*(1-2*v["hand"])
        d = z-(1.73-age*1.52)
        stain(rgb,i,c["rose"],(abs(d)<.42)*(x<-.72)*1.16*s.hero_light)
        for a,name in enumerate(("navy","olive","rust")):
            ink = abs(x-(a-1)*.61+.083*np.sin(t*1.46+z*4+a*3))
            strip = np.clip(1.38-ink/(.21+.16*low),0,1)
            gap = abs(x+.66-.21*(age%6))
            strip *= np.clip((gap-.085)*12,0,1)
            stain(rgb,i,c[name],strip*(z>-.55)*(.64+.40*grain)*power*s.light)
    rgb *= min(1.,.15+3.3*f.energy)
