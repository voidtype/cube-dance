"""A living Chain Of Strength. Two folded leaves, a gap and one violet silk
grub. Lime ants link up from opposite banks, the last few hanging in space.
When the bass returns they lock jaws across the gap and carry the grub
along the front, stitching the seam. The snare folds the leaves together.
At the second crossing two grubs sew in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chain Of Strength", "artist": "June Miller", "bpm": 172.0, "seconds": 223}
SWATCHES = {"jade": "#00a451", "jaw": "#adff1a", "leaf": "#26e624",
            "grub": "#8900ff", "silk": "#efcaff"}
KNOBS = {"tension": Knob(1., .32, 1.6), "larva": Knob(1., .55, 1.55)}
PADS = {"link up": Pad("fire","jaw"), "two grubs": Pad("hold","grub")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.77
    i = np.flatnonzero(front)
    # An unrolled U. From the middle of the gap it is half an edge
    # to either lip and another edge to the foot of the plant.
    reach = np.where(cube.posts,1.-.5*y,np.where(y>0,.5*abs(x),2-.5*abs(x)))
    u = np.sign(x)*reach
    # Each jaw has two segments. Stagger the legs on the four rods.
    rod = (z>.93) ^ (np.maximum(abs(x),abs(y))>.93)
    j = np.flatnonzero((abs(z)<=.77) & cube.rails)
    k = np.flatnonzero((z<-.77) & ~cube.corners)
    return dict(score=Score(),hero=Hero("lead",318,740),face=i,u=u[i],d=reach[i],rod=rod[i],
                cross=cube.diagonals[i],
                flank=j,depth=.5-.5*z[j]/abs(z[j]).max(),upper=y[j]>0,right=x[j]>0,
                far=k, tip=abs(reach[k]-.5), backrod=rod[k],
                time=0.,kick=9.,snap=9.,bite=9.,age=999.,start=0,second=False,
                linked=False, was=None, slack=.35, ants=0.,pull=0.,low=0.,turn=0,
                pitch=.5, passno=0, legs=0.,march=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",318,740),time=0.,kick=9.,snap=9.,bite=9.,age=999.,
                 start=0,second=False,linked=False,was=None,slack=.35,ants=0.,pull=0.,
                 low=0.,turn=0,pitch=.5,passno=0,legs=0.,march=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    # Both bass entries are tagged Verse 3, with no chorus marker.
    # Wait for sound at the phrase boundary. On a deck without phrases
    # use the return of weight after a rest instead.
    song = f.track if f.track and f.track.phrase else None
    phrase = song.phrase.name if song else None
    soon = 99.
    if song and song.next_phrase and song.next_phrase.name=="Verse 3":
        soon = max(0.,song.next_phrase_in/s.span)
    heard = f.energy>.13 and (e.rumble>.18 or e.kick or h.on or e.beat)
    arrives = phrase=="Verse 3" and v["was"]!=phrase and heard
    if phrase!="Verse 3" or heard:
        v["was"] = phrase
    # A second confirmation from the kick must not restart the crossing.
    if arrives or ((s.drop or not song and e.drop) and v["age"]>24) or f.pad["link up"].pressed:
        v["second"] = v["linked"] or bool(song and sum(p.name=="Verse 3" for p in song.phrases
                                                          if p.time<=song.elapsed+.08)>1)
        v.update(age=0.,start=e.beats,linked=True,passno=0,legs=0.,march=0.,slack=0.,pull=0.)
    if (phrase=="Verse 1" or s.calm>10) and v["age"]>16:
        v["linked"] = False
    age = v["age"]
    n = e.beats-v["start"]
    act = n//32%4
    shock = min(1.,max(0.,(11-age)/2))
    go = max(s.drive,shock)
    joined = (v["linked"] or shock>0) and soon>10
    twin = (v["second"] and joined) or f.pad["two grubs"].held
    v["kick"] = 0. if e.kick or age==0 else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] ^= 1
    if e.kick:
        v["ants"] = min(1.,v["ants"]+.065)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    low = float(v["low"])
    v["bite"] += b
    if h.note or (h.on and v["bite"]>.32 and abs(v["pitch"]-h.pitch)>.19):
        v.update(bite=0.,pitch=h.pitch,passno=v["passno"]+1)
        v["pull"] += .115+.07*h.pitch
    # Hand to hand, one link per note. On long bass tones they haul
    # together. A second line of workers runs underneath on its own feet.
    tug = v["pull"]*(1-np.exp(-b/.094))
    v["pull"] -= tug
    v["march"] += tug+b*(.038+.105*go+.12*shock)
    v["legs"] += b*(.38+.27*low+go*.58)
    k,snap = v["kick"],v["snap"]
    syllable = max(np.exp(-v["bite"]/.46),h.level)
    slack = 0. if joined else (.13+.25*(1-v["ants"])+.09*np.sin(v["time"]*.52))
    v["slack"] += (slack-v["slack"])*(1-np.exp(-b/.45))
    d,rod,u = v["d"],v["rod"],v["u"]
    # Two pointed leaves. When the jaws meet they unfold diagonally.
    # Bass makes the leaf blades fat. Their spines are cut out in black.
    corner = .5 if act%2==0 or not joined else 1.5
    if not joined:
        corner += .26*np.sin(.52*v["time"])*np.sign(u)
    elif n//8%2:
        corner += .18*np.cos(.73*v["time"])*np.sign(u)
    leaf = abs(d-corner)
    flex = .19*np.exp(-snap/.36)*f.knob["tension"]
    span = .107+.13*low+flex+.14*shock
    wing = (leaf<span)*(rod | (leaf<span*.54))*(~v["cross"])
    vein = abs(leaf-span)<.026
    buf = np.zeros((len(d),3),np.float32)
    def put(colour,mask):
        for ch in range(3):
            buf[:,ch] += colour[ch]*mask
    put(c["jade"],wing*(.48+.5*go))
    put(c["leaf"],vein*(.34+.52*low))
    put(c["jaw"],v["cross"]*(leaf<span)*(.32+.52*e.crack))
    # The living chain is stationary on top when loaded. Ants still
    # climb both posts towards it, and very visibly stamp on the kick.
    target = max(.0,v["slack"])
    pace = np.where(d>.53,v["legs"],.0 if joined else v["legs"]*.42)
    cell = d*(7 if act!=2 else 5)+pace+rod*.135
    step = cell-np.floor(cell)
    bridge = (d>=target)*(d<.81+.42*go+.21*shock)
    head = (step<.205)*bridge
    body = (step>.34)*(step<.575)*bridge
    put(c["leaf"],body*(.54+.34*low))
    put(c["jaw"],head*(.49+.24*go+.2*shock))
    foot = abs(d-(1.68-min(1.,k*1.41)*1.14))
    put(c["jaw"],(foot<.164)*max(0.,1-k)*go)
    # Bass swings the petioles in from the sides. They fold away entirely
    # when the workers stop pulling.
    stalk = 1.78-.39*low+.13*np.sin(v["time"]*.94)*np.sign(u)
    put(c["jade"],(abs(d-stalk)<.065+.115*low)*go*.88)
    # Snare pulls a stitch tight from opposite sides of the top rail.
    close = abs(d-.58*max(0.,1-1.55*snap))
    put(c["silk"],(close<.085)*max(0.,1-snap*1.3)*go*.79)
    if joined:
        thread = (d<.61)*(~rod)*((d<.28+.27*low) | (shock>.0))
        put(c["grub"],thread*(.32+.29*shock))
        if age<2.:
            put(c["silk"],(abs(d-age*.82)<.14)*.84)
    buf *= s.light*(.22+.78*min(1.,soon/8))
    # The violet grub has a segmented belly and a white silk gland.
    # After the crossing it gets handed all the way down to the nest.
    dist = (.74 if act in (0,2) else 1.43)
    pos = (abs((v["march"]+dist)%(4*dist)-2*dist)-dist) if joined else (.16+target+.32*v["pitch"])
    if not joined and n//8%2:
        pos *= -1
    if joined and act==3:
        pos = np.sign(pos)*(1.88-abs(pos))
    if age<2.:
        glide = .67*abs(1-age*1.5) if twin else .63-.68*age
        mix = min(1.,(2.-age)*1.5)
        pos = glide*mix + (abs(pos) if twin else pos)*(1-mix)
    rel = abs(u-pos) if not twin else abs(d-abs(pos))
    size = (.163+.09*syllable)*f.knob["larva"]
    skin = np.clip((size-rel)*50.,0,1)
    buf *= 1-.99*np.clip((size+.038-rel)*45,0,1)[:,None]
    put(c["grub"],skin*(.86+.42*syllable)*(.66+.34*(np.cos(66*rel)>.0)))
    put(c["silk"],(rel<.034+.019*syllable)*(.54+.52*syllable))
    rgb[v["face"]] = buf*s.hero_light

    # Unfold the outer leaves towards the audience in alternating pairs.
    z,upper,right = v["depth"],v["upper"],v["right"]
    pick = (right^upper)==bool(v["turn"])
    base = .12+.36*low+.24*shock
    tip = z-base+.18*(~pick)
    leaf = (tip<0)*(tip>-.43)*((z*9)%1<.65)
    vein = abs(tip)<.048
    wing = np.where(pick,1.,.22+.48*shock)
    show = s.light*min(1.,.16+soon/10)
    rgb[v["flank"]] = (c["jade"]*(leaf*(.34+.55*go))[:,None]+c["jaw"]*(vein*go*.62)[:,None])*(wing*show)[:,None]
    if joined or go>.45:
        pos = v["tip"]-.3*np.sin(v["time"]*.65)
        pane = (abs(pos)<.12+.10*low)*v["backrod"]
        rgb[v["far"]] = c["jade"]*(pane*(.32+.47*shock)*show)[:,None]
    rgb *= min(1.,.12+f.energy*3)*(.38+.62*min(1.,soon/3))
