"""The Hurting. A bruise surfaces on a low corner. Its maroon heart pulses
under a ragged plum stain, with a sulphur rim. The snare presses a pale dent
into it and each phrase sends a shiver further out. At the drop it empties
upward, turning rose at the ceiling. First one side heals, then the other.
The second time two bruises well up together and join across the lintel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Hurting", "artist": "LSB", "bpm": 174.0, "seconds": 405}
SWATCHES = {"blood": "#ab0936", "plum": "#850ecd", "rim": "#f2ba26",
            "blush": "#ff3678", "pale": "#ffcfde"}
KNOBS = {"spread": Knob(1., .55, 1.4), "ache": Knob(1., .5, 1.7)}
PADS = {"press": Pad("fire","pale"), "release": Pad("fire","blush")}


def setup(cube):
    x,y,z = (cube.xyz/2.6).T
    # Four origins on the crowd face. Use a slightly different rate of
    # seepage along each chord so the edge of the stain has a torn fringe.
    fields = []
    for side, up in ((-1,-1),(1,-1),(-1,1),(1,1)):
        a,b,c = .5-side*x,.5-up*y,.5-z
        r = a+b+c*1.08
        mottled = .043*np.sin(31*r+7*a)+.024*np.sin(65*r-12*b)+.011*np.sin(140*r)
        i = np.flatnonzero(r<1.95)
        fields.append((i,r[i]+mottled[i],(a-b)[i],c[i],r[i]))
    return dict(hero=Hero("voice",315,1040),score=Score(),fields=fields,
                kick=12.,press=12.,age=999.,clock=0.,low=0.,second=False,
                notes=[],pulse=0.,swell=0.)


def paint(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.016)
    rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=12.,press=12.,age=999.,clock=0.,low=0.,notes=[],
                 pulse=0.,swell=0.,second=False,hero=Hero("voice",315,1040))
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["press"] = 0. if e.snap or f.pad["press"].pressed else v["press"]+b
    if f.pad["press"].pressed:
        v["pulse"] = 1.
    v["pulse"] *= np.exp(-b/.75)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.26))
    if s.drop or f.pad["release"].pressed:
        v.update(age=0.,notes=[],second=s.drops>=2)
        if f.track and f.track.phrase:
            v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))>1
    t,age,low = v["clock"],v["age"],v["low"]
    lift = min(1.,max(0.,(10-age)*.5))
    go = max(lift,s.drive)
    second = v["second"]
    released = age < 12 or (s.storm>.54 and s.calm<5)
    scene = (s.scene+2*int(second))%5
    # Each long chorus changes the point of pressure. Up high it heals
    # from the inside out. The next beat finds a tender spot below it.
    if released:
        step = int(age/(16 if scene in (0,3) else 8))
        side = (step+int(second))%2
        high = scene in (0,2) or (step%2==0 if scene==1 else step%4<2)
        if age<10:
            high = True
        origin = side+2*int(high)
    else:
        side = int(s.drops>0)
        origin = side
    # The initial pressure takes several bars to come up through the skin.
    v["swell"] += (1.-v["swell"])*(1-np.exp(-b/6))
    swell = v["swell"]
    throb = .5+.5*np.sin(t*.39+1.2*low)
    hit = max(0.,1-v["kick"]*1.45)
    press = max(0.,1-v["press"]*1.32)
    squeeze = max(press*(.48+.52*go),v["pulse"])
    size = (.35+.24*go+.15*low+.13*throb+.11*hit)*f.knob["spread"]
    size *= .52+.48*swell
    if released:
        size *= .86+.09*(scene==1)
    if h.note:
        v["notes"] = v["notes"][-2:]+[[0.,origin,h.pitch]]
    # Uneven concentric layers with an unlit cleft just inside the yellow.
    def stain(k,radius,weight,healed):
        i,d,lean,depth,r = v["fields"][k]
        stretch = .08*np.sin(.65*t+lean*5)+.13*(low-.4)*lean
        edge = radius+stretch-d
        touch = np.abs(r-(.29+.21*throb))
        pinch = np.clip((.35-touch)*6,0,1)*squeeze
        edge -= .17*pinch
        pigment = np.clip((edge-.104)*18,0,1)*weight*(1-.81*pinch)
        core = np.clip((.36+.22*hit+.18*low-d)*8,0,1)
        paint(rgb,i,c["blood"],pigment*core*(.69+.38*hit))
        paint(rgb,i,c["blush"] if healed else c["plum"],pigment*(1-.92*core)*(.79+.2*low))
        rim = np.clip((.082-abs(edge))*46,0,1)*weight
        paint(rgb,i,c["pale"] if healed else c["rim"],rim*(.79+.21*e.air))
        paint(rgb,i,c["pale"],pinch*weight*.85)
        # The kick drives a second, darker red ring out through the heart.
        push = abs(r-.14-v["kick"]*.86)
        paint(rgb,i,c["blush"],(push<.14)*max(0.,1-v["kick"])*go*weight*.77)

    opening = min(1.,.36+age/1.28)
    strength = (.75+.18*go+.23*lift)
    stain(origin,size,strength*opening,origin>=2)
    if released:
        # A second patch crosses the front diagonally, or meets its twin
        # edge to edge. In the second release they start exactly together.
        other = origin ^ (1 if scene in (0,2,4) else 3)
        scale = .75+.22*np.cos(.49*age+scene)
        if age<10:
            scale = 1. if second else .62
        stain(other,size*scale,(.70+.31*lift)*opening,other>=2)
    elif t>12:
        stain(1-side,size*(.52+.16*np.sin(.31*t)),.43+.28*go,False)
    if age<1.6:
        # A final contraction at the root before the stain leaves it.
        i,d,lean,depth,r = v["fields"][side]
        snap = np.clip((.72-d)*7,0,1)*max(0.,1-age*1.45)
        paint(rgb,i,c["blush"],snap)
        paint(rgb,i,c["pale"],snap*(r<.29)*.64)
    if age<3:
        # Hollow out the old stain and draw the colour up through the front.
        for k in ([0,1] if second else [side]):
            i,d,lean,depth,r = v["fields"][k]
            front = .52+age*.76
            wave = front-r
            show = np.clip((wave+.14)*8,0,1)*np.clip((.72-wave)*4,0,1)
            show *= np.clip((.63+depth-lean)*3,0,1)*np.clip((1.04-depth)*4,0,1)
            paint(rgb,i,c["plum"],show*np.clip(1.25-r,0,1))
            paint(rgb,i,c["blush"],show*np.clip(r+.08,0,1))
            paint(rgb,i,c["pale"],show*(abs(wave)<.14)*.78)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    # A voiced shiver. The interval between the two ridges is the pitch.
    for note in v["notes"]:
        a,k,pitch = note
        i,d,lean,depth,r = v["fields"][k]
        gap = r-(.25+pitch*.38+a*.59*f.knob["ache"])
        band = np.clip((.085-abs(gap))*24,0,1)
        echo = (abs(gap+.15+.16*pitch)<.043)
        power = max(0.,1-a/1.6)*s.hero_light*(.8+.22*h.level)
        paint(rgb,i,c["blush"],echo*power)
        paint(rgb,i,c["pale"],band*power)
        note[0] += b
    v["notes"] = [n for n in v["notes"] if n[0]<1.6]
    rgb *= min(1.,.17+3.8*f.energy)
