"""The Bends. White bubbles ride two plum vessels from the floor to the roof.
Each guitar attack buckles a knee and jolts the clot of bubbles lodged in a joint.
The joints swell coral. A steel pressure door drops on them and crushes the foam
out of existence. Next two doors meet, then close on a slant and finally sideways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"The Bends", "artist":"Radiohead", "bpm":172.62, "seconds":246}
SWATCHES = {"blood":"#a22187", "ache":"#ff4661", "gas":"#d9f5ff",
            "steel":"#2077fc", "rim":"#63baff"}
KNOBS = {"bubbles":Knob(1.,.46,1.7), "depth":Knob(1.,.35,1.6)}
PADS = {"vent":Pad("fire","gas"), "clamp":Pad("fire","steel")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = np.flatnonzero(z>.79)
    # Distance along either ascending vessel from the middle of the bottom rail.
    a = np.abs(x[face])
    b = y[face]
    d = 2+b+np.sign(b)*np.maximum(0.,np.abs(b)-a)
    lane = (g.lane[face]-.5).astype(np.float32)
    axis = np.minimum(np.minimum(abs(x),abs(y)),abs(z))
    side = np.sign(x[face])
    elbows = np.flatnonzero((g.arm<.54)&(z>.79))
    outside = np.flatnonzero((z<.79)&(axis<.82))
    pipe = y[outside]+.84*z[outside]+.51*x[outside]
    coordinates = tuple((q+.065*(1-z)).astype(np.float32)
                        for q in ((1-y)*.5,1-abs(y),.5-.33*y-.17*x,1-abs(x)))
    braces = np.where(z>.75,1.,.53*(x*y>0.)).astype(np.float32)
    return dict(score=Score(),guitar=Hero("stab",355,1320), voice=Hero("voice",320,840),
                front=(face,d,side,lane), x=x,y=y,z=z, arm=g.arm.astype(np.float32),
                elbows=(elbows,g.near[elbows],g.arm[elbows],g.grain[elbows]),
                outside=outside, pipe=pipe, braces=braces, coordinates=coordinates, grain=g.grain,
                side=x[outside], rails=z[outside]>-.84,
                pocket=np.zeros(8,np.float32), pulse=9., crack=9., pinch=9.,
                knee=1, clock=0., stream=0., fold=0., depth=0., door=99., vent=9.,
                cycle=0, picked=0, blush=9., focus=3, lift=0.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.014)
    if j.size:
        k = i[j]
        light = a[j].astype(np.float32)
        for channel in range(3):
            rgb[k,channel] += tone[channel]*light


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(door=99.,pulse=9.,crack=9.,pinch=9.,vent=9.,blush=9.,cycle=0,fold=0.,
                 guitar=Hero("stab",355,1320),voice=Hero("voice",320,840))
        v["pocket"].fill(0.)
    h = v["guitar"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    voice = v["voice"].hear(f.audio,e,f.dt,s.span)
    v["clock"] += db
    t = v["clock"]
    v["door"] += db
    if s.drop or f.pad["clamp"].pressed:
        v.update(door=0., cycle=v["cycle"]+1)
        if s.drop and f.track and f.track.phrase:
            v["cycle"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
    v["pulse"] = 0. if e.kick else v["pulse"]+db
    v["crack"] = 0. if e.snap else v["crack"]+db
    v["vent"] = 0. if f.pad["vent"].pressed else v["vent"]+db
    v["pinch"] += db
    v["blush"] += db
    if h.note:
        v.update(knee=-v["knee"],pinch=0.)
    if voice.note:
        v["picked"] += 1
        v.update(focus=(3,5,7,1)[v["picked"]%4],blush=0.)
        v["pocket"][v["focus"]] += .31
    age = v["door"]
    press = min(1.,max(0.,(11-age)/3))
    drive = max(press,s.drive)
    kick = np.exp(-v["pulse"]/.49)
    snap = np.exp(-v["crack"]/.47)
    guitar = max(np.exp(-v["pinch"]/.55),.73*h.level)
    v["fold"] += (guitar-v["fold"])*(1-np.exp(-db/.13))
    v["depth"] += (e.rumble-v["depth"])*(1-np.exp(-db/.2))
    bass = v["depth"]
    v["stream"] += db*(.089+.10*drive+.24*kick+.064*voice.level+.55*np.exp(-v["vent"]))
    v["lift"] += db*(.34+.46*bass)
    speed = v["stream"]
    raw = .22+.78*drive
    dim = s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    alive = min(1.,.22+3*f.energy)
    # Discrete arrivals. A blocked elbow swells slowly even between syllables.
    load = v["pocket"]
    load[:] = np.clip(load + db*(.036+.045*bass-.08*load-.84*press-.5*np.exp(-v["vent"])),0.,1.)
    i,near,r,grain = v["elbows"]
    size = load[near]*(.22+.12*bass+.07*kick)*f.knob["depth"]
    pair = ((near==1)|(near==7)) == bool(e.beats//8%2)
    active = pair|(near==v["focus"])
    sore = np.clip((size-r)*19,0.,1.)*active
    add(rgb,i,c["ache"],sore*(.42+.29*drive))
    add(rgb,i,c["gas"],sore*(grain>.84)*np.exp(-v["blush"]/.48)*(near==v["focus"]))
    # The outer capillaries carry a much fainter return pulse towards the heart.
    i = v["outside"]
    pipe = v["pipe"]
    trail = (pipe+v["lift"]+.11*np.sin(6*pipe-t))%1.
    add(rgb,i,c["blood"],(trail<.09+.105*bass)*(.29+.29*drive)*v["rails"])
    add(rgb,i,c["ache"],(abs(trail-.49)<.057)*snap*raw*(v["side"]*v["knee"]>0))
    # Two elastic knees bend round opposite sides of the cube. The struck side
    # catches the bubbles for a moment while the other side straightens.
    i,u,x,lane = v["front"]
    bend = v["fold"]*np.where(x==v["knee"],.83,.38)
    joint = 2.22-bend+.14*np.sin(.85*t+x)
    gap = u-joint
    warped = u + bend*np.exp(-2.*gap*gap)
    clot = abs(gap)<.08+.135*v["fold"]
    add(rgb,i,c["ache"],clot*(.47+.48*guitar))
    wave = abs(u-.42-2.53*v["pulse"])
    add(rgb,i,c["ache"],np.clip((.28+.15*bass-wave)*6.,0.,1.)*raw)
    split = abs(abs(gap)-1.54*v["crack"])
    add(rgb,i,c["gas"],(split<.088)*np.exp(-v["crack"]/.82)*(.36+.45*drive))
    vein = (warped-.18*np.sin(t+u*3)+.07*x)%1.4
    add(rgb,i,c["blood"],(vein<.22+.23*bass)*(lane>-.18)*(~clot)*(.57+.31*drive))
    # Large clear bubbles with two bright rims, then strings of smaller ones
    # drifting up separate strips at slightly different rates.
    q = (warped-speed+x*.26+.20*lane)%1.29
    dist = abs(q-.64)
    width = (.08+.058*voice.level)*f.knob["bubbles"]
    ring = (dist<width)*(.32+.68*(dist>width*.44))
    tail = ((warped*2.65-speed*2.17+lane+x*.22)%1<.11*f.knob["bubbles"])*(v["grain"][i]>.37)
    add(rgb,i,c["gas"],np.maximum(ring,tail*.58)*(.67+.29*voice.level))
    rgb *= dim*alive
    # Recompression. The first front is flat, the next comes from both sides.
    # A hard double seal holds a moving bank of blue steel behind it.
    if press>0.:
        coord = v["coordinates"][(v["cycle"]-1)%4]
        p = min(1.,age/3.2)
        travel = .12+1.17*(1-(1-p)**2)
        crushed = np.clip((travel-coord)*13.,0.,1.)
        rgb *= (1.-press*crushed)[:,None]
        j = np.flatnonzero((crushed>.01)&(v["braces"]>0))
        along = v["arm"][j]
        # A set of ribs in the chamber wall advance a notch at a time with the drums.
        reach = .24+.13*bass+.08*kick
        body = (along<reach) | (abs(along-.77+.18*snap)<.081)
        # Front braces are solid. At the back only opposing braces support the door.
        depth = v["braces"][j]
        add(rgb,j,c["steel"],body*depth*press*crushed[j])
        add(rgb,j,c["rim"],(abs(along-reach)<.051)*depth*press)
        line = abs(coord-travel+.085)
        seal = np.flatnonzero(line<.096)
        add(rgb,seal,c["gas"],np.clip((.096-line[seal])*16,0.,1.)*press*.88)
