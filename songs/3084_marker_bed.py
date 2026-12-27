"""Correlation. Two violet drill cores recording the bass in layers, each a
different depth below ground. The drill bites down on a growl. Sulphur inclusions
appear on both sides of the fault. The drop finds the missing offset and every
bed lines up. A quake splits the rock again in great steps. Second time the
mountain has folded, the match is upside down, and the crack runs sideways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Correlation", "artist":"Mefjus, Rido", "bpm":172.0, "seconds":301}
SWATCHES = {"basalt":"#4f0da9","quartz":"#a32fff","sulphur":"#c3ff00","bit":"#f5ffbb"}
KNOBS = {"slip":Knob(1.,0.,1.65),"bore":Knob(1.,.45,1.65)}
PADS = {"align":Pad("hold","sulphur"),"quake":Pad("fire","quartz")}


def setup(cube):
    x,y,z = cube.xyz01.astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    cross = abs(x[r]-.5)<abs(z[r]-.5)
    u = np.where(cross,x[r],z[r])
    # Fourteen beds of different thickness, periodically renewed by the bass.
    return dict(score=Score(),hero=Hero("bass",51,239),tone=Hero("lead",294,485),
                i=i,r=r,j=j,up=y[i],sign=np.sign(x[i]-.5),face=z[i]>.5,
                skew=.019*cube.normals[i,0],u=u,top=y[r]>.5,
                near=(z[r]>.5)&cross,cross=cross,depth=z[r]>.48,
                upper=y[j]>.5,right=x[j]>.5,diag=cube.diagonals[j],front=z[j]>.5,
                widths=np.array([.2,.33,.07,.25,.13,.28,.0,.18,.31,.08,.12,.27,.09,.26],np.float32),
                start=0,side=1,marker=2,head=1,count=0,clock=0.,offset=.24,
                pitch=.4,note=9.,hit=9.,snap=9.,quake=99.,low=0.,swing=1,glint=9.)


def lay(rgb,i,c,a):
    k = np.flatnonzero(a>.012)
    rgb[i[k]] += a[k,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["widths"][:] = [.2,.33,.07,.25,.13,.28,.0,.18,.31,.08,.12,.27,.09,.26]
        v.update(hero=Hero("bass",51,239),tone=Hero("lead",294,485),start=0,
                 clock=0.,note=9.,hit=9.,snap=9.,quake=99.,low=0.,glint=9.,
                 count=0,offset=.24,head=1,marker=2)
    h,tone = v["hero"],v["tone"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    tone.hear(f.audio,e,f.dt,s.span)
    for key in ("clock","note","hit","snap","quake","glint"):
        v[key] += b
    if s.drop:
        # When cued into the second build, count contiguous chorus groups
        # on the deck so the inverted core survives a jump.
        count = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            count = max(count,sum(p.kind=="chorus" and (not m or phrases[m-1].kind!="chorus")
                                  for m,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(start=e.beats,offset=0.,count=count,marker=3,head=3)
    if s.drop or f.pad["quake"].pressed:
        v["quake"] = 0.
    if e.kick or s.drop:
        v.update(hit=0.,side=-v["side"])
    if e.snap:
        v.update(snap=0.,swing=-v["swing"])
    t,q = v["clock"],v["quake"]
    n = e.beats-v["start"]
    act = (n//32+v["count"])%3
    flip = (v["count"]==2) ^ bool(n//16%2 and v["count"])
    lock = f.pad["align"].held or q<8
    invert = flip and lock
    open_ = np.clip((10-q)/2,0,1)
    go = max(s.drive,open_)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    low = v["low"]
    kick = np.exp(-v["hit"]/.38)
    clap = np.exp(-v["snap"]/.51)
    # A stepped offset, first measured in whole strata, then fractions.
    # A snare dislodges one side. Both cores seat hard on the drop.
    slip = (.29,-.18,.115,-.35)[n//8%4]
    if s.drops and go>.45:
        slip *= .57 if act!=2 else -1.15
    slip += v["swing"]*clap*(.09+.09*go)
    slip *= f.knob["slip"]*(1-.84*e.lift)
    v["offset"] = 0. if lock else v["offset"]+(slip-v["offset"])*(1-np.exp(-b/.18))
    # Cut and store the section just drilled. A high overtone leaves a
    # fossil at a particular depth that survives the next few cuts.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.125 and v["note"]>.36):
        v["head"] = (v["head"]+(2 if h.pitch>.55 else 1))%7
        v["pitch"],v["note"] = h.pitch,0.
        v["widths"][v["head"]] = .14+.22*h.level+.04*h.pitch
        v["widths"][v["head"]+7] = .10+.23*h.pitch
    if tone.note:
        v["glint"] = 0.
        v["marker"] = 1+int(4.95*tone.pitch)
    drill = max(.65*h.level,np.exp(-v["note"]/.44))
    glow = max(.56*tone.level,np.exp(-v["glint"]/.52))
    # Posts, two halves of the same sample. The rear pair is the core
    # still in the earth, seen through a much shorter opening.
    i = v["i"]
    side,up,front = v["sign"],v["up"],v["face"]
    y = np.where((side>0)&flip,1-up,up)
    shunt = .065*np.sin(.79*t)+.06*kick
    if q<8:
        shunt = .19*np.sin(q*.785)
    sample = y+side*v["offset"]*.5+shunt+v["skew"]*(1+low)
    a = sample*7
    cell = np.floor(a).astype(np.int16)
    d = abs(a-cell-.5)
    which = cell%7 + 7*(~front)
    width = v["widths"][which]*(.70+.31*low)
    layer = np.clip((width-d)*25,0,1)
    core = np.where(front,1.,go*(.48+.36*open_)*((up<.31+.36*open_)|(side==v["side"])))
    # Only expose the centre of the samples in a breakdown.
    length = np.clip((.25+.32*go-abs(up-.48))*14,0,1)
    core *= length
    matrix = c["sulphur"] if invert else c["basalt"]
    crystal = c["sulphur"] if invert else c["quartz"]
    rock = layer*core*(.64 if invert else .83+.41*low)
    lay(rgb,i,matrix,rock)
    lay(rgb,i,crystal,(d<width*.67)*core*(.43+.42*go+.36*kick))
    marker = (cell%7==v["marker"])
    fossil = marker*(d<.31+.09*glow)
    rgb[i[fossil]] *= .09
    lay(rgb,i,c["quartz" if invert else "sulphur"],fossil*core*(.73+.5*glow))
    if lock:
        lay(rgb,i,crystal,(cell%2==0)*(d<.17)*core*.73)
    # The concussion runs down one sample and up the other, carrying
    # splinters off the exposed rock on the backbeat.
    rel = np.where(side==v["swing"],up,1-up)
    fissure = abs(rel-1.18*v["snap"])<.094+.054*low
    lay(rgb,i,c["quartz"],fissure*(.17+.83*go)*np.where(front,1.,.46))
    # Above and below, a pair of crushing jaws. The kick pushes a wedge
    # through the lower cut. Snare pulls the upper cap apart in two pieces.
    r,u,top = v["r"],v["u"],v["top"]
    split = abs(u-.5)
    if flip:
        top = ~top
    jaw = abs(split-(.09+.36*min(1,v["hit"]*1.76)))
    crack = abs(split-(.42-.36*min(1,v["snap"]*1.65)))
    rock = np.where(top,crack,jaw)
    weight = np.where(v["near"],1.,np.where(v["cross"],open_*.64*(~top),v["depth"]*.51*go*(v["u"]<.82)*(top|bool(open_)|(v["side"]>0))))
    cut = (rock<.063+.058*low)*weight
    lay(rgb,r,c["quartz"],cut*(.51+.49*go))
    lay(rgb,r,c["sulphur"],(rock<.047)*weight*np.where(top,clap,kick))
    # Bass opens the fracture in stepped blocks along the floor. Once
    # matched, the luminous seam is continuous across the break.
    seam = (abs(u-.5-.14*v["side"]*(1-kick))<.11+.24*low)
    crumb = abs(9*u-np.rint(9*u))<.32
    lay(rgb,r,c["basalt"],seam*(~top)*crumb*weight*(.42+.71*go))
    if lock:
        pos = np.where(top,u,1-u) if flip else split*2
        wave = abs(pos-(q%2)/2)<(.33 if invert else .215)
        lay(rgb,r,c["sulphur"],weight*wave*(.8+.29*low))
        lay(rgb,r,c["quartz"],weight*(~wave)*crumb*.68)
    # Corner joints shear in alternating diagonals.
    j = v["j"]
    chosen = (v["upper"]^v["right"])==(v["side"]>0)
    lay(rgb,j,c["quartz"],chosen*v["diag"]*v["front"]*go*(.45+.64*clap))
    lay(rgb,j,c["sulphur"],(~chosen)*(~v["diag"])*v["front"]*max(kick,open_)*go)
    rgb *= s.light*(.17+.83*np.clip(s.togo/8,0,1))*(1-.2*drill)
    # Diamond cutter. Each growl slams a bright double tooth into the
    # selected layer. On a match the teeth bite at exactly the same level.
    tooth = (cell%7==v["head"])&(d<.32*f.knob["bore"])
    rgb[i[tooth&front]] *= .17
    lit = tooth*front*(.42+.78*drill)*s.hero_light
    lay(rgb,i,c["bit"],lit)
    lay(rgb,i,c["bit"],fossil*front*glow*.19*s.hero_light)
    rgb *= min(1.,.16+3.5*f.energy)
