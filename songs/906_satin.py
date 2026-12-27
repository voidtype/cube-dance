"""Lady Marmalade. A pair of orange ribbons threads opposing rows of
brass eyelets on plum satin. Each kick cinches the waist, each clap flips
a length of silk and the singer ties a gold bow over a new pair of holes.
On a swell the knot gives way. The ribbons whip out along the side seams,
first together, then in alternating loops, and are laced back up from below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Lady Marmalade", "artist":"LaBelle", "bpm":116.86, "seconds":242}
SWATCHES = {"satin":"#9a0058", "silk":"#ff6200", "lining":"#ff1380",
            "brass":"#ffae23", "glint":"#fff0b0"}
KNOBS = {"waist":Knob(1,.55,1.45), "loops":Knob(1,.5,1.6)}
PADS = {"untie":Pad("fire","silk"), "cinch":Pad("hold","satin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    # Different strands run on the inner and outer rods. Looking straight
    # on, the two slopes meet in the middle rod and part on the far one.
    offset = (abs(x[p])-.915)*2.35
    return dict(score=Score(),hero=Hero("voice",310,1170),post=p,rails=r,
                y=y[p],side=np.sign(x[p]),front=z[p]>0,slant=offset,
                along=np.where(abs(x[r])>abs(z[r]),z[r],x[r]),depth=abs(x[r])>abs(z[r]),
                facing=z[r]>.72,top=y[r]>0, strand=np.sign(y[r]*x[r]),
                crosses=np.flatnonzero(cube.diagonals & (z>0)),
                slash=(x*y>0)[cube.diagonals & (z>0)],
                t=0., tug=9., slap=9., sound=9., free=99., turns=0,
                size=0., weight=0., breath=0., wide=0., index=0, flip=1, knot=0., pull=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,1170),t=0.,tug=9.,slap=9.,sound=9.,free=99.,
                 size=0.,weight=0.,breath=0.,wide=0.,turns=0,index=0,flip=1,knot=0.,pull=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["free"] += b
    v["sound"] += b
    v["tug"] = 0. if e.kick else v["tug"]+b
    v["slap"] += b
    if e.snap and v["slap"]>.37:
        v.update(slap=0.,flip=-v["flip"])
    if h.note or (h.on and v["sound"]>.36 and abs(h.pitch-v.get("pitch",0.))>.16):
        v.update(sound=0.,index=(v["index"]+1)%6,pitch=h.pitch)
    # The recording has no deck phrases. Compare the band now with the
    # last few bars, then catch a returning full band on its first accent.
    wave = f.audio.wave
    rms = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    if v["t"]<2:
        v["weight"] = max(v["weight"],rms)
    for key,level,span in (("size",rms,.39),("weight",rms,8.),("breath",e.rumble,.15)):
        v[key] += (level-v[key])*(1-np.exp(-b/span))
    ratio = v["size"]/max(.001,v["weight"])
    v["wide"] = max(v["wide"]-b, 5. if ratio<.81 else 0.)
    return_hit = ratio>(1.16 if v["wide"] else 1.52) and (e.kick or h.note or e.snap)
    if s.drop or f.pad["untie"].pressed or (v["t"]>20 and v["free"]>19 and return_hit):
        v.update(free=0.,turns=v["turns"]+1)
    age = v["free"]
    out = max(0.,min(1.,(9-age)/3))
    go = max(out,s.drive)
    swing = max(0.,min(1.,(ratio-.78)*2.1))
    bass = min(1.,v["breath"])
    strike = max(0.,1-1.7*v["tug"])
    clap = max(0.,1-1.45*v["slap"])
    sing = max(h.level,.98*np.exp(-v["sound"]/.47))
    block = e.beats//8
    mirror,pair = block%2,block//2%2
    mode = (block//4+v["turns"])%3
    t = v["t"]
    tight = max(float(f.pad["cinch"].held),min(1.,(e.beats%16)/17+.32*strike))
    v["pull"] += (tight-v["pull"])*(1-np.exp(-b/.15))
    cinch = v["pull"]*(1-out)*f.knob["waist"]
    # The two eyelet rows draw together on each kick. On release their
    # pitch doubles and a wave runs from the bow to the two hems.
    p,y,side = v["post"],v["y"],v["side"]
    front = v["front"]
    pitch = 2.08+.74*cinch-.68*out
    u = y*pitch
    curl = np.sin(4*y+side*2.2*t)*(.045+.13*out)
    if mode==1:
        u = abs(u)-.29
    if mode==2:
        u = u*side
    arc = .14*np.sin(t*.84)+.15*strike+.17*clap*v["flip"]+curl
    if out:
        arc += out*(age*.62*side if v["turns"]%2 else age*.74)
    twist = side*(v["slant"]+.13+arc)
    eye = abs(u-np.rint(u))
    over = u+twist
    under = u-twist
    a = abs(over-np.rint(over))
    d = abs(under-np.rint(under))
    width = (.083+.030*bass+.053*out)*f.knob["loops"]
    gap = .04+.22*cinch
    panel = (abs(y)>gap) & (front | (out>.45) | ((side>0)==bool(mirror)) & (y<0) & bool(pair))
    face = panel & (a<width)
    back = panel & (d<width*.84) & ~face
    force = np.where(front,1.,.48)*(.46+.49*go)
    rgb[p[back]] = c["lining"]*force[back,None]
    rgb[p[face]] = c["silk"]*force[face,None]
    holes = (eye<.047)&front
    rgb[p[holes]] = c["brass"]*(.42+.52*strike)
    if clap:
        seam = front & (abs(y-side*v["flip"]*(.82-v["slap"]*2.26))<.16)
        rgb[p[seam]] = c["lining"]*(.53+.42*clap)
    # A dark velvet hem edged with brass draws in from both ends on the
    # low notes. A clap turns the entire top bow over to its pink lining.
    r,x,top = v["rails"],v["along"],v["top"]
    depth = v["depth"]
    rim = v["facing"] & ~depth
    k = abs(x)
    seam = abs(k-(.7-.48*bass-.16*strike))
    hem = ~top & (rim | (depth & (x>.42)) | (out>.48))
    rgb[r[(seam<.17)&hem]] = c["satin"]*(.52+.58*go)
    rgb[r[(seam<.054)&hem]] = c["brass"]*(.46+.54*strike)
    bow = abs(k-(.26+.17*np.sin(t*1.36)+.27*clap))
    rgb[r[(bow<.18)&top&rim]] = c["lining"]*(.48+.46*go)
    rgb[r[(bow<.074)&top&rim]] = c["silk"]*(.59+.40*clap)
    end = (x*1.21+.31*t*v["strand"]+.39*pair)%1
    fringe = depth & (end<.065+.055*bass) & (top | bool(mirror))
    rgb[r[fringe]] = c["satin"]*(.43+.46*go)
    if out>.05:
        whip = (x*1.34+age*(1.16+.39*v["strand"]))%1
        rgb[r[(whip<.36)&depth]] = c["silk"]*out
        rgb[r[(whip<.11)&depth]] = c["glint"]*out
        tail = abs(k-(.74-.58*np.cos(2.3*age)**2))
        rgb[r[(tail<.31)&~depth&top]] = c["silk"]*out
        rgb[r[(tail<.09)&~depth&top]] = c["glint"]*out
        # Two brass tips slide out of the knot and swing down to the hem.
        loose = abs(y-.76*np.cos(2.14*age+.4*side))
        rgb[p[(loose<.245)&front]] = c["silk"]*out
        rgb[p[(loose<.064)&front]] = c["glint"]*out
    threaded = (v["slash"]==bool(v["flip"]>0)) | bool(out)
    rgb[v["crosses"][threaded]] = c["silk"]*(.24+.49*go+.22*e.air)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*max(.41+.59*swing,out)
    # A single word knots the ribbon, a held note opens its two loops.
    v["knot"] += ((v["index"]-2.5)*.235-v["knot"])*(1-np.exp(-b/.09))
    dist = abs(y-v["knot"]*side*(1-2*mirror))
    loops = abs(dist-.16*sing)<.074*f.knob["loops"]
    rgb[p[front & (dist<.28)]] *= .26
    rgb[p[front & loops]] = c["silk"]*(.63+.41*sing)*s.hero_light
    rgb[p[front & (dist<.044+.049*sing)]] = c["glint"]*(.48+.59*sing)*s.hero_light
    rgb *= min(1.,.16+3*f.energy)
