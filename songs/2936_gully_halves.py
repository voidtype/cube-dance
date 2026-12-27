"""A red cricket ball rolls along the sill, its double seam turning over.
A blade comes down and the halves rock onto the posts, exposing cork, twine
and a black core. Bowled leather-first into one another on the drop, they
rebound on kicks and trade a winding on each bass attack. The second time
they collide overhead. In the break the loose thread reels them back in."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Gully Halves", "artist": "Alix Perez", "bpm": 170.0, "seconds": 248}
SWATCHES = {"hide":"#e5090d", "cork":"#ff8042", "twine":"#ffbd0c", "seam":"#fff1da", "steel":"#88c0da"}
KNOBS = {"bounce":Knob(1.,.48,1.32), "wind":Knob(1.,.45,1.9)}
PADS = {"bowl":Pad("fire","hide"), "slice":Pad("hold","steel")}


def setup(cube):
    a = Place(cube)
    # A continuous batting surface. Zero at centre floor, +/-2 at centre roof.
    u = cube.xyz01*2-1
    x,y,z = u.T
    q = np.maximum(abs(x),abs(y))
    loop = np.where(abs(y)>abs(x), np.where(y<0,.5*x/q, np.sign(x)*2-.5*x/q),
                    np.sign(x)*(1+.5*y/q))
    face = (abs(z)>.78) & ((abs(z)>np.minimum(abs(x),abs(y))) | a.corner | a.post)
    face |= cube.rails & (abs(z)>abs(x))
    front = np.flatnonzero(face & (z>0))
    back = np.flatnonzero(face & (z<0))
    depth = np.flatnonzero(~face)
    return dict(score=Score(), hero=Hero("bass",43,174), a=a,
                front=front, back=back, depth=depth, u=loop.astype(np.float32),
                fold=(abs(x)+abs(y)>1.83), time=0., roll=0., split=0., 
                kick=8., cut=8., start=0, drop=0, wind=0., spool=0., side=1,
                strand=9., bounce=9., weight=0., force=0., blade=1)


def draw(rgb,i,col,v):
    j = np.flatnonzero(v>.008)
    rgb[i[j]] += col*v[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",43,174),time=0.,roll=0.,split=0.,kick=8.,cut=8.,
                 start=0,drop=0,wind=0.,spool=0.,side=1,strand=9.,bounce=9.,weight=0.,force=0.,blade=1)
    h,a = v["hero"],v["a"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,split=1.,wind=0.,spool=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n,t = e.beats-v["start"],v["time"]
    heavy = min(1.,max(0.,(12-s.since)/4))
    go = max(heavy,s.drive)
    impact = s.drop or f.pad["bowl"].pressed
    v["bounce"] = 0. if impact else v["bounce"]+b
    v["kick"] = 0. if e.kick or impact else v["kick"]+b
    v["cut"] = 0. if e.snap or f.pad["slice"].pressed else v["cut"]+b
    if e.snap:
        v["blade"] *= -1
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-b/.16))
    v["force"] = max(h.level,v["force"]*np.exp(-b/.54))
    k,cut,w = v["kick"],v["cut"],v["weight"]
    second = v["drop"]>=2
    scene = (s.scene+int(second))%4
    # In the long bridge the ball keeps playing even after the chorus ends.
    opening = max(0.,1.-max(0.,t-14)/10) if not v["drop"] else 0.
    play = max(heavy,go*(1-opening),e.lift,float(f.pad["slice"].held))
    v["split"] += (play-v["split"])*(1-np.exp(-b/(.65 if play>v["split"] else 3.8)))
    if impact:
        v["split"] = 1.
    apart = v["split"]
    v["roll"] += b*(.23+.24*w+.24*e.thump)
    spin = v["roll"]
    v["strand"] += b*f.knob["wind"]
    if h.note or impact:
        if abs(v["wind"])>=3 or impact:
            v["side"] = -v["side"]
        v["wind"] += v["side"]
        v["strand"] = 0.
    v["spool"] += (v["wind"]-v["spool"])*(1-np.exp(-b/.28))
    # Distance of each half from impact. A bowled ball skids for a
    # fraction of a beat, then springs up the walls in a shallow arc.
    flight = min(1.,max(0.,(v["bounce"]-.17)/1.93))
    wall = .78+.26*np.sin(spin)+.19*w
    if scene==2:
        wall = 1.12+.45*np.sin(t*.59)
    hit = np.sin(np.pi*min(1.,k/1.32)) if k<1.32 else 0.
    dist = (.14+(wall-.14)*np.sin(flight*np.pi*.5)+.41*hit*f.knob["bounce"]*go)
    if s.togo<8:
        dist = .97+.40*(1-s.togo/8)
    upside = (second and s.since<32) or (scene==3 and apart>.65)
    i = v["front"]
    u = v["u"][i]
    p = (2-abs(u))*np.sign(u) if upside else u
    sign = np.sign(p)
    rock = .18*np.sin(t*.81)*(1 if n//8%2 else -1)*min(1.,flight*2)
    if n//16%2:
        rock += .14*np.sin(t*1.72)
    centre = (.46+.33*opening)*np.sin(spin)*(1-apart)+apart*(sign*dist+rock)
    local = p-centre
    # Layers have real widths. The seam rolls around the leather while
    # the cut surface rotates into view. String lost by one half feeds the other.
    radius = .42+.105*go+.09*heavy+.07*w
    if apart<.45:
        radius += .10-.23*opening
    radius += .036*sign*v["spool"]*apart
    r = abs(local)/radius
    seam = abs(local- .59*radius*np.sin(3.2*spin+2*sign*apart))
    flip = v["blade"] if scene==1 else (1-2*(n//8%2))
    open_side = (local*sign*flip<.11+.19*w) & (apart>.43)
    core = (r<.20)&open_side
    hide = (r<1)&((r>.74)|~open_side)
    leather = .79+.21*np.cos(4*local+2*spin)
    draw(rgb,i,c["hide"],hide*leather*(.86+.3*go+.42*heavy))
    stitches = (abs(seam-.061)<.028)&hide
    draw(rgb,i,c["seam"],stitches*(.83+.24*e.thump))
    draw(rgb,i,c["cork"],((r>=.20)&(r<.43)&open_side)*(.65+.34*w))
    bands = np.cos(45*local+sign*4*v["spool"])>-.27
    draw(rgb,i,c["twine"],((r>=.43)&(r<.74)&open_side)*(.10+.90*bands))
    # The crease flies apart from the bottom on the kick. Steel crosses
    # the front posts in the opposite direction with each snare.
    kick = abs(abs(p)-(.18+1.65*min(k,1.)))
    draw(rgb,i,c["hide"],(kick<.16+.05*apart)*(1-.82*opening)*max(0.,1.19-k)*(.49+.54*go))
    steel = abs(abs(p)-(1.92-1.74*min(1.,cut*1.34)))
    draw(rgb,i,c["steel"],(steel<.113)*(1-.77*opening)*max(0.,1.2-cut)*np.where(sign==v["blade"],1.,.49))
    if f.pad["slice"].held:
        draw(rgb,i,c["steel"],(abs(abs(p)-1)<.1)*.92)
    # The halves skid out into depth, with a travelling double row of stitches.
    j = v["depth"]
    z = (1-a.z[j])*.5
    lane = np.sign(a.x[j])*np.sign(a.y[j])
    selected = lane==(1 if n//8%2 else -1)
    skid = abs(z-.12-.58*hit-.08*lane*np.sin(spin))
    draw(rgb,j,c["hide"],(skid<.16+.12*w)*np.where(selected,1.,heavy)*(.24+.63*go))
    draw(rgb,j,c["seam"],(abs(skid-.084)<.018)*selected*go*.78)
    if heavy>.01:
        j = v["back"]
        d = abs(abs(v["u"][j])-(2-dist if upside else dist))
        draw(rgb,j,c["hide"],((d>.14)&(d<.43))*heavy*.68)
    rgb *= s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    # A loose length of bright string arcs over one rim to its new owner.
    span = min(1.,v["strand"]/.93)
    head = (2*span-1)*dist*v["side"]
    gap = (head-p)*v["side"]
    thread = (gap>0)&(gap<.77)&(abs(p)<dist+.08)&~core
    line = np.where(v["fold"][i],.78,.32)
    power = max(v["force"]*.76,np.exp(-v["strand"]/.65))*s.hero_light*apart
    # A knot pulls tight at the seam. Keep the hollow centre dark.
    if apart>.43:
        rgb[i[core]] *= .08
    draw(rgb,i,c["twine"],thread*line*power)
    draw(rgb,i,c["seam"],(abs(gap)<.10+.045*h.level)*power*(~core))
    if opening>0:
        marks = (abs(abs(u)-1.52)<.085) & f.cube.diagonals[i]
        draw(rgb,i,c["cork"],marks*opening*(.38+.54*e.crack)*s.light)
    rgb *= min(1.,.22+3.4*f.energy)
