"""Get Down. Folded paper darts leave the roof on every stab, some diving,
some stalling in the sax line. Denim contrails curl behind peach undersides.
The whole class throws together at the drop. Their dented noses pile up on
the floor and bounce with the bass. Next time the pile takes flight in reverse,
then the last volley comes head-on in two directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Get Down", "artist": "GRiZ/SunSquabi/Manic Focus", "bpm": 110.0, "seconds": 334}
SWATCHES = {"paper": "#fffbe5", "denim": "#204eff", "peach": "#ff713a", "fold": "#668dff"}
KNOBS = {"glide": Knob(1., .5, 1.75), "wings": Knob(1., .6, 1.55)}
PADS = {"throw": Pad("fire","paper"), "updraft": Pad("hold","denim")}


def setup(cube):

    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each side of the front has its own flight path. The two wing strips
    # lag the keel by different amounts when the plane banks.
    front = (z>.76) & ~(cube.rails & (abs(x)>abs(z)))
    route = np.where(cube.posts,2-y,np.where(y>0,abs(x),4-abs(x)))
    radial = np.where(cube.posts,abs(x),abs(y))
    wing = np.where(z>.91,1.,-1.)*(radial>.91)
    tracks = []
    for mask in (x<0,x>=0):
        i = np.flatnonzero(front & mask)
        tracks.append((i,route[i],wing[i].astype(np.float32)))
    folds = []
    for side in (False,True):
        chosen = ((x*y>0)==side) & cube.corners & (z>0)
        folds.append((np.flatnonzero(chosen & cube.diagonals),np.flatnonzero(chosen & ~cube.diagonals),
                      np.flatnonzero(chosen)))
    return dict(folds=folds,hero=Hero("stab",310,1600), sax=Hero("lead",355,1030), score=Score(),
                tracks=tracks, roof=np.flatnonzero(cube.rails & (y>0)),
                pile=np.flatnonzero((y<-.76) & ~cube.posts & (z>-.12)), post=np.flatnonzero(cube.posts),
                x=x,y=y,z=z, face=front,
                along=np.where(abs(x)<abs(z),x,z), time=0., bass=0., volley=0,
                throw=0, start=0, kick=9., slap=9., planes=[], lean=1., height=0.,
                paper=np.zeros(10,np.float32), cell=np.minimum(9,((x+1)*5).astype(int)).clip(0,9))


def ink(rgb,i,tone,weight):
    j = np.flatnonzero(weight>.01)
    at = i[j]
    for k in range(3):
        rgb[at,k] += weight[j]*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",310,1600),sax=Hero("lead",355,1030),time=0.,bass=0.,
                 volley=0,throw=0,start=0,kick=9.,slap=9.,planes=[],lean=1.,height=0.)
        v["paper"][:] = 0
    h,sax = v["hero"],v["sax"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    sax.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,volley=s.drops,planes=[])
        if f.track and f.track.phrase:
            v["volley"] = max(s.drops,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16*s.span))
        v["paper"][:] = .76
    n = e.beats-v["start"]
    reply, pair, style = n//8%2,n//16%2,s.scene%4
    rush = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,rush)
    v["time"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    if e.snap:
        v["lean"] *= -1.
    t,k,clap,bass = v["time"],v["kick"],v["slap"],v["bass"]
    x,y,z = v["x"],v["y"],v["z"]
    # A folded stack across the roof opens from one end on the backbeat.
    i = v["roof"]
    u = v["along"][i]
    side = np.sign(x[i])
    line = u*side if pair else u*v["lean"]
    d = abs(line+.84-1.94*min(1.,clap*1.4))
    rack = abs(u*3.4+.28*np.sin(t*.79))
    tabs = (rack-np.floor(rack))<.31
    front = v["face"][i]
    ink(rgb,i,c["denim"],tabs*(front | (z[i]>.05))*(.39+.48*go))
    ink(rgb,i,c["peach"],(d<.33)*max(0.,1-clap)*(.55+.43*go))
    ink(rgb,i,c["paper"],(d<.08)*max(0.,1-clap)*.74)
    # The crumpled tips. Each landing bends a different pleat of the pile.
    v["paper"] *= np.exp(-dt/5)
    i = v["pile"]
    u = v["along"][i]
    q = 4.6*u+.42*np.sign(x[i])*bass+.28*np.sin(1.57*t)
    dent = abs(q-np.rint(q))
    stacked = v["paper"][v["cell"][i]]
    amount = (.29+.45*go+.20*stacked)*np.where(z[i]>.5,1.,.57)
    ink(rgb,i,c["peach"],(dent<.09+.12*bass+.05*stacked)*amount)
    ink(rgb,i,c["paper"],(dent<.072)*amount*(.22+.77*stacked))
    ink(rgb,i,c["denim"],(dent>.445)*(z[i]>.18)*(.2+.58*go))
    # Kick flips the entire front rank upward in a ballistic arc. Bass
    # leaves a lower uneven row behind it even between drum hits.
    i = v["post"]
    hgt = 1+y[i]
    front = z[i]>0
    arc = 4*min(k,1.)*(1-min(k,1.))
    high = .11+(.5+.81*bass)*arc
    offset = abs(hgt-high-.14*x[i]*v["lean"])
    ink(rgb,i,c["peach"], (offset<.205)*go*(front | (pair==1))*max(0.,1-k**3))
    ink(rgb,i,c["paper"], (offset<.042)*go*front*max(0.,1-k))
    ink(rgb,i,c["denim"],(hgt<.14+.46*bass)*go*(.44+.37*bass))
    # A long sax glissando is a banked pair of wings, held aloft by
    # the pitch. The edge tilts on the backbeat.
    v["height"] += (1.42*(sax.pitch-.5)-v["height"])*(1-np.exp(-dt/.28))
    tilt = y[i]-v["height"]-x[i]*v["lean"]*(.18+.22*e.crack)
    lift = max(sax.level, .76*float(f.pad["updraft"].held))
    ink(rgb,i,c["fold"], (abs(tilt)<.26)*lift*front)
    ink(rgb,i,c["peach"], (abs(tilt+.24)<.095)*lift*front)
    # The corners are the paper creases. Only one diagonal folds at once.
    crease, edge, _ = v["folds"][reply]
    rgb[crease] += c["paper"]*(.28+.28*e.crack+.12*go)
    rgb[edge] += c["denim"]*(.34+.48*bass)
    if rush:
        rgb[v["folds"][1-reply][2]] += c["peach"]*(.52*rush)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))

    # One launch for each funk attack. A staggered volley starts already
    # in the air so even the first beat of a drop has a full formation.
    if s.drop or h.note or f.pad["throw"].pressed or (rush and e.beat):
        v["throw"] += 1
        count = 6 if s.drop else 2 if rush or (pair and go>.6) else 1
        for j in range(count):
            flank = (v["throw"]+j+reply)%2
            mode = (v["throw"]+style+j)%4
            up = v["volley"]==2 and (rush or style==2) or v["volley"]>=3 and flank==1
            dur = (2.45,3.1,1.9,1.55)[mode]*(1+.4*sax.shine)
            initial = (j//2)*.30 if s.drop else 0.
            v["planes"].append([flank,mode,initial,dur,up])
    v["planes"] = v["planes"][-(6 if s.since<1.5 else 4):]
    # Keep the brightest dart on each strip when flight paths overlap.
    # This preserves a blue margin round each nose in the mass launch.
    sheet = [np.zeros((3,len(i)),np.float32) for i,_,_ in v["tracks"]]
    for flight in v["planes"]:
        flank,mode,p,dur,up = flight
        i,along,wing = v["tracks"][flank]
        flight[2] += dt/dur/f.knob["glide"]*(.43 if f.pad["updraft"].held else 1.)
        if p>=1.2:
            continue
        if p<1<=flight[2]:
            v["paper"][(v["throw"]*3+mode+flank)%10]=1.
        if mode==0:
            phase = .3*p+.7*p*p
        elif mode==1:
            phase = p+.145*np.sin(6.28*p)
        else:
            phase = p
        bank = np.sin(p*(18.85 if mode==2 else 4.71))
        lag = 4*phase-(4-along if up else along)
        fold = lag-(.19*abs(wing)+.14*wing*bank)*f.knob["wings"]
        tail = .33+sax.shine*.38+.19*go
        fade = min(1.,(1.2-p)*5)*s.hero_light
        trail, flap, tip = sheet[flank]
        np.maximum(trail,np.clip(1-fold/tail,0,1)*(fold>0)*fade*.85,out=trail)
        np.maximum(flap,(fold>.12)*(fold<.36)*fade*(wing*bank>=0),out=flap)
        np.maximum(tip,(abs(fold)<.104)*fade*.78,out=tip)
    for (i,_,_), (trail,flap,tip) in zip(v["tracks"],sheet):
        ink(rgb,i,c["denim"],trail)
        ink(rgb,i,c["peach"],flap)
        ink(rgb,i,c["paper"],tip)
    v["planes"] = [p for p in v["planes"] if p[2]<1.2]
    rgb *= min(1.,.16+3.4*f.energy)
