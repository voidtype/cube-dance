"""Gods Neighbours. A rope lift up a blue granite cliff. Each low syllable
wins another handspan for the curled ochre passenger, then the drum pulls
stones out from under him. A fraying rope, a free fall and a sudden catch
open the gold chapel windows. Next time the counterweight carries a second monk. On the last fall both go down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gods Neighbours", "artist": "Ulterior Motive, Will Manning", "bpm": 171.82, "seconds": 401}
SWATCHES = {"slate": "#2449be", "granite": "#5277ae", "rope": "#de8036",
            "ochre": "#ff6909", "chapel": "#ffc033", "light": "#fff3b9"}
KNOBS = {"hoist": Knob(1.,.35,2.2), "arches": Knob(1.,.55,1.4)}
PADS = {"cut": Pad("fire","ochre"), "bells": Pad("hold","chapel")}


def setup(cube):
    x, y, z = cube.xyz.T
    i = np.flatnonzero(cube.posts)
    # Select a different strand of the cable on each side of the spindle.
    wire = np.zeros(cube.n, np.int32)
    for left in (False, True):
        for front in (False, True):
            runs = [r for r in cube.runs if cube.posts[r.start] and
                    (x[r.start]<0)==left and (z[r.start]>0)==front]
            for k, run in enumerate(runs):
                wire[run] = k%3
    rails = cube.rails
    u = np.where(abs(x)<abs(z),x,z)
    def ledge(mask):
        j = np.flatnonzero(mask)
        return j, u[j].astype(np.float32), (z[j]>.96), (z[j]<-.96), (y[j]>1.18)
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), call=Hero("voice",280,690), time=0., turn=0.,
                post=i, front=z[i]>0, left=x[i]<0, y=cube.xyz01[i,1], wire=wire[i],
                roof=ledge(rails & (y>0)), floor=ledge(rails & (y<0)),
                corner=j, high=y[j]>0, near=z[j]>0, cross=cube.diagonals[j], west=x[j]<0,
                step=0., height=.2, goal=.2, side=False, hit=9., peal=9., pull=9.,
                fall=99., bass=0., begin=0, cycle=0, peak=.8, count=0)


def lay(rgb, i, a, tone):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(call=Hero("voice",280,690),height=.2,goal=.2,step=0., turn=0.,side=False,
                 hit=9.,peal=9.,pull=9.,fall=99.,begin=0,cycle=0,bass=0.,count=0)
    h = v["call"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v["begin"] = e.beats
        v["cycle"] = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["cycle"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                             for k,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)) or s.drops
    if s.drop or f.pad["cut"].pressed:
        v.update(fall=0.,peak=max(.67,v["height"]),goal=.172,step=0.,count=0)
    v["hit"] = 0. if e.kick else v["hit"]+b
    v["peal"] = 0. if e.snap or f.pad["bells"].pressed else v["peal"]+b
    v["fall"] += b
    v["pull"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    fall, hit, peal, low = v["fall"],v["hit"],v["peal"],v["bass"]
    light = max(float(f.pad["bells"].held),min(1.,max(0.,10-fall)))
    go = max(s.drive,light)
    n = e.beats-v["begin"]
    act = (s.scene+v["cycle"])%4
    second = v["cycle"]%2==0 and v["cycle"]>0
    t = v["time"]
    # Hand over hand. Every seventh pull slips. In the build the passenger
    # hangs still by the lintel, and the rope separates into its strands.
    if fall<3:
        q = min(1.,fall/(1.85 if second else 1.48))
        y = .172+(v["peak"]-.172)*(1-q*q)
        if q==1:
            y += .084*abs(np.sin((fall-(1.85 if second else 1.48))*6))*max(0.,3-fall)
        v["height"] = y
    else:
        if h.note or (e.kick and v["pull"]>1.22):
            v["count"] += 1
            v["pull"] = 0.
            step = -.075 if v["count"]%7==0 else .042+.049*h.pitch
            v["step"] += step*f.knob["hoist"]
            v["goal"] = .17+.66*(1-abs(1-v["step"]%2))
            if v["step"]>=2:
                v["step"] %= 2
                v["side"] = not v["side"]
        if s.togo<12:
            v["goal"] = max(v["goal"],.81-.04*s.togo)
        v["height"] += (v["goal"]-v["height"])*(1-np.exp(-b/.23))
    y = v["height"]
    v["turn"] += b*(.23+.67*np.exp(-v["pull"]/.45)+.5*light)
    i, up, fore = v["post"],v["y"],v["front"]
    load = v["left"]==v["side"]
    paired = v["cycle"]>=3 and fall<9
    base = np.where(load | paired,y,1-y)
    d = up-base
    # The falling car brings a descending gallery of windows with it.
    gallery = np.clip((up-y+.09)*12,0,1) if fall<1.85 else 1.
    glass = (np.cos(34*up+np.pi*(n//2%2)+v["wire"]*.35)>.04)
    arches = fore & glass & (abs(d)>.172) & (up>.30)
    lay(rgb,i,arches*light*gallery,c["chapel"])
    # The cliff face comes apart in strata. The low end moves entire
    # ledges and a kick dislodges a slab, cascading down into the scree.
    seam = up*(4+act%3)+low*.64+.28*v["left"]+.13*v["wire"]+.13*np.sin(t*.41)
    rock = (np.abs(seam-np.rint(seam))<.07+.08*low)*(np.abs(d)>.16)
    lay(rgb,i,rock*np.where(fore,.63*(1-light),.41*go*(act%2)),c["slate"])
    if hit<1.3:
        rockfall = up-(.81-.78*hit**1.7)
        lay(rgb,i,(np.abs(rockfall)<.102)*(1-.42*hit)*(.24+.66*go)*(~fore | (abs(d)>.18)),c["granite"])
    j,u,near,back,_ = v["floor"]
    crack = np.abs(u+.29*np.sin(t*.6)) if act<2 else np.abs(u)
    ledge = (np.cos(9*crack-4.3*low)>.43)&(~back)
    lay(rgb,j,ledge*(.36+.61*low)*np.where(near,1.,.7*go*(act!=2)),c["slate"])
    surge = np.abs(crack-(.12+1.4*hit))
    lay(rgb,j,(surge<.24)*(.35+.62*go)*~back,c["granite"])
    if fall<4.5:
        # The knot catches. One answering line along the floor.
        lay(rgb,j,(abs(abs(u)-.84*(fall-1.25))<.36)*~back,c["light"])
    # Windows above the cliff. Two levels of glass, narrow at the crown.
    # On a snare the shutters fly apart from the belfry out.
    j,u,near,back,top = v["roof"]
    bells = min(1.,max(0.,1.6-peal))
    centre = .42*(-1 if n//8%2 else 1) if act==1 else 0.
    cells = (3,4,5,3)[act]
    arch = (u+1.04)*cells/2.08-.5
    edge = abs(arch-np.rint(arch))
    windows = edge<(.29-.105*top)*f.knob["arches"]
    shutter = np.abs(u-centre)<(.34+1.32*peal)
    order = ((np.rint(arch).astype(int)+n//2)%3)==0
    wick = np.where(order,.47+.32*h.level,.0)
    lit = np.maximum(wick,np.maximum(shutter*bells,.39*s.storm*go*(act%2)))
    pane = windows*np.maximum(lit,light)*np.where(near,1.,np.where(back,0.,.77*light))
    lay(rgb,j,pane,c["chapel"])
    lay(rgb,j,(abs(abs(u-centre)-1.38*peal)<.185)*~back*(.55+.45*go),c["light"])
    j = v["corner"]
    on = v["near"] & ((v["high"] & ((v["west"]==v["side"]) | (go>.5))) | (hit<.53))
    stripe = np.where(v["high"],v["cross"],~v["cross"])
    lay(rgb,j,on*stripe*np.where(v["high"],.26+.5*bells+.37*light,.87*go),c["chapel"])
    lay(rgb,j,(~stripe)*v["near"]*v["high"]*light,c["light"])
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # The cable unwinds above the cradle. The other front post carries
    # a blue counterweight, replaced by a second passenger on even drops.
    strand = (v["wire"]==1) | ((v["wire"]==2) & (np.cos(48*d+v["turn"]*6)>.49))
    line = fore & (d>.113) & strand & (load | (go>.5))
    if fall<3:
        line &= (d<.25) | (up>.77)
    weave = (np.cos(65*d+2.1*v["wire"]+v["turn"]*4)>-.18)
    net = (abs(d)<.15)&weave&fore
    monk = (abs(d)<.073+.025*h.level)&fore
    call = max(h.level,np.exp(-v["pull"]/.47))
    both = load | paired | (second and (light>0 or n//16%2==1))
    glow = s.hero_light*(.80+.26*call)
    lay(rgb,i,line*glow*(.87+.22*h.shine),c["rope"])
    lay(rgb,i,(net|monk)*~both*glow,c["granite"])
    lay(rgb,i,(net & ~monk)*both*glow,c["chapel"])
    lay(rgb,i,monk*both*glow*1.16,c["ochre"])
    lay(rgb,i,(abs(d-.061)<.021)*fore*both*call*s.hero_light,c["light"])
    rgb *= min(1.,.15+3.7*f.energy)
