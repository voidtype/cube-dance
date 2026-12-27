"""Box Clever. A walnut trick box has a pearl catch and sliding slats.
Each short note frees a different catch, leaving a strip of jade in
the opening. A kick shoves the base, the clap slides the lid and the
bass prises the sides apart. The last move splits all six faces and
reveals the smaller closed box on the inner chords. Next time the
panels fold in from their ends and the two boxes exchange places."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Box Clever", "artist": "Huxley", "bpm": 120.0, "seconds": 484}
SWATCHES = {"wood": "#af421b", "jade": "#00ef88", "lake": "#00745b", "pearl": "#f7ffd7"}
KNOBS = {"travel": Knob(1., .35, 1.48), "inlay": Knob(1., .4, 1.6)}
PADS = {"unlock": Pad("fire","pearl"), "inside out": Pad("toggle","jade")}


def setup(cube):
    # Each edge knows its lengthwise axis, the two sliding faces that
    # meet there and which chord belongs to the little box.
    i = np.flatnonzero(cube.edges)
    xyz = cube.xyz[i].astype(np.float32)
    axis = np.empty(cube.n, int)
    for path in cube.paths:
        axis[path] = np.ptp(cube.xyz[path], axis=0).argmax()
    a = axis[i]
    idx = np.arange(i.size)
    u = xyz[idx,a]
    r, t = xyz[idx,(a+1)%3], xyz[idx,(a+2)%3]
    small = (abs(r)<1.14) & (abs(t)<1.14)
    outer = (abs(r)>1.14) & (abs(t)>1.14)
    front = (a!=2) & (xyz[:,2]>0)
    panel = np.where(a==1, 2*(xyz[:,0]>0), 1+2*(xyz[:,1]<0))
    panel[a==2] = 4+(xyz[a==2,0]>0)
    j = np.flatnonzero(cube.corners)
    x,y,z = cube.xyz[j].T
    corner = 2*(x>0)+(y>0)
    return dict(hero=Hero("lead",325,620),score=Score(), i=i, u=u, panel=panel,
                small=small, outer=outer, front=front, side=a==2, post=a==1,
                seam=(abs(r)>1.14) ^ (abs(t)>1.14), j=j, corner=corner,
                diag=cube.diagonals[j], near=z>0, grain=np.cos(27*u+2.6*r+1.7*t),
                latch=np.zeros(6,np.float32), slide=np.zeros(6,np.float32),
                pick=0, low=0., clap=9., kick=9., age=9., start=0, time=0.,
                split=99., direction=1, edition=0, pitch=.4)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,620), low=0., clap=9., kick=9., age=9.,
                 start=0,time=0.,split=99.,pick=0,edition=0)
        v["latch"].fill(0)
        v["slide"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["age"] += dt
    v["split"] += dt
    if s.drop or f.pad["unlock"].pressed:
        v.update(start=e.beats, split=0., edition=v["edition"]+1)
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            v["edition"] = sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                               for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.15*s.span)
        v["latch"][:] = 1.
    n = e.beats-v["start"]
    act = (n//32+v["edition"])%4
    flip = (-1 if n//8%2 else 1)
    second = (v["edition"]%2==0) ^ f.pad["inside out"].active
    burst = min(1.,max(0.,(9-v["split"])))
    go = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.12))
    low = v["low"]
    v["latch"] *= np.exp(-dt/1.24)
    # A mechanical interlock. The catch can move to either neighbour
    # but it cannot jump straight across a closed lid.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["age"]>.31):
        v.update(pick=(v["pick"]+flip*(1 if h.pitch>.39 else -1))%4, age=0., pitch=h.pitch)
        v["latch"][v["pick"]] = 1.
    if e.snap:
        v["direction"] *= -1
    k = max(0.,1-v["kick"]/1.02)**2
    a = max(0.,1-v["clap"]/.84)**2
    load = np.array([low,a,low,k,k,a],np.float32)
    if act==2:
        load[[0,2]] *= (.4,1.) if n%2 else (1.,.4)
    order = (np.arange(6)-n//4)%6
    gap = np.clip((v["split"]-.085*order)*3.5+.23,0,1)*burst
    goal = (.13+.41*load+.32*v["latch"]+.12*(order==0))*(.56+.44*go)
    goal = np.maximum(goal, gap*(.64+.22*load))
    v["slide"] += (goal-v["slide"])*(1-np.exp(-dt/.115))
    # Two kinds of joinery. A sliding tongue shifts in one piece,
    # a split panel slides both ways, uncovering a central mortise.
    i,u,p = v["i"],v["u"],v["panel"]
    front,side = v["front"],v["side"]
    hot = v["latch"][p]
    travel = v["slide"][p]*f.knob["travel"]
    pair = (n//16%2==1) ^ (act==3)
    opening = burst>.01 or (s.storm>.62 and s.drops and pair)
    sign = np.array([flip,v["direction"],-flip,-v["direction"],1,-1],np.float32)[p]
    d = u*sign
    if opening:
        d = (1-abs(u) if second else abs(u))*2-1
    elif pair:
        d = np.where(v["post"], 2*abs(u)-1, d)
    # Every other eight bars the four slats are linked in two pairs.
    # A tongue that moves out makes room for its neighbour to slide in.
    if act in (1,3) and not opening:
        travel = np.where((p%2)==(n//4)%2, travel, .93-travel*.8)
    edge = np.clip(-.67+1.58*travel, -.61, .85)
    if s.calm>4:
        edge += .18*np.sin(v["time"]*.42+p*1.57)
    seam = d-edge
    ready = front | (side & ((p==4+(n//8%2)) | (burst>.1)))
    wood = (seam>.06)&(seam<.58+.15*low)&ready
    jade = (seam<-.035)&(seam>-(.16+.46*travel)*f.knob["inlay"])&ready
    outline = v["small"] if not second else v["outer"]
    if not opening:
        outline = v["small"]
    # The shut box has an uninterrupted thin edge. Between movements
    # only the two hairlines at the joints are left on the outer skin.
    def setlit(mask,tone,value):
        q = np.flatnonzero(mask)
        rgb[i[q]] += c[tone]*(value if np.ndim(value)==0 else value[q,None])
    setlit(wood & ~outline,"wood",(.68+.22*v["grain"]+.23*go))
    setlit(jade & ~outline,"jade",(.56+.36*go+.18*hot))
    setlit((abs(seam-.09)<.042) & ready,"pearl",.44+.34*go)
    setlit(outline & front & ((abs(u)>.65) | opening),"lake",.67+.25*low)
    setlit(outline & ~front & (abs(u)<.10+.33*low),"lake",.34+.55*go)
    if burst:
        setlit(outline,"jade",burst*.86)
        setlit(v["seam"] & (abs(seam)<.19),"pearl",burst*.66)
    # The clap and the kick push opposite ends of the two long slides.
    setlit(((p==3)|(side & (p==4+(n%2))))&(abs(d+.81-1.65*k)<.27),"jade",k*1.1)
    setlit((p==1)&(abs(d+.81-1.65*a)<.32)&front,"pearl",a*.82)
    # Corner dovetails, a single diagonal under each lifted end.
    j, corner = v["j"],v["corner"]
    pins = (corner==v["pick"]) | (corner==(n//2)%4)
    on = v["near"] & (v["diag"]==pins) & (pins | (burst>.2))
    rgb[j[on]] += c["jade"]*(.45+.42*go)
    rgb *= s.light*min(1.,.14+.86*max(0.,s.togo)/8)
    # Pearl thumb catch jumps between four front panels. Two short
    # breaks in the inlay leave a clear dark line on either side.
    latch = abs(seam+.21)
    q = np.flatnonzero(front & (p==v["pick"]) & (latch<.23))
    rgb[i[q]] *= .1
    q = np.flatnonzero(front & (p==v["pick"]) & (latch<.14+.025*h.level))
    rgb[i[q]] += c["pearl"]*s.hero_light*(.61+.49*max(h.level,np.exp(-v["age"]/.38)))
    rgb *= min(1.,.18+3.5*f.energy)
