"""Hungry yeast. Each growl eats one sugar brick and buds a smaller cell.
The kick pumps beige foam up through the sugar. The snare strains a violet lid.
It blows off on the drop, throwing foam down all four legs. The next colony
feeds from both ends, then sends a wave of hungry green mouths up the jar."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Must Eat - Original Mix", "artist": "Zombie Cats, Mefjus", "bpm": 172.0, "seconds": 323}
SWATCHES = {"lid": "#9b25f3", "yeast": "#a1e20d", "foam": "#fabb66", "sugar": "#fff9d7"}
KNOBS = {"bubbles": Knob(1.,.65,1.4), "hunger": Knob(1.,.38,1.75)}
PADS = {"bite": Pad("fire","yeast"), "uncork": Pad("fire","lid")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Each wall has staggered courses on the inner and outer strips.
    i = np.flatnonzero(a.post & ((z>0) | (abs(x)>.94)))
    j = np.flatnonzero(cube.rails & (z>-.76) & ((z>.73) | ((x>0) ^ (y>0))))
    side = abs(x[j])>abs(z[j])
    u = np.where(side,z[j],x[j])/.77
    ring = np.where(side,np.where(x[j]>0,2-u,6+u),np.where(z[j]>0,u,4-u))
    return dict(score=Score(), growl=Hero("bass",65,245), a=a, post=i, rail=j,
                corner=np.flatnonzero(a.corner & (z>0)), ring=ring, side=side,
                lane=(a.lane[i]-.5).astype(np.float32), u=u, floor=y[j]<0,
                depth=np.where(z>.73,1.,np.where(z<-.73,.45,.52)).astype(np.float32),
                time=0., rise=0., bang=9., spit=9., pop=99., age=9., food=0,
                gut=0., focus=1, start=0, wave=0., pressure=0., take=0)


def cap(x, radius):
    # A rounded centre on each run and a hard outer skin.
    return np.minimum(1.,np.sqrt(np.maximum(0.,1-(x/radius)**2))*1.36)


def render(f,rgb):
    v,c,a = f.state,f.colour,f.state["a"]
    if f.discontinuity:
        v.update(growl=Hero("bass",65,245),time=0.,rise=0.,bang=9.,spit=9.,
                 pop=99.,age=9.,food=0,gut=0.,focus=1,start=0,wave=0.,pressure=0.,take=0)
    h = v["growl"]
    s = v["score"].follow(f,h)
    e,db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,food=0,take=s.drops,wave=0.)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip,fold,scene = n//8%2,n//16%2,(n//32+v["take"])%4
    v["pop"] = 0. if s.drop or f.pad["uncork"].pressed else v["pop"]+db
    pop = v["pop"]
    burst = min(1.,max(0.,(10-pop)*.5))
    go = max(s.drive,burst)
    loose = max(burst, min(1.,s.storm*1.28) if s.drops else 0.)
    v["time"] += db
    v["bang"] = 0. if e.kick or s.drop else v["bang"]+db
    v["spit"] = 0. if e.snap else v["spit"]+db
    k,r,t = v["bang"],v["spit"],v["time"]
    v["age"] += db
    if h.note or f.pad["bite"].pressed or (h.on and abs(h.pitch-v["gut"])>.2 and v["age"]>.36):
        v.update(age=0.,food=v["food"]+1,focus=-v["focus"],gut=h.pitch)
        v["pressure"] += .32*f.knob["hunger"]
    v["rise"] += (v["pressure"]-v["rise"])*(1-np.exp(-db/.24))
    v["wave"] += db*(.28+.75*go+.85*h.level)
    clock = v["wave"]+v["rise"]
    eat = min(1.,max(h.level,np.exp(-v["age"]/.43)))
    froth = f.knob["bubbles"]
    before = min(1.,max(0.,(24-s.togo)/24))
    # Sugar bricks above the fermentation line. One fresh bite advances
    # the line on one leg. By the build only the last course is left.
    i = v["post"]
    x,y,z = np.sign(a.x[i]), a.y[i]/.77, a.z[i]
    lane = v["lane"]
    turn = (x==v["focus"])
    back = z<0
    depth = v["depth"][i]
    active = (~back) | (loose>.52)
    step = (v["food"]//2%6 + turn)/7.
    surface = -.83+1.32*step+.21*e.rumble+.16*e.thump
    surface += before*(.87-surface)
    cell = (y+1)*3.5+.13*lane
    sugar = (np.abs(cell-np.floor(cell)-.5)<.26)*(y>surface+.08)*(~back)
    shade = (.45+.28*go)*(1-loose)
    post = c["sugar"]*(sugar*shade)[:,None]
    # Bubbles and buds slide independently on the four chords of a post.
    # The first flood pours down. Later floods meet halfway or boil upwards.
    drain = y.copy() if scene in (0,1) else -y
    if scene==2 or (fold and loose>.52):
        drain = abs(y)*1.26-.52
    if flip and loose>.52:
        drain *= x
    stream = drain if loose>.52 else -y
    q = stream*(1.38+.25*fold)+clock*.49+.44*x+.34*lane+back*.55
    d = q-np.rint(q)
    size = (.125+.053*e.rumble+.034*burst)*froth
    bead = cap(d,size)
    bud = cap(d-.34,size*.39)*(.45+eat*.55)*(~back)
    filled = np.where(loose>.52,1.,np.clip(8*(surface-y),0,1))
    bubbles = (bead+.79*bud)*filled*active
    post += c["foam"]*(bubbles*(.55+.32*go+.13*burst))[:,None]
    # Nuclei in the foam and a pressure surge up the glass with the kick.
    core = cap(d,size*.46)*filled
    pump = cap(y+.92-2.1*min(1.,k*1.24)-.18*lane,.26)*max(0.,1.22-k)
    post += c["yeast"]*((core*eat+pump*(~back))*(.26+.73*go)*active)[:,None]
    if pop<3:
        front = 1.11-1.12*pop if v["take"]!=2 else abs(1.14-1.12*pop)
        foam = cap(y-front-.21*lane,.42)*min(1.,3-pop)
        post += c["sugar"]*foam[:,None]*.88
    # One growl, one mouth. Cream lips framing an actual hole in the sugar.
    mouth = surface if loose<.5 else .66*np.sin(1.7*v["food"]+v["gut"])
    gap = np.abs(y-mouth)
    active = turn & ~back
    opening = .07+.22*min(1.,v["age"]*2.4)*eat
    lips = cap(gap-opening,.12)*active
    post *= (1-np.clip((.46-gap)*17,0,1)*active*max(.56,eat))[:,None]
    post += c["yeast"]*(lips*(.44+.89*eat))[:,None]
    post += c["sugar"]*(cap(gap-opening,.042)*active*eat)[:,None]
    rgb[i] += post*depth[:,None]
    # Colonies on the floor. The mother cell splits on each bass attack.
    j = v["rail"]
    u,ring,floor = v["u"],v["ring"],v["floor"]
    q = ring*(1.27 if scene!=3 else 1.76)-v["rise"]*(1-2*flip)-.07*t
    d = q-np.rint(q)
    mother = cap(d,(.157+.052*eat)*froth)
    daughter = cap(d-.17-.21*min(1.,v["age"]*1.53),.08*froth)
    low = (.55+.42*go)*floor
    cells = c["foam"]*(mother*low)[:,None]+c["yeast"]*(daughter*low)[:,None]
    kick = cap(abs(u)-k*1.58,.235)*max(0.,1.17-k)*go
    cells += c["sugar"]*(kick*floor*.78)[:,None]
    # Violet seal with a crack that races across it on each snare.
    # It splits open from the centre on the drop and the foam boils through.
    cut = abs(u) if not fold else 1-abs(u)
    lid = np.clip((cut-.12-.38*e.crack)*14,0,1)*(~floor)*(1-loose)
    lid *= ~v["side"]
    lid *= .64+.22*np.sin(4*u+t)
    slap = cap(cut-1.43*r,.32)*max(0.,1.12-r)
    spume = cap(d,.14+.057*burst)*loose
    cells += c["lid"]*(lid+slap*(~floor)*(.36+.68*go))[:,None]
    cells += c["foam"]*(spume*(~floor))[:,None]
    if pop<2:
        cells += c["lid"]*((~floor)*cap(abs(u)-pop*1.44,.62)*1.17)[:,None]
    rgb[j] += cells*(v["depth"][j]*np.where(v["side"],.39+.61*go,1.))[:,None]
    # Bubbles burst out through the top corners of the jar.
    j = v["corner"]
    top = a.y[j]>0
    chosen = (a.x[j]>0) ^ bool(flip)
    fizz = (a.grain[j]<.28+.53*e.air) & (chosen | (burst>.1))
    spray = (fizz*top*(.26+.73*max(e.crack,burst))*loose)
    seal = f.cube.diagonals[j]*top*(1-loose)*(.34+.58*e.crack)
    cells = (~top)*fizz*(.27+.53*e.thump)*go
    rgb[j] += (c["lid"]*seal[:,None]+c["sugar"]*spray[:,None]+c["yeast"]*cells[:,None])*v["depth"][j,None]
    rgb *= min(1.,.12+f.energy*3.3)*s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
