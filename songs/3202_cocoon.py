"""A silkworm cocoon in a cup of tea. On each syllable another turn slips
free, lifting the bobbing ivory bundle. Kicks send rings through the tea and
snares pull the line taut. The drop unravels it in a single vermilion skein.
On the second pull two ends come up from opposite lips and knot at the crown."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Chinese Silk (Calibre remix)", "artist":"Un-Cut","bpm":180.72,"seconds":223}
SWATCHES = {"lacquer":"#960019","silk":"#ff2b12","tea":"#de5312","ivory":"#ffe7bd"}
KNOBS = {"reel":Knob(1.,.35,1.85), "ply":Knob(1.,.58,1.43)}
PADS = {"tug":Pad("fire","ivory"), "twin":Pad("toggle","silk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    cup = np.flatnonzero((y<-.78) | cube.posts)
    front = np.flatnonzero(z>.79)
    roof = np.flatnonzero(cube.rails & (y>0) & (np.abs(x)>.78))
    # Three lengths of silk round the visible arch. The four physical
    # strips on each edge are separate plies of the same thread.
    across = (y[front]>np.abs(x[front]))
    arch = np.where(across,1.5+.5*x[front],
                    np.where(x[front]<0,.5+.5*y[front],2.5-.5*y[front]))
    ply = (z[front]-.91)*6 + (np.maximum(np.abs(x[front]),y[front])-.91)*3
    post = (y[front]>-.79)|(np.abs(x[front])>.78)
    bundles = []
    for side in (-1,1):
        d = np.hypot(x-side,z-1)
        i = np.flatnonzero((d<.66)&(y<.39))
        bundles.append((i,d[i],y[i],(z[i]-.9)*9+3*x[i]*side))
    return dict(hero=Hero("voice",310,905),score=Score(),cup=cup,height=y[cup]+1,
                rad=np.hypot(x[cup]+1,z[cup]-1), reverse=np.hypot(x[cup]-1,z[cup]-1),
                depth=z[cup],bundle=bundles,
                front=front[post],arch=arch[post],ply=ply[post],
                roof=roof,z=z[roof],side=np.sign(x[roof]),
                t=0.,step=0.,draw=0.,pull=0.,tug=9.,snap=9.,kick=9.,
                sub=0.,open_silk=0.,pearl=.5,start=0,second=False)


def put(rgb,i,tone,a):
    m = np.flatnonzero(a>.01)
    if m.size:
        j,w = i[m],a[m].astype(np.float32)
        for k in range(3):
            rgb[j,k] += w*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,905),step=0.,draw=0.,pull=0.,tug=9.,
                 snap=9.,kick=9.,sub=0.,open_silk=0.,start=0,second=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(start=e.beats,open_silk=1.,step=0.,draw=0.,pull=0.,second=s.drops>1)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            v["second"] = sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                              for i,p in enumerate(phrases) if p.time<=f.track.elapsed)>1
    n = e.beats-v["start"]
    act = (n//32)%3
    twin = v["second"] != f.pad["twin"].active
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["tug"] += b
    if h.note or f.pad["tug"].pressed:
        v["tug"] = 0.
        v["pearl"] = h.pitch
        v["step"] += .16+.25*h.pitch
    v["draw"] += (v["step"]-v["draw"])*(1-np.exp(-b/.19))
    v["sub"] += (min(1.,e.rumble)-v["sub"])*(1-np.exp(-b/.21))
    bass = v["sub"]
    surge = max(0.,min(1.,(11-s.since)/3))
    go = max(surge,s.drive)
    build = min(1.,max(0.,(10-s.togo)/10))
    target = max(surge,float(s.drops>0)*go*(1-build))
    v["open_silk"] += (target-v["open_silk"])*(1-np.exp(-b/2.5))
    free = v["open_silk"]
    tug = np.exp(-v["tug"]/.48)
    yank = np.exp(-v["snap"]/.44)
    v["pull"] += b*f.knob["reel"]*(.074+.17*go+.26*bass+.25*yank)
    twist = v["pull"]+.63*v["draw"]
    alive = min(1.,.18+3.4*f.energy)
    # Tea is deepest against the curved wall. The kick makes an expanding
    # circular wave; on the return it is reflected from the opposite lip.
    i,d,y = v["cup"],v["rad"],v["height"]
    if twin or n//16%2:
        d = np.minimum(d,v["reverse"]) if twin else v["reverse"]
    near = np.where(v["depth"]>.65,1.,.54)
    liquid = d+.53*y
    crest = np.abs(liquid-.28-2.35*v["kick"])
    tea = .19+.42*bass+.13*np.sin(d*3.4+t*.93)
    ripple = np.cos(9*liquid-5*twist)
    wet = (y<tea)&(ripple>.12)
    put(rgb,i,c["lacquer"],wet*near*(.41+.72*go))
    put(rgb,i,c["tea"],(y<tea)*(ripple>.73)*near*(.17+.68*bass)*go)
    put(rgb,i,c["silk"],(np.abs(y-tea)<.084)*near*go)
    kick = np.clip((.30-crest)*9,0,1)*np.clip(1.44-v["kick"],0,1)
    put(rgb,i,c["tea"],kick*go*.96)
    put(rgb,i,c["ivory"],kick*(crest<.079)*go*.62)
    # A snare gives a sharp flick over the rim towards the back of the cup.
    i = v["roof"]
    slap = np.abs(v["z"]-1+v["snap"]*2.25)
    along = (v["side"]==(-1 if n//8%2 else 1))|twin
    put(rgb,i,c["ivory"],(slap<.26)*along*go*.72)
    put(rgb,i,c["silk"],(slap<.5)*go*.74)
    if free>.12:
        # The sheen moves from the arch into the side rails, then the
        # feeding ends go back through the tea on the second pull.
        gleam = np.cos(v["z"]*6+twist*5*v["side"])
        put(rgb,i,c["silk"],(gleam>.18)*free*(.46+.38*surge))
        put(rgb,i,c["ivory"],(gleam>.91)*free*.63)
        if twin:
            put(rgb,v["cup"],c["silk"],(ripple<-.61)*(y<.51)*free*.74)
    rgb *= s.light*(1-.82*build)

    # Bobbing cocoon of concentric rings. The little ivory cap rolls up
    # with the voice. At the pull, the last turn comes off the outside.
    shrink = max(0.,1-1.7*s.since) if s.since<1 else 0.
    size = max(shrink,1-free)
    for k,(i,d,y,lane) in enumerate(v["bundle"]):
        if size<.035 or (k and not twin):
            continue
        centre = -.52+.12*np.sin(1.7*t+k)+.17*tug+.09*bass
        egg = np.sqrt((1.23*d)**2+(.75*(y-centre))**2)
        r = size*(.32+.055*h.level+.062*go)
        wrap = .5+.5*np.cos(31*egg-6.28*twist+lane)
        put(rgb,i,c["tea"],(egg<r)*(.27+.23*wrap)*s.hero_light)
        put(rgb,i,c["ivory"],(egg<r)*(wrap>.60)*(.65+.32*tug)*s.hero_light)
        put(rgb,i,c["ivory"],(np.abs(egg-r)<.045)*(.58+.42*tug)*s.hero_light)

    # Pull one end along the arch. The lacquer-red folds travel at the
    # speed of the bass, the pearl travels exactly one step per syllable.
    i,u,lane = v["front"],v["arch"],v["ply"]
    if twin:
        u = np.minimum(u,3-u)*2
    elif act==2 and free>.5:
        u = 3-u
    if n//8%2:
        lane = -lane
    fan = f.knob["ply"]
    phase = .13*lane*np.sin(5*u-2*twist)*(1-yank)
    wave = u+phase
    end = .43+(.88+1.10*free+.16*act)*(1-abs((v["draw"]*.57)%2-1))
    end += (.29+.24*v["pearl"])*tug
    reach = min(3.,end*(1-free)+3*free)
    if s.since<1:
        reach = min(3.,1.27+3.8*s.since)
    loose = np.clip((reach-wave)*15,0,1)
    loose *= np.clip((wave-.52*(1-free))*18,0,1)
    coils = (wave*(1.45+.44*(act==1))-.82*twist)%1
    body = coils<(.17+.13*bass+.22*free)*fan
    rim = (coils<.09*fan)
    seam = np.abs(lane)<.39
    strength = (.45+.46*go+.18*surge)*(1-.73*build)
    put(rgb,i,c["silk"],body*loose*strength*s.light)
    put(rgb,i,c["lacquer"],seam*loose*(.38+.53*go)*s.light)
    put(rgb,i,c["tea"],rim*loose*strength*.87*s.light)
    # Snap tight along one strand instead of flashing the whole arch.
    cut = np.abs(u-1.5)
    put(rgb,i,c["ivory"],(cut<1.1*yank)*seam*go*.52*s.light)
    # The first unfurling is a continuous band, the next one ties a knot.
    if surge:
        tail = np.clip(1.-s.since/4.8,0,1)
        put(rgb,i,c["silk"],loose*(~body)*tail*.88)
        put(rgb,i,c["ivory"],(np.abs(wave-reach)<.14)*surge*.86)
    if twin:
        knot = np.abs(3-u-.19-.17*np.sin(3*t))
        put(rgb,i,c["silk"],(knot<.27)*free)
        put(rgb,i,c["ivory"],(knot<.064)*free*(.42+.45*tug))
    pearl = np.abs(wave-end)
    put(rgb,i,c["ivory"],np.clip((.106+.08*tug-pearl)*14,0,1)*
        (.62+.55*tug+.29*h.level)*s.hero_light)
    # The outer fibres catch light only at the two creases of the silk.
    if surge:
        shine = np.abs(coils-.73)
        put(rgb,i,c["ivory"],(shine<.078)*surge*loose*.63)
    rgb *= alive
