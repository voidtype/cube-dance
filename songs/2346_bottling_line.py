"""Pop a Bottle. Green glass shuffles along the front rail, one station
per kick. The singer fills a pair of giant bottles, each syllable another
gulp, and the clap crimps gold caps. One bottle shakes in the build.
At the drop its cork shoots up and the rest follow in line, spraying
pink fizz along the roof. Next time they pop in pairs, then all together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pop A Bottle (Fill Me Up)", "artist": "Jessica Mauboy", "bpm": 126.0, "seconds": 224}
SWATCHES = {"glass": "#00e66a", "juice": "#ff1678", "foam": "#ffbbda", "cap": "#ffbe15"}
KNOBS = {"gulp": Knob(1., .32, 1.68), "fizz": Knob(1., .25, 1.75)}
PADS = {"pop": Pad("fire","cap"), "refill": Pad("hold","juice")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Number bottles in line order, starting at the two front posts.
    p = np.flatnonzero(cube.posts)
    bottle = np.where(z[p]>0,x[p]>0,2+(x[p]<0).astype(int)).astype(int)
    outer = (abs(x[p])>.91)
    high = np.flatnonzero(cube.rails & (y>0) & (z>-.79))
    floor = np.flatnonzero(cube.rails & (y<0) & (z>-.79))
    front = z[floor]>.79
    along = np.where(front,x[floor],np.sign(x[floor])*(1.6-z[floor]))
    grit = cube.rng.random(cube.n).astype(np.float32)
    routes = []
    for a in (3,7,6,2):
        for axis in (4,1):
            idx,u = cube.route(a,a^axis)
            routes.append((a,idx,u,grit[idx]))
    return dict(score=Score(),singer=Hero("voice",510,1370),p=p,bottle=bottle,
                y=(y[p]+.80)/1.60,outer=outer,grain=grit[p],lane=(abs(z[p])>.91),
                high=high,front=z[high]>.79,x=x[high],floor=floor,along=along,
                visible=front,base=y[floor]<-.91,near=z[floor]>.91,routes=routes,
                corners=np.flatnonzero(cube.corners & (y<0) & (z>0)),
                cross=cube.diagonals,levels=np.array([.23,.48,.16,.32]),
                pops=np.full(4,99.),gulp=np.full(4,9.),due=np.full(4,99.),
                count=0,clock=0.,step=0.,belt=0.,kick=9.,clap=9.,low=0.,
                start=0,order=0,serving=0,pitch=.5,wait=9.,valve=0)


def light(rgb,i,c,a):
    j = np.flatnonzero(a>.007)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(singer=Hero("voice",510,1370),count=0,clock=0.,step=0.,belt=0.,
                 kick=9.,clap=9.,low=0.,start=0,order=0,serving=0,pitch=.5,wait=9.,valve=0)
        w["levels"][:] = [.23,.48,.16,.32]
        w["pops"][:] = w["due"][:] = 99.
        w["gulp"][:] = 9.
    h = w["singer"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["clock"] += b
    w["wait"] += b
    w["pops"] += b
    w["gulp"] += b
    w["due"][w["due"]<9.] -= b
    if s.drop:
        w.update(start=e.beats,order=s.drops)
        if f.track and f.track.phrases:
            ph = f.track.phrases
            w["order"] = max(s.drops,sum(p.kind=="chorus" and (not i or ph[i-1].kind!="chorus")
                                         for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        w["levels"][:] = .75
        w["pops"][:] = 99.
    n,t = e.beats-w["start"],w["clock"]
    big = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,big)
    order = (w["order"]-1)%3
    # Reset a four-beat round on each drop. A new call can set off a bottle
    # once its last jet has fallen back into the glass.
    if s.drop or (e.beat and s.since<10 and n in (4,8) and w["count"]!=n):
        w["count"] = n
        w["due"][:] = ((0.,.72,1.44,2.16),(.48,0.,.48,0.),(0.,0.,0.,0.))[order]
    if e.kick or s.drop:
        w["kick"] = 0.
        w["step"] += -1 if (n//16+w["order"])%2 else 1
    else:
        w["kick"] += b
    if e.snap:
        w["clap"] = 0.
        w["valve"] = 1-w["valve"]
        # Move a capped bottle off the line and present a fresh empty one.
        sealed = 1-w["serving"]
        if w["levels"][sealed]>.57 and w["gulp"][sealed]>.42:
            w["levels"][sealed] = .11
    else:
        w["clap"] += b
    k,a = w["kick"],w["clap"]
    w["belt"] += (w["step"]-w["belt"])*(1-np.exp(-b/.14))
    w["low"] += (min(1.,e.rumble)-w["low"])*(1-np.exp(-b/.11))
    low,hit,slap = w["low"],np.exp(-k/.34),np.exp(-a/.31)
    fill = w["levels"]
    fill -= b*(.058+.079*go)
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.18 and w["wait"]>.27):
        w.update(wait=0.,pitch=h.pitch)
        j = w["serving"]
        if fill[j]>.64 or (n//8%2 and w["gulp"][j]<1.):
            j = 1-j
        w["serving"] = j
        fill[j] += (.15+.21*h.pitch)*f.knob["gulp"]
        fill[3-j] += .19
        w["gulp"][j] = 0.
        if s.storm>.56 and s.since>11 and fill[j]>.75 and w["pops"][j]>3:
            w["due"][j] = 0.
    if f.pad["refill"].held:
        fill += .9*b
    if f.pad["pop"].pressed:
        w["due"][w["serving"]] = 0.
    fire = w["due"]<=0
    w["pops"][fire] = 0.
    w["due"][fire] = 99.
    fill[fire] = .10
    np.clip(fill,.13,.79,out=fill)
    # A kick shunts the line by one pitch. The neck narrows to the outside
    # strip. Bottles leaving the central nozzle have a pink belly.
    i = w["floor"]
    u = w["along"]
    pos = u*3.1-w["belt"]-.1*hit
    v = pos-np.rint(pos)
    bottle = (abs(v)<.218) | ((v>.24) & (v<.39) & w["near"])
    full = u*(1 if (n//16+w["order"])%2==0 else -1) > -.12
    strength = np.where(w["visible"],.96,.53*go*(w["base"] | (big>.6))*(abs(u)<1.48))
    juice = full & w["base"] & (abs(v)<.25)
    light(rgb,i,c["glass"],(bottle & ~juice)*strength*(.59+.41*hit))
    light(rgb,i,c["juice"],juice*strength*(.61+.49*low))
    light(rgb,i,c["cap"],(abs(v-.4)<.067)*full*strength*(.26+.73*slap))
    i = w["corners"]
    light(rgb,i,c["glass"],w["cross"][i]*(.28+.55*low))
    light(rgb,i,c["foam"],(~w["cross"][i])*hit*go*.81)

    # The liquid level, meniscus and shoulder of each giant bottle.
    j,y = w["bottle"],w["y"]
    i = w["p"]
    front = j<2
    age = w["pops"][j]
    glass = w["outer"]
    pressure = min(1.,max(0.,(16-s.togo)/12))
    wobble = .061*pressure*np.sin(14*t)*(j==0)
    side = np.where(front,1.,.44*big)
    head = .78+.095*hit+wobble+.047*np.sin(t*1.9+j*2)
    cap = head+.085-.12*slap
    mouth = (y>head) & (y<cap+.025) & w["lane"]
    shape = ((y>.035) & (y<head) & glass) | mouth
    if s.calm>4 and not big:
        shape &= front & (w["lane"] | (j==w["serving"]))
    # Keep black space between the moving liquid and the shoulder.
    shape &= (y<.28) | (y>head-.19) | w["lane"]
    alive = np.clip((age-1.3)*1.2,0.,1.)
    light(rgb,i,c["glass"],shape*side*alive*(.36+.39*low))
    level = np.minimum(head,fill[j]+.082*low+.064*np.sin(4*t+3*j)+.14*pressure*(j==0))
    drink = (y<level) & ~glass & (y>.035)
    drink &= (y>level-.34) | (w["lane"] & (y<.21))
    light(rgb,i,c["juice"],drink*side*alive*(.69+.31*h.level))
    light(rgb,i,c["cap"],(abs(y-cap)<.044+.046*slap)*side*alive*(.66+.48*slap))
    # Bass makes the bubbles rush upward, the kick punches a slug up the neck.
    gas = np.cos(39*y-6*t-3*low+j*1.6)
    pearls = drink & (gas>.46) & (w["grain"]<.24*f.knob["fizz"])
    light(rgb,i,c["foam"],pearls*side*(.25+.75*low))
    pump = np.clip(1.6-abs(y-1.45*k)*7,0,1)
    light(rgb,i,c["juice"],pump*side*go*.85*alive)
    # A press comes down on the claps, opening out from the centre.
    r,x = w["high"],w["x"]
    dx = abs(abs(x)-min(.77,.09+1.55*a))
    press = (dx<.18+.11*slap) & w["front"]
    light(rgb,r,c["cap"],press*max(0.,1.-a)*(.52+.51*go))
    nozzle = (-1 if w["valve"]==0 else 1)*(.17+.45*h.pitch)
    light(rgb,r,c["glass"],(abs(x-nozzle)<.17)*w["front"]*(.45+.5*h.level))
    # Jets accelerate out of the neck and fall back as strings of drops.
    apex = .34+1.88*age-.86*age*age
    spray = np.clip((apex-y)*16,0,1)*np.clip((y-age*.21+.24)*9,0,1)
    mist = np.clip(1.65-age*.63,0,1)
    light(rgb,i,c["juice"],spray*mist*(.89+.2*front))
    light(rgb,i,c["foam"],spray*mist*(w["grain"]<.18*f.knob["fizz"]))
    light(rgb,i,c["cap"],(abs(y-apex)<.09)*mist*1.2)
    for m,(_,idx,d,grain) in enumerate(w["routes"]):
        elapsed = w["pops"][m//2]
        if .24<elapsed<2.85:
            lag = (elapsed-.28)*.84-d
            ripple = np.clip(lag*18,0,1)*np.clip(1-lag/.52,0,1)
            light(rgb,idx,c["juice"],ripple*.88)
            light(rgb,idx,c["foam"],ripple*(grain<.22*f.knob["fizz"]))
            light(rgb,idx,c["cap"],(abs(lag)<.065)*.95)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Each gulp lands as a bright moving collar on the meniscus.
    elapsed = w["gulp"][j]
    ring = abs(y-level-.33*np.exp(-elapsed/.16))
    gleam = np.maximum(np.exp(-elapsed/.59),.58*h.level*(j==w["serving"]))
    light(rgb,i,c["foam"],(ring<.049+.059*gleam)*gleam*front*s.hero_light)
    rgb *= min(1.,.15+3*f.energy)
