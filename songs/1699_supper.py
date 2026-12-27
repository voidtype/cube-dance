"""A navy cargo trike pedals up. Each clap opens another piece of the
stall, from the counter to the rolled red canopy. The hook calls the next
blue customer up to the hatch. At the drop the kitchen turns inside out.
Food flips off a hot pink griddle under swinging butter-yellow bulbs.
The second rush opens both hatches and serves from the ceiling too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tonight - Radio Edit", "artist": "Danny Byrd, Netsky", "bpm": 174.0, "seconds": 217}
SWATCHES = {"box": "#1724b7", "queue": "#228aff", "canopy": "#ff052f",
            "griddle": "#ff1178", "bulb": "#ffdf87"}
KNOBS = {"swing": Knob(1.,0.,2.), "toss": Knob(1.,.35,1.5)}
PADS = {"order": Pad("fire","bulb"), "hatches": Pad("hold","griddle")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rails = []
    for roof in (False,True):
        i = np.flatnonzero(cube.rails & ((y>0)==roof) & (z>-.79))
        u = np.where(z>.79,x,np.sign(x)*(2-z))
        rails.append((i,u[i],abs(u[i]),z[i]>.79))
    j = np.flatnonzero(cube.posts & (z>0))
    m = np.flatnonzero(cube.corners & (z>0))
    return dict(hero=Hero("lead",335,990), score=Score(), rails=rails, posts=j,
                height=cube.xyz01[j,1], right=x[j]>0, outer=abs(x[j])+abs(z[j])>1.84,
                hubs=m, high=y[m]>0, east=x[m]>0, cross=cube.diagonals[m],
                clock=0., start=0, order=0, pitch=.4, note=9., flipped=0, pedal=0.,
                kick=9., clap=9., stove=0., rolled=0., count=0, step=0.,
                hungry=0., side=0, doors=np.zeros(4), tosses=[])


def paint(rgb,i,col,a):
    hit = np.flatnonzero(a>.009)
    if hit.size:
        j,level = i[hit],a[hit].astype(np.float32)
        for k in range(3):
            rgb[j,k] += col[k]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,990),clock=0.,start=0,order=0,pitch=.4,note=9.,
                 flipped=0,pedal=0.,kick=9.,clap=9.,stove=0.,rolled=0.,
                 count=0,step=0.,hungry=0.,side=0,tosses=[])
        v["doors"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,flipped=s.drops,count=4,order=0,step=0.,tosses=[])
        if f.track and f.track.phrase:
            v["flipped"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                               for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["start"]
    rev,pan,act = n//8%2,n//16%2,s.scene%3
    second = v["flipped"]>=2
    both = second or f.pad["hatches"].held
    rush = max(float(f.pad["hatches"].held),min(1.,max(0.,(12-s.since)/4)))
    go = max(rush,s.drive)
    if s.calm>7 and s.since>20:
        v["count"] = min(v["count"],1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["count"] = min(4,v["count"]+1)
        v["side"] ^= 1
    if e.kick:
        v["pedal"] += .22
    ready = min(4,max(0.,v["clock"]/3-1))
    opening = max(4*rush,min(ready,v["count"]))
    v["doors"] += (np.clip(opening-np.arange(4),0,1)-v["doors"])*(1-np.exp(-b/.48))
    flap,counter,pipe,awning = v["doors"]
    v["rolled"] += (v["pedal"]-v["rolled"])*(1-np.exp(-b/.31))
    v["stove"] += (max(rush,go*float(s.drops>0))-v["stove"])*(1-np.exp(-b/1.6))
    hot = max(rush,v["stove"])
    v["note"] += b
    call = h.note or f.pad["order"].pressed or (h.on and v["note"]>.29 and abs(h.pitch-v["pitch"])>.20)
    if call:
        v.update(order=v["order"]+1,note=0.,pitch=h.pitch)
    v["step"] += (v["order"]-v["step"])*(1-np.exp(-b/.15))
    v["hungry"] += (.22+.63*go+.15*h.shine-v["hungry"])*(1-np.exp(-b/2))
    voice = max(np.exp(-v["note"]/.46),h.level*.83)
    k,a,t = v["kick"],v["clap"],v["clock"]
    # Front bed of the trike. The counter snaps down from a hinge at
    # one end. On the drop the red-hot grate is suddenly on the outside.
    for roof,(i,u,r,face) in enumerate(v["rails"]):
        far = np.where(face,1.,.52)
        hinge = (u*(-1 if rev else 1)+1)*.5
        oven = (roof==0) if not both else (roof==pan or rush>.01)
        if not roof:
            box = (abs(u+.63*(1-flap))<.35+.57*flap)
            wheel = abs(abs(u+.57*(1-flap))-.22-.29*counter)
            paint(rgb,i,c["box"],box*(.62-.55*hot))
            paint(rgb,i,c["queue"],(wheel<.112)*(1-hot)*(.64+.34*e.thump))
            paint(rgb,i,c["canopy"], (hinge<counter)*face*(.24+.37*e.thump)*(1-hot))
        else:
            lip = np.clip((awning-hinge)*15,0,1)*face
            # The clap whips the valance up, exposing the lower edge in scallops.
            teeth = np.sin(12*u+2.3*e.crack+pan*np.pi)
            paint(rgb,i,c["canopy"],lip*(teeth>-.38)*(.47+.35*go))
            cut = abs(hinge-min(1.,a*1.2))
            paint(rgb,i,c["bulb"],np.clip(1.4-6*cut,0,1)*go*face*max(0.,1-a)*.82)
        if oven:
            radius = r if act!=2 else abs(u+.35*np.sin(1.2*t))
            grate = (radius*(3.6+pan)+.42*e.thump)%1
            depth = .36+.65*e.rumble+.42*rush
            paint(rgb,i,c["griddle"],(radius<depth)*(grate<.56)*hot*(.62+.46*e.rumble)*far)
            sizzle = np.clip(1.5-abs(radius-1.89*k)*4.7,0,1)
            paint(rgb,i,c["bulb"],sizzle*hot*max(0.,1-k)*.77)
        # Hungry dots on the side rails advance exactly one place per call.
        line = abs(u)-.86
        if not roof:
            # A queue along the front edge turns the corner into the side street.
            apron = u*(-1 if pan else 1)
            dots = (apron*2.35 + v["step"])%1
            people = face & (apron>-.57) & (dots<.36)
            rgb[i[people]] *= .09
            paint(rgb,i,c["queue"],people*(.72+.22*voice))
            line += .05
        wait = (line*2.6+v["step"])%1
        lane = (u>0)==bool(pan)
        queue = (line>0)&(line<.24+1.22*v["hungry"])&(wait<.35)
        paint(rgb,i,c["queue"],queue*np.where(lane|both,.86,.44)*(1 if not roof else .12))
    # End panels open separately. Each hit kicks a panful in a real arc.
    i,u,right = v["posts"],v["height"],v["right"]
    hinge = right==bool(pan)
    position = np.where(hinge,.12+.55*flap,.08+.79*pipe)
    door = (u<position)&(u>.065)&((u<.33)|(u>.47))
    paint(rgb,i,c["box"],door*(.71-.60*hot)*(v["outer"]| (hot<.42)))
    steam = (u-.63*v["rolled"]-.23*t)% .38
    paint(rgb,i,c["queue"],(steam<.10)*~hinge*pipe*(.31+.5*go))
    if e.kick or s.drop or f.pad["order"].pressed:
        v["tosses"] = v["tosses"][-2:] + [(0.,v["side"],.52+.34*e.rumble)]
    lifetime = 1.36 if act!=1 else .93
    for life,side,height in v["tosses"]:
        y = .04+min(.94,4*life*(1-life)*height*f.knob["toss"])
        d = abs(u-np.where((right==bool(side))| (not both),y,1-y))
        tossed = np.clip(1.4-d*8.9,0,1)*((right==bool(side))|both| (rush>.1))
        paint(rgb,i,c["griddle"],tossed*(.42+.58*go)*(.12+.88*flap))
        paint(rgb,i,c["bulb"],(d<.044)*tossed*hot*.82)
    v["tosses"] = [(w+b/lifetime,side,y) for w,side,y in v['tosses'] if w+b/lifetime<1]
    # Hinged service hatch. The snare changes sides and swings it out.
    sweep = np.clip(1.5-abs(u-(.88-.85*min(1.,a*1.16)))*4.6,0,1)
    paint(rgb,i,c["canopy"],sweep*(right==bool(v["side"]))*go*max(0.,1-.72*a))
    j = v["hubs"]
    hatch = (v["east"]==bool(v["side"]))|both
    paint(rgb,j,c["box"],(~v["high"])*(.71-.63*hot))
    paint(rgb,j,c["canopy"],v["high"]*hatch*awning*(.53+.47*e.crack))
    paint(rgb,j,c["griddle"],(~v["high"])*hot*(v["cross"]|hatch)*(.5+.5*e.rumble))
    if rush:
        reveal = min(1.,.27+s.since*1.26) if not f.pad["hatches"].held else 1.
        paint(rgb,i,c["griddle"],(abs(u-.5)<.5*reveal)*rush*(.79-.71*reveal))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # A swinging sign becomes five light bulbs. Each note selects a bulb,
    # which sends a ticket across the counter to the customer below.
    i,x,r,face = v["rails"][1]
    offset = .112*f.knob["swing"]*np.sin(1.37*t+2*x+.53*e.crack)
    pos = (x-offset)*2.72
    bulb = np.rint(pos)
    chosen = bulb==(v["order"]%5-2)
    glass = np.clip(1.38-abs(pos-bulb)*6.2,0,1)*face*(abs(bulb)<3)
    bulbpower = np.where(chosen,.68+.5*voice,.05+.45*hot+.17*awning)
    rgb[i[face & (abs(pos-bulb)<.30)]] *= .07
    paint(rgb,i,c["bulb"],glass*bulbpower*s.hero_light)
    i,x,r,face = v["rails"][0]
    slip = abs(x-(v["order"]%5-2)*.35*(1-2*min(1.,v["note"])))
    paint(rgb,i,c["queue"],np.clip(1.5-6*slip,0,1)*(.35+.77*voice)*s.hero_light)
    rgb *= min(1.,.17+3*f.energy)
