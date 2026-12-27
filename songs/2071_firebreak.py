"""Wild Fire, at night from a plane. An orange fire line runs both ways
round a farm, leaving a black scar. The lead throws white cinders over
the line, each starting another fire. The wind turns on the drop and
the whole front jumps the firebreak. On the second jump fire comes back
from four directions and the two perimeters burn towards one another."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Wild Fire", "artist": "Jack Beats", "bpm": 124.0, "seconds": 321}
SWATCHES = {"coal":"#a40b00", "edge":"#ff4600", "spark":"#ffcf54", "hot":"#fff4c2"}
KNOBS = {"wind":Knob(1.,.35,1.85), "fuel":Knob(1.,.55,1.5)}
PADS = {"spot fire":Pad("fire","spark"), "headwind":Pad("toggle","edge")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance round the land seen from the crowd, starting at the
    # middle of the floor. Continue the contour across the side rails.
    r = np.maximum(np.abs(x),np.abs(y))
    u,w = x/r,y/r
    land = np.where(-w>=abs(u), u, np.where(u>=abs(w),2+w,np.where(w>=abs(u),4-u,6-w)))
    lane = g.lane.astype(np.float32)
    rough = .09*np.sin(land*15+lane*5)+.047*np.sin(z*27+land*9)+.052*g.grain
    front = np.flatnonzero((z>.72) & (cube.posts | cube.rails | ~cube.diagonals))
    other = np.flatnonzero((z<-.72) & (cube.rails | (cube.posts & (abs(x)>.89))))
    bridge = np.flatnonzero((abs(z)<=.72) & cube.rails)
    ground = np.flatnonzero((y<-.74)&(z>.74))
    return dict(score=Score(),hero=Hero("lead",320,740), front=front, other=other, bridge=bridge,
                ground=ground, x=x, y=y, z=z, land=land, grain=g.grain, lane=lane,
                rough=rough, drift=0., gust=0., flip=1, time=0., start=0, act=0, spots=[],
                 kick=9., snap=9., bass=0., pitch=.5, note=9., count=0)


def dab(rgb,i,shade,amount):
    k = np.flatnonzero(amount>.01)
    if k.size:
        rgb[i[k]] += shade*amount[k,None]


def fire(rgb,i,c,d,fuel,grain,power):
    # Positive distance behind the line. The flame tips are ragged,
    # the black on each side is absolute.
    on = np.flatnonzero((d>-.02)&(d<fuel))
    if not on.size:
        return
    pos = i[on]
    q = d[on]/fuel
    fleck = grain[on]
    char = (.46+.48*fleck)
    flame = np.clip(1.32-2.05*q,0,1)*(.82+.4*fleck)
    rim = np.clip(1.65-abs(d[on]-.075)*14,0,1)*(.48+.52*fleck)
    hot = (fleck>.78)*np.maximum(0.,1-q*2)
    gain = power[on] if np.ndim(power) else power
    for channel in range(3):
        rgb[pos,channel] += gain*(char*c["coal"][channel]+flame*c["edge"][channel]+
                                  rim*c["spark"][channel]+hot*c["hot"][channel])


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,740),spots=[],drift=0.,gust=0.,time=0.,flip=1,act=0,
                 start=0,kick=9.,snap=9.,note=9.,count=0,bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    for key in ("kick","snap","time","note"):
        v[key] += dt
    if s.drop:
        v.update(act=s.drops,start=e.beats,flip=-v["flip"],drift=.86,gust=0.,spots=[])
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = (s.scene+v["act"])%4
    second = v["act"]>=2
    blown = max(0.,min(1.,(11-s.since)/3))
    go = max(blown,s.drive)
    alive = min(1.,.1+3.5*f.energy)
    if e.kick or s.drop:
        v["kick"] = 0.
        v["gust"] += .28*go
    if e.snap:
        v["snap"] = 0.
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.21))
    low = v["bass"]
    drag = v["gust"]*(1-np.exp(-dt/.22))
    v["gust"] -= drag
    wind = v["flip"]*(-1 if f.pad["headwind"].active else 1)
    pace = (.053+.17*go+.16*low+.27*blown)*dt+drag
    v["drift"] += pace*f.knob["wind"]
    t,k,snap = v["time"],v["kick"],v["snap"]
    build = min(1.,max(.13,s.togo/8))
    # The ignition point wanders over the floor and up one bank. On
    # every other eight it hits the farm, where two tongues split apart.
    origin = wind*(.61*np.sin(t*.29)+(.86 if n//16%2 else 0))
    if blown:
        origin = 4. if second else 0.
    farm = .5+.5*np.cos(np.pi*n/8)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.29) or f.pad["spot fire"].pressed:
        v.update(pitch=h.pitch,note=0.,count=v["count"]+1)
        place = (1.14+1.8*h.pitch)*(-1 if v["count"]%2 else 1)
        if f.pad["spot fire"].pressed:
            place = 4.
        v["spots"] = v["spots"][-1:]+[[place,0.,.57+.36*h.pitch]]
    # The edge splits in two, then the uphill front on the far side
    # takes the wind. The reverse burn leaves a dark island between.
    for back,i in enumerate((v["front"],v["other"])):
        if back and go<.23 and not blown:
            continue
        a = v["land"][i]
        grain = v["grain"][i]
        d = abs((a-origin+4)%8-4)
        reverse = back ^ (wind<0) ^ bool(second and blown)
        if reverse:
            d = 4-d
        ripple = v["rough"][i]+.08*np.sin(5*a-3.4*t+v["lane"][i]*5)
        around = .45*farm*np.sin(3.15*d)*np.clip(1.7-abs(d-2.1),0,1)
        d = d+around+ripple
        if act==3 and go>.5:
            d += .42*np.sin(t*1.6+a*2)
        folds = 2 if blown or (go>.6 and act==2) else 1
        gap = (v["drift"]-d-back*.72)%(4/folds)
        fuel = (.50+.36*go+.42*low+.15*e.thump)*f.knob["fuel"]
        if folds==2:
            fuel *= .62
        strength = (.7+.25*go+.25*blown) if not back else (.46*go+.43*blown)
        fire(rgb,i,c,gap,fuel,grain,strength)
        # Firebrands thrown over the break land in several places at once.
        if blown:
            ring = abs((a+2)%4-2)
            if second:
                ring = 2-ring
            push = (s.since*.59-ring+ripple-back*.7)%2
            fire(rgb,i,c,push,.47,grain,blown*(.82 if back else .98))
    # The kick knocks the hot ash out of the floor. Two arcs fly out
    # from the middle and burn away at the ends of the rail.
    i = v["ground"]
    d = abs(v["x"][i]-.27*np.sin(t*.6))
    behind = k*1.68+.14-d+v["rough"][i]
    fire(rgb,i,c,behind,.42+.55*low,v["grain"][i],go*max(0.,1.4-k))
    # The snare lofts embers along the depth beams. They land at the
    # front on the next hit. The drop drives a much wider bow across.
    i = v["bridge"]
    z = v["z"][i]
    lane = (v["x"][i]*v["y"][i]>0)
    bow = .24*np.sin(4*v["x"][i]+t*2)+.14*lane
    cross = (.75+z if wind>0 else .75-z)+bow+v["rough"][i]
    hit = (lane==(n//8%2)) | (blown>.1)
    fire(rgb,i,c,.22+2.43*snap-cross,.74+.42*low,v["grain"][i],hit*go*max(0.,1.28-snap))
    if blown:
        fire(rgb,i,c,(s.since*1.5-cross+.28)%2,.94,v["grain"][i],blown)
    ember = (v["grain"][i]>.79)&(abs(cross-.6-.42*np.sin(t*2))<.65)
    dab(rgb,i,c["spark"],ember*min(1.,e.air*2.4)*go)
    rgb *= s.light*build*(1-.21*h.shine)
    # A burning core for each note, with an expanding ring around it.
    i = v["front"]
    for spot in v["spots"]:
        x,age,speed = spot
        # Both ignition zones are on the front. Only the roof pad
        # needs to wrap across a seam.
        d = abs(v["land"][i]-x)
        d = np.minimum(d,abs(8-d))+v["rough"][i]*.6
        glow = max(0.,1-age/2.2)
        dab(rgb,i,c["hot"],(d<.15+.09*h.level)*min(1.,glow**3*1.5)*s.hero_light)
        fire(rgb,i,c,.12+age*speed-d,.39+.18*low,v["grain"][i],glow*s.hero_light)
        spot[1] += dt
    v["spots"] = [a for a in v["spots"] if a[1]<2.2]
    rgb *= alive*(.37+.63*build)
