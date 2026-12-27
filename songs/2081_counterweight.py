"""Virtue. An ivory cube sits above a fluted jade pedestal. Each clear
note lets grains fall from a bag on the opposite side. The bag and idol
cross on the lintel and for one breath nothing happens. The pedestal
sinks a step. Darts spring from the walls, first in pairs, then crossing
from opposite ends and finally from all four sides of the chamber.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Virtue", "artist": "KOAN Sound", "bpm": 128.0, "seconds": 275}
SWATCHES = {"jade": "#00ba73", "bronze": "#a76016", "sand": "#ffc365",
            "ivory": "#fffdf7", "dart": "#ff2510"}
KNOBS = {"weight": Knob(1.,.55,1.42), "flight": Knob(1.,.55,1.55)}
PADS = {"volley": Pad("fire","dart"), "swap": Pad("toggle","ivory")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    across = cube.rails & (np.abs(x)<np.abs(z))
    into = cube.rails & ~across
    i = np.flatnonzero((~into) & (z>0))
    j = np.flatnonzero(into)
    k = np.flatnonzero(~into & (z<0))
    flutes = (z[i]>.96) | (np.abs(x[i])>.96)
    # Four banks, ceiling and floor first, then the two walls.
    banks = []
    for mask,coord in ((across & (y>0),x),(across & (y<0),x),
                       (cube.posts & (x<0),y),(cube.posts & (x>0),y)):
        a = np.flatnonzero(mask)
        banks.append((a,coord[a],z[a]>0))
    return dict(hero=Hero("lead",335,670), score=Score(), banks=banks,
                face=(i,x[i],y[i],cube.posts[i],cube.corners[i],flutes,
                      cube.rng.random(len(i)).astype(np.float32)),
                hall=(j,z[j],x[j]>0,y[j]>0), far=(k,x[k],y[k],cube.posts[k]),
                tick=0., start=0, trap=99., drops=0, pitch=.5, note=9., kick=9.,
                clap=9., bass=0., sand=[], darts=[], pin=0, knock=1, switch=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(tick=0.,start=0,trap=99.,drops=0,note=9.,kick=9.,clap=9.,
                 bass=0.,sand=[],darts=[],pin=0,switch=0.,hero=Hero("lead",335,670))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["trap"] += b
    manual = f.pad["volley"].pressed
    if s.drop or manual:
        v.update(trap=0.,start=e.beats,darts=[])
        if s.drop:
            v["drops"] = s.drops
            if f.track and f.track.phrase:
                p = f.track.phrases
                v["drops"] = max(s.drops,sum(q.kind=="chorus" and
                    (not l or p[l-1].kind!="chorus") for l,q in enumerate(p)
                    if q.time <= (f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    age,act = v["trap"],v["drops"]
    scene = (n//32)%3
    side = 1 if n//8%2 else -1
    double = n//16%2
    burst = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,burst)
    sprung = age<12 or (act>0 and go>.42 and s.togo>8)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass = float(v["bass"])
    v["note"] += b
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.27)
    if note:
        v.update(note=0.,pitch=h.pitch,pin=(v["pin"]+1)%4)
        v["sand"] = v["sand"][-3:]+[0.]
    if e.snap:
        v["knock"] *= -1
    # Slide both objects along the top, one just above the other.
    swapping = min(1.,max(0.,(4-s.togo)/2.4))
    target = max(swapping,float(sprung and s.togo>8))
    if f.pad["swap"].active:
        target = 1.-target
    v["switch"] += (target-v["switch"])*(1-np.exp(-b/.23))
    moved = float(v["switch"])
    mount = -1
    idol = mount*np.cos(np.pi*moved)*.93
    sink = (.12+.33*min(1.,age*3)+.15*bass)*sprung*f.knob["weight"]
    alive = min(1.,.12+3.7*f.energy)
    weight = alive*s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    i,x,y,post,corner,flute,grain = v["face"]
    # Stone drums locked together by the sub. A kick shoves a
    # bright collar up the shaft. The snare prises the blocks apart.
    shaft = (x*mount>0) & post & (y<.87-sink)
    cut = np.cos(17*(y+sink)+.71*e.thump)
    stone = shaft & (cut<.71-.48*e.crack) & (flute | (cut<-.4))
    collar = np.abs(y+.85-min(1.64,2.2*v["kick"]))<.18
    cap = shaft & (y>.55-sink)
    jade = stone*(.47+.53*bass)+cap*.43+collar*post*go*max(0.,1-v["kick"])
    plinth = (y<-.78) & (x*mount>.27) & ~post
    bronze = plinth*(.37+.54*bass)
    # The bag leaks in separate bunches accelerated by gravity.
    bag = np.maximum(np.abs(x+idol),np.abs(y-.91+sink))
    rough = (bag<.31+.13*grain) & (grain>.19)
    sand = rough*(.48+.5*grain)
    v["sand"] = [a+b for a in v["sand"] if a+b<1.68]
    for a in v["sand"]:
        dy = y-.74+sink+.92*a*a
        falling = (x*idol<0) & post & (np.abs(dy)<.14+.09*grain) & (grain>.31)
        sand += falling*(.43+.56*grain)
    # Light comes through paired arrow slits. They widen independently
    # from the two objects, giving the fast bass its own movement.
    axis = np.where(post,y,x)
    bank = np.cos((11+scene*3)*axis+side*bass*2.1)
    holes = (bank>.81-.32*bass) & ~corner & ~shaft & ((axis*side>0) | double | (go>.6 and not sprung))
    jade += holes*go*(.34+.37*bass)
    gong = (x*v["knock"]>0) & (np.abs(axis)<.74) & (bank<-.2)
    bronze += gong*go*max(0.,1-1.73*v["clap"])
    light = np.empty((len(i),3),np.float32)
    for a in range(3):
        light[:,a] = (jade*c["jade"][a]+sand*c["sand"][a]+bronze*c["bronze"][a])*weight
    # The ivory cube never leaves the audience's side.
    gem = np.maximum(np.abs(x-idol),np.abs(y-.93))
    halo = (gem<.38) & (gem>.23)
    light[halo] += c["bronze"]*weight*(.55+.45*h.level)
    light[gem<=.23] = c["ivory"]*s.hero_light*alive*(.68+.32*h.level)
    rgb[i] = light

    j,z,right,top = v["hall"]
    pair = (right==top) if double else (right!=top)
    rune = np.cos(z*13+side*1.3*bass)
    slots = (rune>.76-.18*bass) & pair
    impact = (np.abs(z-1+v["clap"]*2.5)<.26) & ~pair
    rgb[j] = (slots[:,None]*c["bronze"]*(.47+.53*bass)+
              impact[:,None]*c["jade"]*go)*weight
    k,bx,by,bp = v["far"]
    floor = (~bp) & (by<0) & (np.abs(bx)<.14+.36*bass) & (double | (bx*side>0))
    hollow = bp & (np.cos(by*16+3*bass)>.64) & (bx*side>0) & (by*side>0)
    rgb[k] = (floor[:,None]*c["bronze"]*.58+hollow[:,None]*c["jade"]*.47)*go*weight

    # Fire on the actual attacks. Later volleys cross and the last
    # chamber fires all four walls together, with the rear shafts delayed.
    flights = v["darts"]
    if s.drop or manual:
        if act==2:
            flights.extend([[k,way,0.] for k in (0,1) for way in (-1,1)])
        elif act>=3:
            flights.extend([[k,way,0.] for k in range(4) for way in (-1,1)])
        else:
            flights.extend([[k,side if k%2 else -side,0.] for k in range(4)])
    elif sprung:
        if e.kick:
            flights.append([1,side,0.])
        if e.snap:
            flights.append([2+(v["knock"]>0),1 if double else -1,0.])
        if note:
            bank = (v["pin"]+scene)%4 if h.pitch<.55 else 0
            flights.append([bank,-side,0.])
            if act>=2:
                flights.append([bank if act==2 else bank^1,side,0.])
        if e.beat and n%4==0 and act>=3:
            flights.extend([[k,side,0.] for k in range(4)])
    v["darts"] = [q for q in flights if q[2]<2.5][-8:]
    for q in v["darts"]:
        k,way,progress = q
        q[2] += b*f.knob["flight"]*(1.86+.73*bass+.27*double)
        j,u,front = v["banks"][k]
        lag = progress+.46-way*u-1-.25*(~front)
        hit = (lag>-.09) & (lag<.58) & (front | ((act>=2) & (k%2==double)) | (age<1.))
        steel = ((lag<.075) | (lag>.47)) & hit
        rgb[j[hit]] = c["dart"]*weight
        rgb[j[steel]] = c["ivory"]*weight*.94
