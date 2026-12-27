"""Reckless Ardor. A magenta tail light dives from one switchback into
the next. Each pluck gives it another shove, each snare leaves a skid
burning at the last bend. The quiet stretch is a long coast. At the drop
the car misses its turn and runs up the escape ramp in a fan of gravel.
It rolls back down. Later it takes the other ramp, then both at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Reckless Ardor", "artist": "EDX", "bpm": 121.0, "seconds": 366}
SWATCHES = {"tail": "#ff008a", "rubber": "#820045", "gravel": "#ff930a", "hot": "#ffe0ec"}
KNOBS = {"throttle": Knob(1., .4, 1.65), "gravel": Knob(1., .4, 1.65)}
PADS = {"runaway": Pad("fire", "gravel"), "handbrake": Pad("hold", "tail")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Distance in edges from the middle of the front sill via either ramp.
    # Carry through the corners without changing velocity on the diagonal lacing.
    r = np.maximum(abs(x),abs(y))
    u = np.where(abs(x)>abs(y), 1+y/(2*r), np.where(y>0,2-abs(x)/(2*r),abs(x)/(2*r)))
    side = np.sign(x)
    road = (cube.rails & (abs(z)<abs(x)))
    i = np.flatnonzero(~road)
    j = np.flatnonzero(road)
    # Gravel follows two ballistic arcs per strip. Grains in a strip share
    # a velocity but land separately.
    return dict(score=Score(), hero=Hero("lead",315,725), face=i, link=j,
                path=(u*side)[i], up=u[i], side=side[i], rear=z[i]<0,
                fillet=cube.diagonals[i], bar=(g.lane[i]>.48),
                grit=g.grain[i], speed=(.67+.64*g.lane[i]).astype(np.float32),
                bend=(np.rint(u-.5)+.5)[j]*side[j], depth=(1-z[j])*.5,
                dust=g.grain[j], left=side[j], top=y[j]>0,
                light=np.where(z[i]<0,.095,1.).astype(np.float32),
                arc=0., kick=9., slap=9., slip=0., burn=0., mark=.5, low=0.,
                turn=1, start=0, lap=0, jump=99., note=9., pitch=.4, rev=0., clock=0.)


def wrap(d):
    return d-4*np.rint(.25*d)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,725), arc=0., kick=9., slap=9., slip=0.,
                 burn=0., mark=.5, low=0., turn=1, start=0, lap=0, jump=99.,
                 note=9., pitch=.4, rev=0., clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["jump"] += b
    if s.drop or f.pad["runaway"].pressed:
        v.update(jump=0., lap=v["lap"]+1, start=e.beats, arc=0., slip=0., rev=0.)
        if s.drop and f.track and f.track.phrase:
            v["lap"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases)
                           if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
        v["turn"] = 1 if v["lap"]%2 else -1
    n = e.beats-v["start"]
    mirror, swap = n//8%2, n//16%2
    scene = (s.scene+v["lap"])%3
    t = v["jump"]
    run = min(1., max(0., (10-t)*.5))
    go = max(s.drive, run)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    k,a = v["kick"],v["slap"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*4)
    v["note"] += b
    if h.note or (h.on and v["note"]>.28 and abs(v["pitch"]-h.pitch)>.14):
        v.update(note=0., pitch=h.pitch, rev=v["rev"]+.10+.12*h.pitch)
    surge = v["rev"]*(1-np.exp(-b/.105))
    v["rev"] -= surge
    punch = max(np.exp(-v["note"]/.32), .6*h.level)
    # The road doubles back after two, three or four corners. The rear
    # tail swings the opposite way, with a lag that shortens on each turn.
    brake = f.pad["handbrake"].held
    pace = (.135+go*(.36+.26*low)+.27*e.thump)*f.knob["throttle"]
    if t < 8:
        # Two beats of ascent, then roll back under gravity.
        climb = t%4
        v["arc"] = (1.92*(1-(1-climb/2)**2) if climb<2 else 1.92-.48*(climb-2)**2)
        direction = v["turn"]*(-1 if t>=4 else 1)
        head = v["arc"]*direction
        if climb>=2:
            direction *= -1
    else:
        if (e.beat and n%4==0 and (scene!=0 or mirror)) or (e.snap and brake):
            v["turn"] *= -1
        direction = v["turn"]
        v["arc"] += direction*(b*pace+surge)*(.12 if brake else 1.)
        head = v["arc"]
    if e.snap or s.drop:
        v["mark"] = np.floor(head)+.5
        v["burn"] = direction
    v["slip"] += (direction*(.38+.24*low)-v["slip"])*(1-np.exp(-b/.48))
    # The bass bends the guard rails into a pair of broken curves. The
    # kick sends chevrons downhill, the snare scorches one entire hairpin.
    p, u, side = v["path"], v["up"], v["side"]
    rear = v["rear"]
    depth = v["light"]
    ahead = wrap(head-p)*direction
    skid = wrap(p-v["mark"])*v["burn"]
    weight = np.clip(1-a*.86,0,1)
    scorch = (abs(skid-.15*a)<.085+.26*weight)*weight*go
    strip = u*(2.5 if swap else 3.5)+side*v["slip"]+.53*v["bar"]
    rail = (abs(strip-np.rint(strip))<.038+.11*low)*go*((side*direction<0) | v["bar"])
    wave = u if not mirror else 2-u
    kick = (abs(wave-1.78+2.25*k)<.14)*go
    go_easy = 1-.76*run
    ink = go_easy*depth*(.85*rail+.62*scorch)
    pink = go_easy*depth*(.8*kick+.72*scorch)
    amber = depth*hat*v["fillet"]*.68
    # The reversing lamp and its reflection bend in opposite directions.
    # From the third miss on, two simultaneous climbs split at the sill.
    behind = np.where(rear, wrap(-head-p+v["slip"])*(-direction), ahead)
    if v["lap"]>=3 and t<8:
        behind = (v["arc"]-u)*(1 if t%4<2 else -1)
    length = .42+.29*go+.22*low+.15*punch
    tail = np.clip(1-behind/length,0,1)*(behind>0)
    hot = abs(behind)<.071+.075*punch
    tail *= depth
    pink += tail*(1-.37*run)
    ink += tail*.75
    ice = hot*(.55+.79*punch)*depth
    if run:
        # Gravel climbs faster than the car, hangs, then rains down. A
        # second impact on the far slope reverses the fan after four beats.
        age = (t%4)*.25
        ridge = 4*age*(1-age)
        grit = v["grit"]
        reach = (.85+1.11*ridge)*v["speed"]+.44*(grit-.5)
        spray = np.clip((reach-u)*6,0,1)*(grit<.54*f.knob["gravel"])
        slope = 1 if head>=0 else -1
        lit = np.where((side==slope) | (v["lap"]>=3),1.,.065)
        # A kick throws a lower fan back across the other slope.
        splash = (abs(u-1.32*k)<.32)*(grit<.68)*(side!=slope)
        amber += run*(1.3*spray*lit+splash)*depth
        amber += run*rear*spray*.31*lit
        ice += run*(abs(reach-u)<.075)*depth*.78*lit
        pink += run*(abs(behind-.25)<.15)*depth
    # One white centre on the leading edge. Keep the road dark around it.
    dim = (.27+.73*min(1.,max(0.,s.togo/8)))*s.light
    shade = (1-.91*hot)*dim*(.62+.38*max(go, min(1.,f.energy)))
    road = np.empty((len(u),3),np.float32)
    for j in range(3):
        road[:,j] = (ink*c["rubber"][j]+pink*c["tail"][j]+amber*c["gravel"][j])*shade+ice*s.hero_light*c["hot"][j]
    rgb[v["face"]] = road
    # See the departing car down the side ravines. On a clap a scar
    # travels out from the last turn, scattering into loose stones.
    d, turn = v["depth"], v["bend"]
    distance = abs(wrap(turn-head))
    rut = (abs(d-.92*a)<.18) & (v["top"]==bool(swap))
    bend = (distance < .20+.38*low) & (d < .18+.56*low)
    line = (np.abs(d*4+v["slip"]-np.rint(d*4+v["slip"]))<.11)
    embers = (rut*.84+bend*.56+line*hat*.74)*go*go_easy
    rock = (v["dust"]<.47*f.knob["gravel"])*run*(.28+.72*(v["left"]*head>0))
    rgb[v["link"]] = (embers[:,None]*c["tail"]+rock[:,None]*c["gravel"])*dim
    rgb *= .18+.82*min(1.,f.energy*3.4)
