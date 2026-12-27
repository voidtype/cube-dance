"""A hotel corridor with a door missing. The trolley slows at a gap in
the burgundy wall. The riff knocks from inside it. On the return of the
bass, a cyan room opens there and inhales one amber door per kick. Next
time it opens across the hall, then both walls begin eating the corridor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "05 404", "artist": "", "bpm": 128.0, "seconds": 298}
SWATCHES = {"wall": "#990731", "lamp": "#ff962f", "brass": "#ffe599",
            "room": "#00ffed", "deep": "#00787e"}
KNOBS = {"trolley": Knob(1.,.4,2.), "vacuum": Knob(1.,.45,1.8)}
PADS = {"knock": Pad("fire","brass"), "open 404": Pad("fire","room")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Continuous corridor, measured away from the missing room in both
    # directions. Top and bottom converge on the far post. Depth rails
    # carry the reflected light of the nearest door.
    i = np.flatnonzero(z>.78)
    a,b = x[i],y[i]
    runs = []
    for side in (1,-1):
        q = a*side
        u = np.where(abs(q)>abs(b),np.where(q>0,b,np.sign(b)*(4-abs(b))),np.sign(b)*(2-q))
        runs.append(u.astype(np.float32))
    axis = np.argmin(abs(cube.xyz),axis=1)
    rails = np.flatnonzero((axis==2)&cube.rails)
    rear = np.flatnonzero((z<-.8)&cube.posts)
    return dict(score=Score(), lead=Hero("lead",256,1190), x=x, y=y, z=z,
                runs=runs, front=i, rails=rails, rear=rear, diagonal=cube.diagonals[i],
                outside=(np.maximum(abs(a),abs(b))+z[i] > 1.91),
                time=0., wheel=0., note=9., pitch=.4, snap=9., kick=9., bass=0.,
                opened=99., visits=0, eaten=0, direction=1, hit=0, start=0,
                fast=0.,  peak=.001, weight=.0, hole=0., busy=0., sounded=0., history=[])


def put(rgb,i,tone,level):
    j = np.flatnonzero(level>.012)
    if j.size:
        p,a = i[j],level[j].astype(np.float32)
        for channel in range(3):
            rgb[p,channel] += a*tone[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",256,1190), time=0., wheel=0., note=9.,snap=9.,
                 kick=9.,bass=0.,opened=99.,visits=0,eaten=0,direction=1,hit=0,
                 start=0,fast=0.,peak=.001,weight=0.,hole=0.,busy=0.,sounded=0.,history=[])
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["opened"] += dt
    v["note"] += dt
    v["kick"] += dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.27) or f.pad["knock"].pressed:
        v.update(note=0.,pitch=h.pitch,hit=v["hit"]+1)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    # No phrase markers are needed. Listen for a step up in real level
    # after a quieter passage, even if the kick never stopped.
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    if loud>.01:
        v["sounded"] += dt
    v["fast"] += (loud-v["fast"])*(1-np.exp(-dt/.78))
    v["peak"] = max(v["peak"]*np.exp(-dt/170),v["fast"])
    ratio = v["fast"]/v["peak"]
    v["weight"] += (ratio-v["weight"])*(1-np.exp(-dt/1.6))
    history = v["history"]
    if not history or v["time"]-history[-1][0]>=.18:
        history.append((v["time"],v["fast"]))
        while history[0][0]<v["time"]-10:
            history.pop(0)
    earlier = [level for when,level in history if when<v["time"]-2.]
    baseline = sum(earlier)/max(1,len(earlier))
    rise = (baseline>.001 and v["fast"]>1.37*baseline and ratio>.76)
    if s.drop or f.pad["open 404"].pressed or (v["sounded"]>21 and v["opened"]>21 and (rise or e.drop)):
        v.update(opened=0.,visits=v["visits"]+1,eaten=0,start=e.beats,kick=0.)
    age, visit = v["opened"], v["visits"]
    n = e.beats-v["start"]
    if e.kick and v["kick"]>.41:
        v["kick"] = 0.
        v["direction"] *= -1
        if age<16:
            v["eaten"] = min(6,v["eaten"]+1)
    k, snap, beat = v["kick"],v["snap"],v["time"]
    power = min(1.,max(0.,(v["weight"]-.35)*1.73))
    go = max(s.drive*.7,power)
    surge = min(1.,max(0.,(15-age)/4))
    v["busy"] += (go-v["busy"])*(1-np.exp(-dt/2.))
    door = max(surge, (.79 if visit else 0.)*power*float((n//16)%2==0))
    v["hole"] += (door-v["hole"])*(1-np.exp(-dt/(.075 if door>v["hole"] else .6)))
    open_ = v["hole"]
    bass = v["bass"]
    note = max(h.level*.67,np.exp(-v["note"]*2.9))
    side = (max(0,visit-1)+(n//32))%2
    i = v["front"]
    u = v["runs"][side]
    r = abs(u)
    y,x = v["y"][i],v["x"][i]
    outer = v["outside"]
    # Warm doors in the four walls. A kick removes one door, starting
    # with the nearest. Slow down at 404 and accelerate into the slot.
    belly = .21+.21*bass+.13*min(1.,beat/32)
    shift = belly+.09*np.sin(beat*np.pi/4)+.08*np.exp(-k*3.2)
    half = .156+.064*go+.042*note
    total = v["eaten"] if age<13 else max(0,v["eaten"]-int((age-13)*2))
    body = np.zeros_like(u)
    knob = np.zeros_like(u)
    for j in range(6):
        sign = 1 if (j+visit)%2 else -1
        location = (.85+1.06*(j//2)+shift)
        if j<total:
            if j+1<total or age>=13:
                continue
            location *= max(0.,1-(k*1.38*f.knob["vacuum"])**2)
        dist = abs(u-location*sign)
        body = np.maximum(body,np.clip((half-dist)*30,0,1))
        knob = np.maximum(knob,(abs(dist-.13)<.045)*outer)
    # A knock in the plaster deforms the wallpaper on both sides.
    bump = .26*note*np.sin(2.6*y+beat*.77)
    stripe = (r*2.8+bump+.36*bass)%1
    wall = (stripe<.26)*(r>belly)*(body<.03)*~v["diagonal"]
    put(rgb,i,c["wall"],wall*(.57+.34*v["busy"])*(1-.54*open_))
    put(rgb,i,c["lamp"],body*(.38+.31*go+.23*e.thump+.16*surge))
    put(rgb,i,c["brass"],knob*(.38+.3*h.level))
    # On the snare the latch jumps clear. Along the depth rails long
    # pools of lamplight fly towards the crowd, shortened by the bass.
    j = v["rails"]
    d = (1-v["z"][j])*.5
    select = (v["x"][j]*v["y"][j]>0)==bool(n//8%2)
    trail = abs(d-(.82-min(.82,snap*1.38)))
    put(rgb,j,c["brass"],(trail<.17)*max(0.,1-snap)*(.22+.56*go))
    spill = (d<.115+.28*bass)*select
    put(rgb,j,c["room"] if open_>.56 else c["wall"],spill*(.45+.39*go))
    j = v["rear"]
    sheen = abs(v["y"][j]+.18-.95*bass)
    put(rgb,j,c["deep"] if open_>.56 else c["wall"],(sheen<.14)*(.22+.52*go))
    # Kick dislodges the skirting. The brass plates either run in from
    # opposite ends, or bolt across together when the trolley turns.
    slide = max(0.,1-k*1.42)
    hit = abs((abs(x) if n//16%2 else .5+.5*x*v["direction"])-slide)
    put(rgb,i,c["lamp"],(y<-.78)*(hit<.24)*min(1.,slide*3)*(.31+.45*go))
    # A pause as the trolley reaches the missing number. One turn every
    # eight beats, two reflections in the later corridors.
    v["wheel"] += dt*f.knob["trolley"]
    theta = (v["wheel"]%8)-4
    trolley = theta-.91*np.sin(theta*np.pi/4)
    lamp = abs((u-trolley+4)%8-4)
    if (n//8)%2:
        lamp = np.minimum(lamp,abs((u+trolley+4)%8-4))
    put(rgb,i,c["brass"],(lamp<.135+.055*e.air)*(1-.76*open_))
    rgb *= s.light*(.32+.41*power+.43*surge)*(1-.18*note)
    # The impossible room. A solid cyan upright, with no threshold.
    # The swallowed windows appear upside down inside the opposite jamb.
    if open_>.04:
        width = .43+.46*open_+.18*bass
        portal = r<width
        if visit>=3:
            portal |= (4-r < width*.77)
        put(rgb,i,c["room"],portal*open_*(.73+.26*e.thump))
        stream = (r>=width)*(r<width+.47+.55*surge)
        slat = ((r*2.31+beat*1.4+e.thump*.26)%1<.43)
        put(rgb,i,c["deep"],stream*slat*open_*1.1)
        echo = abs(4-r-.83*slide)
        put(rgb,i,c["room"],(echo<.27)*open_*(.48+.48*bass))
        if surge:
            j = v["rails"]
            slits = ((d*3.4-k*1.6)%1<.4)
            put(rgb,j,c["room"],slits*.65*surge)
    # Each pitched hit makes a fresh pair of knocks at its own height.
    at = .95*(v["pitch"]-.5)*(-1 if v["hit"]%2 else 1)
    knock = abs(abs(u-at)-min(1.2,.12+v["note"]*1.3))
    put(rgb,i,c["brass"],(knock<.148)*np.exp(-v["note"]*1.97)*1.04*s.hero_light)
    rgb *= min(1.,f.energy*3.75)
    # A night porter leaves his lamp on even in the quiet lead-in.
    if f.energy<.12:
        put(rgb,i,c["lamp"],(lamp<.166)*(.58-f.energy*4))
