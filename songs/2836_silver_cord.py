"""Astral Projection. A slate sleeper lies across the bottom, head at the left.
Its violet double peels up first by the heels, tethered by one filament. Each
growl sends a white knot up the cord. A snare knocks a second image loose.
The drop tears the double out through a roof joint, pays the cord out and
hauls it back. Next time both ends escape and the two images trade places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Astral Projection", "artist": "Phace", "bpm": 172.0, "seconds": 357}
SWATCHES = {"slate": "#466da5", "soul": "#922bff", "ghost": "#cca0ff", "cord": "#edfaff"}
KNOBS = {"lift": Knob(1., .45, 1.5), "echo": Knob(1., .35, 1.65)}
PADS = {"escape": Pad("fire", "ghost"), "tug": Pad("hold", "cord")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    # Unfold the front and rear squares from floor centre to ceiling centre.
    # One unit across the floor, two up a post, one back over the crown.
    u = np.where(a.post, 2+y, np.where(y>0, 4-abs(x), abs(x))).astype('f')
    depth = cube.rails & (abs(z)<abs(x))
    face = ~depth
    front = (z>0) & face
    outside = (abs(x)> .968) & (z>.968)
    string = front & (outside | ((abs(y)>.968) & (z>.968)))
    return dict(hero=Hero("bass", 48, 217), score=Score(), u=u, x=x, y=y, z=z,
                side=np.sign(x), depth=depth, face=face, front=front, string=string,
                rim=(abs(x)>.968) & (z<-.968), joint=a.corner, diag=cube.diagonals, t=0., k=8., snap=9., flight=30., note=9.,
                height=.25, turn=1, launch=1, low=0., start=0, pitch=.4, ordinal=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,217), k=8., snap=9., flight=30., note=9.,
                 t=0., height=.25, low=0., start=0, ordinal=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.28):
        v.update(turn=-v["turn"], note=0., pitch=h.pitch)
    v["flight"] += b
    if s.drop or f.pad["escape"].pressed:
        v["ordinal"] = s.drops
        if f.track and f.track.phrase:
            v["ordinal"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(flight=0., start=e.beats, launch=1 if v["ordinal"]%2 else -1, note=0.)
    t, k, slap, age = v["t"], v["k"], v["snap"], v["flight"]
    n = e.beats-v["start"]
    act = (s.scene+s.drops) % 4
    pair = v['ordinal'] in (2,4)
    burst = min(1.,max(0.,(10-age)*.5))
    drive = max(s.drive,burst)
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    x, y, z, u, side = (v[q] for q in ("x","y","z","u","side"))
    front, face = v["front"], v["face"]
    flank = np.where(front,1.,0.).astype('f')
    flank[v["rim"] & face & ~v["joint"]] = .32*drive
    flank[v["joint"] & ~v["diag"]] *= .14
    def paint(name, amount):
        j = np.flatnonzero(amount>.015)
        rgb[j] += c[name]*amount[j,None]

    # A head, narrow neck and long spine with two bent legs. The low drum
    # knocks the outline apart from the centre, leaving a hollow in its wake.
    shrink = min(1.,max(0.,(age-4)/2)) if age<8 else 1.
    size = .15+.89*shrink
    limb = (u<size) & ((u<.53*size) | (u>.63*size))
    paint("slate",limb*flank*(.46+.33*low))
    heel = v["depth"] & (y<0)
    paint("slate", heel*(abs(z)<.28+.19*low)*(.32+.4*low)*shrink)
    if k<1.25:
        kick = u-1.92*k
        paint("slate",(abs(kick)<.34)*flank*drive*1.35)
        paint("ghost",(abs(kick)<.108)*front*drive)
        paint("soul",heel*(abs(z-1+1.85*k)<.27)*drive)

    # Each phrase lifts it one joint higher. The two ends rock out of phase.
    target = .74+.42*min(4,s.opened//16)+.62*e.lift
    if s.calm>5:
        target = .84+1.94*e.lift
    elif s.drops:
        target = (1.55,2.44,1.92,2.18)[act]+.36*(n//8%2)
    v["height"] += (target-v["height"])*(1-np.exp(-b/3))
    lean = (.32+.38*drive)*np.cos(t*np.pi/(4 if drive>.5 else 12))
    if n//16%2:
        lean *= -1
    if t<12:
        lean = .56
    centre = min(2.94,v["height"]*f.knob["lift"])+.24*low
    lift = np.clip(centre + side*lean + .22*np.sin(t*.93+z),.58,3.49)
    # The very first joint to break free is the front one. The return
    # accelerates like elastic and overshoots the body by half a beat.
    out = (side==v["launch"]) | pair
    if age<8:
        flight = min(1.,.32+age*1.8) if age<4 else max(0.,1-((age-4)/2.1)**2)
        land = min(1.,max(0.,(age-6.1)/1.9))
        lift = lift*land + (1-land)*(.58+flight*np.where(out,2.85,1.5))
    if f.pad["tug"].held:
        lift = .82+.25*side
    gap = u-lift
    width = (.21+.21*low+.11*burst)*np.where(side<0,1.17,.86)
    body = (abs(gap)<width)
    paint("soul",body*flank*(.61+.36*low))
    paint("ghost",(abs(gap)<.13+.07*h.level)*flank*(.35+.33*h.level))
    # Mirror image cuts across it on the second escape. Each snare
    # throws a thinner displaced image past the original.
    if pair or (s.drops and act==3):
        paint("soul",(abs(4-u-lift)<.21)*flank*drive*.76)
    if slap<1.3:
        shift = (.32+slap*1.32)*f.knob["echo"]
        d = gap - shift*(1 if n//8%2 else -1)
        paint("ghost",(abs(d)<.23)*flank*drive*(1-slap/1.3))
        paint("ghost",v["depth"]*(y>0)*(abs(z-1+1.9*slap)<.34)*drive*.86)

    # Passing through the roof tears open the lacing. Fragments come back
    # along the depth beams, with a dark centre between two violet fronts.
    if age<10:
        roof = (y>.72) & (out | (age>2))
        travel = abs(1-z-((age*.77)%2.4))
        paint("soul",roof*(v["diag"] | (v["depth"] & (travel<.51)))*burst)
        paint("ghost",roof*(travel<.16)*v["depth"]*burst)
        paint("soul",(u>3.34)*front*burst*.86)
    elif s.drive>.45:
        paint("soul",v["depth"]*(y>0)*(abs(z-.55*np.sin(t*1.6*side))<.15+.16*low)*drive*.68)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.19*h.shine)

    # One strand stays drawn tight. New bass attacks swap shoulders.
    tether = (side==v["turn"]) if age>=8 else out
    line = v["string"] & tether & (gap<0)
    paint("cord",line*(.44+.48*h.level+.23*burst)*s.hero_light)
    knot = u-lift*min(1.,v["note"]*1.76)
    paint("cord",(abs(knot)<.13+.1*v["pitch"])*tether*front*
          max(h.level,np.exp(-v["note"]/.62),burst)*1.25*s.hero_light)
    rgb *= .78*min(1.,.22+3.8*f.energy)
    np.minimum(rgb,.80,out=rgb)
