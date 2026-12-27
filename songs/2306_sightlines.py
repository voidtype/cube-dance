"""American Cemetery seen from a passing car. Uneven ranks of limestone
crosses slide over clipped grass. A lead note picks a single enormous cross
out of the field. The car slows and the ranks straighten in the break.
On the downbeat every aisle opens to the back and the sun shoots a red ray
along it. The next sunset runs backwards, then the rays fork in two."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "American Cemetery", "artist": "FEED ME", "bpm": 132.0, "seconds": 216}
SWATCHES = {"grass": "#008044", "stone": "#e8ffe4", "shade": "#319974",
            "sun": "#ff1908", "rim": "#ffac71"}
KNOBS = {"parallax": Knob(1., 0., 1.7), "spacing": Knob(1., .70, 1.5)}
PADS = {"align": Pad("hold", "stone"), "sunset": Pad("fire", "sun")}


def setup(cube):
    g = Place(cube)
    p = (cube.xyz/1.30).astype(np.float32)
    x,y,z = p.T
    # The outer bar of each truss is the upright of the cross. Transverse
    # strokes span all four bars. Each strip has its own parallax error.
    along = np.abs(p).argmin(axis=1)
    u = p[np.arange(cube.n), along]
    outer = (abs(p)> .965).sum(axis=1)>=2
    i = np.flatnonzero(~cube.corners)
    j = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead", 355, 1010), score=Score(),
                edge=i, corner=j, u=u[i], axis=along[i], outer=outer[i],
                x=x[i], y=y[i], z=z[i], skew=(g.lane[i]-.5).astype(np.float32),
                front=np.where(z[i]>.72, 1., np.where(z[i]<-.7, .135, .49)).astype(np.float32),
                even=((x[j]>0)^(y[j]>0)), near=z[j]>0, cross=cube.diagonals[j],
                roots=g.near[j], corner_id=g.near[i], distance=g.arm[i],
                offset=0., travel=0., slide=0., lean=0., tick=0., start=0, era=0,
                kick=8., clap=8., low=0., west=1, note=9., pitch=.5, mark=3,
                hot=np.zeros(8,np.float32), ray=99.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",355,1010), offset=0., travel=0., slide=0., lean=0.,
                 tick=0., start=0, era=0, kick=8., clap=8., low=0., note=9., ray=99.)
        v["hot"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, era=s.drops, travel=0., offset=0., slide=0.)
        if f.track and f.track.phrase:
            v["era"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases)
                           if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    n, era = e.beats-v["start"], v["era"]
    flip, mirror = n//8%2, n//16%2
    scene = (s.scene+era)%3
    v["tick"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    k,a,low = v["kick"], v["clap"], v["low"]
    if e.snap:
        v["west"] *= -1
    if e.kick:
        v["offset"] += (.50 if mirror else .33)*(-1 if flip else 1)
    v["slide"] += (v["offset"]-v["slide"])*(1-np.exp(-b/.12))
    v["ray"] = 0. if s.drop or f.pad["sunset"].pressed else v["ray"]+b
    fire = max(0., min(1., (10-v["ray"])*.5))
    go = max(s.drive, fire)
    close = min(1., max(0., s.togo/8))
    phase = f.audio.beat if getattr(f.audio, "beat_confidence",0.)>.4 else k%1
    hat = max(0., 1-5*abs(phase-.5))*min(1., e.air*3.)
    # The view locks for one downbeat every two bars. A snare throws
    # near and far strips in opposite directions between alignments.
    view = np.sin(np.pi*(n%8+phase)/8)**2
    scatter = view*(1-e.lift)*(1-fire)*f.knob["parallax"]
    if f.pad["align"].held:
        scatter = 0.
    v["lean"] += (v["west"]-v["lean"])*(1-np.exp(-b/.16))
    v["travel"] += b*(.055+.22*go+.19*low)*(-1 if era==2 else 1)
    # Each sounded pitch promotes one corner to the foreground. Alternate
    # repeated pitches between left and right and let the last one recede.
    v["hot"] *= np.exp(-b/.47)
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["note"]>.28):
        v["pitch"], v["note"] = h.pitch, 0.
        v["mark"] = (v["mark"]^4)&5 | (2 if h.pitch>.42 else 0)
        v["hot"][v["mark"]] = 1.
    if h.on:
        v["hot"][v["mark"]] = max(v["hot"][v["mark"]], .78*h.level)
    if s.drop:
        v["hot"][[1,5] if era!=2 else [3,7]] = 1.

    i, x, y, z = v["edge"], v["x"], v["y"], v["z"]
    post = v["axis"]==1
    deep = v["axis"]==2
    depth = v["front"]
    # Rows close together at the far side. The drop removes foreshortening
    # as well as the strip offsets so you can see down the entire aisle.
    u = v["u"]
    skew = v["skew"]*1.15 + .6*z + v["lean"]*(x if scene!=1 else y)
    if mirror:
        u = abs(u)
    rank = (3.5 if scene==0 else 4.5 if scene==1 else 4.)/f.knob["spacing"]
    place = u*rank + scatter*skew + v["travel"] + v["slide"]*(1-fire)
    row = np.rint(place).astype(np.float32)
    place -= row
    # Broken green terraces under each rank. The bass lengthens the lawn,
    # while the kick lifts a precise strip of cut turf at the foot.
    foot = (place<-.20) & (place>-.27-.115*low)
    grass = foot*(.27+.56*go+.23*low)*depth
    kick = (abs(place+.25)<.09)*max(0.,1-2*k)*go*(y<0)
    cut = ((abs(place)<.053+.019*fire) | ((abs(place-.04)<.202) & v["outer"]))
    stone = cut*depth*(.34+.38*go+.21*fire+.15*hat)
    stone *= np.where(post | (y<0) | deep | bool(flip), 1., .42)
    # In the lull the far ranks vanish and alternate rows disappear.
    row = row.astype(np.int32)
    visible = ((row & 1)==flip) | (go>.46) | (abs(x)>.8)
    stone *= visible
    grass *= visible
    # The snare knocks down a rank, a whole diagonal at a time.
    strike = abs(v["distance"]-1.8*a)<.125
    stone += strike*(x*v["west"]*y>0)*go*depth*.81
    edge = np.empty((len(i),3),np.float32)
    for ch in range(3):
        edge[:,ch] = stone*c["stone"][ch]+grass*c["grass"][ch]+kick*depth*c["shade"][ch]
    # Low sun through the avenues. A split red disc on the front posts,
    # and shafts of red interrupted by long black shadows on the ground.
    if fire or (s.drops and s.storm>.60):
        t = v["ray"]
        across = (t%4)/4
        sun = -.55+.25*np.cos(np.pi*t/4)+.12*low
        if era == 2:
            sun = -.67+.96*across
        if era >= 3:
            sun = sun+.33*np.sign(x)*np.sin(t*np.pi/2)
        d = abs(y-sun)
        red = (d<.18+.14*low) & post
        ray = z if era!=2 else -z
        path = (ray+1)*.5
        gap = t%2-path*1.25
        shaft = deep & (y<0) & (gap>-.12) & (gap<.63)
        shadow = (abs(x)<.74) & (abs(x)>.18) & (y<0) & ~post & ~deep
        heat = max(.54*go, fire)
        flood = (red | shaft | (shadow & (place<-.03)))*heat
        edge *= (1-.99*flood)[:,None]
        edge += flood[:,None]*c["sun"]
        edge += (((red & (d<.07)) | (shaft & (gap<.13)))*heat*.86)[:,None]*c["rim"]
    # Keep the lead legible against the ranks with a moving black border.
    hot = v["hot"][v["corner_id"]]
    hot *= np.minimum(1.,hot*3.8)
    length = .12+.52*hot
    gap = v["distance"]-length
    edge *= (1-.87*hot*(gap<.18))[:,None]
    edge *= s.light*(.24+.76*close)
    edge += (hot*(gap<0)*s.hero_light)[:,None]*c["stone"]
    rgb[i] = edge
    j = v["corner"]
    selected = v["even"]==bool(flip)
    cold = (selected*.23+.62*hat)*v["cross"]*(.24+.76*go)
    cold *= np.where(v["near"],1.,.1)
    star = v["hot"][v["roots"]]
    glow = (~v["cross"])*fire*v["near"]*(v["roots"] < 6)*((v["roots"] & 2)==0)*.9
    rgb[j] = (glow[:,None]*c["sun"]+cold[:,None]*c["stone"])*s.light*close
    rgb[j] += (star*v["cross"]*1.3*s.hero_light)[:,None]*c["stone"]
    rgb *= .17+.83*min(1., 3.2*f.energy)
