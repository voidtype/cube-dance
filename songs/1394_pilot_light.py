"""Four rings of gas in the dark. Bass opens the valves, the kick blows tall
blue flames out of the jets and the snare fans them across the extractor.
The horn strikes a white match with a long orange tail. In a lull a burner
goes out and violet fumes climb the front posts. The match takes the whole
cloud at the drop. A second ignition rolls down again from the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Propane Nightmares", "artist": "Pendulum", "bpm": 173.98, "seconds": 313}
SWATCHES = {"gas": "#8826ff", "ring": "#0931ff", "flame": "#009bff",
            "jet": "#52eaff", "sulphur": "#ff4904", "match": "#fff092"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Each ring is the foot of a column plus the teeth spreading out
    # along both neighbouring rails. The front two have the longest jets.
    base = np.flatnonzero((y < -.73) & (cube.rails | ((z > .92) & g.corner)))
    r = np.hypot(1-abs(x[base]),1-abs(z[base]))
    teeth = np.cos(49*r+g.lane[base]*1.4)
    post = np.flatnonzero(g.post)
    roof = np.flatnonzero(cube.rails & (y > 0) & (z > -.78))
    line = np.flatnonzero((z > .9) & cube.rails)
    return dict(hero=Hero("lead", 430, 1190), score=Score(),
                base=base, r=r, teeth=teeth, side=g.quarter[base], front=z[base] > 0,
                post=post, up=.5+.65*y[post], lane=g.lane[post].astype('f'),
                valves=g.quarter[post], back=z[post]<0, east=x[post]>0,
                roof=roof, spread=1.0-np.minimum(abs(z[roof]),abs(x[roof]))*1.3,
                bank=x[roof]>0, vent=z[roof]>.75,
                line=line, pos=1.3*x[line], top=y[line]>0,
                spark=g.corner & (z>.96) & (y>0), right=x>0, mesh=cube.diagonals,
                k=9., sn=9., spark_age=9., pitch=.5, notes=0, t=0., flow=0.,
                pressure=0., start=0, last=0, arm=0)


def fill(rgb, ids, amount, tint):
    lit = np.flatnonzero(amount > .007)
    if lit.size:
        rgb[ids[lit]] += tint*amount[lit,None]


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(k=9., sn=9., spark_age=9., pitch=.5, notes=0, t=0., flow=0.,
                 pressure=0., start=0, last=0, arm=0)
    if s.drop:
        d["start"] = e.beats
    d["k"] = 0. if e.kick or s.drop else d["k"]+db
    d["sn"] = 0. if e.snap else d["sn"]+db
    d["spark_age"] += db
    if h.note or s.drop:
        d["spark_age"] = 0.
        d["pitch"] = h.pitch
        d["notes"] += 1
    d["t"] += db
    d["pressure"] += (min(1.,e.rumble)-d["pressure"])*(1-np.exp(-8*db))
    bass, t = d["pressure"], d["t"]
    n = e.beats-d["start"]
    flip, pair = n//8%2, n//16%2
    mode = (s.scene+2*(s.drops>1))%4
    if e.kick:
        d["arm"] ^= 1
    if e.snap:
        d["last"] ^= 1
    impact = np.clip((11-s.since)/3,0,1)
    hot = max(s.drive,impact)
    primed = 1. if s.drops else np.clip((t-16)/32,0,1)
    fuel = max(.16, min(1., f.energy*3))
    d["flow"] += db*(.68+hot+1.13*bass)
    flow = d["flow"]
    # Alternate high and low flames. The jets gutter orange at their tips
    # when the pressure falls, one valve shutting altogether in a break.
    valves = .32+.26*np.cos(t*.47+np.array([0.,1.8,4.6,3.1]))
    valves += .31*bass + .13*hot
    valves[(n//8)%2] += .22
    if s.calm > 4:
        valves[flip] = 0.
    v, r = valves[d["side"]], d["r"]
    radius = (.35+.54*v+.12*impact)*np.where(d["front"],1.,.73)
    pilot = (d["teeth"] > .07-.36*bass) & (v > .01) & (r < radius)
    fill(rgb,d["base"],pilot*(.53+.54*v),c["ring"])
    fill(rgb,d["base"],pilot*(d["teeth"]>.77)*(.42+.48*e.thump),c["jet"])
    rim = (r > radius-.09) & (r < radius+.05) & (v > .01)
    fill(rgb,d["base"],rim*np.maximum(0.,.86-v+.37*np.sin(flow*3+9*r)),c["sulphur"])
    # Stagger neighbouring rows of flame. The low end controls the height
    # of the blue cone while the kick tears off a separate collar of fire.
    posts, y, lane = d["post"], d["up"], d["lane"]
    core = valves[d["valves"]]
    front = ~d["back"]
    lean = .5+.5*np.sin(lane*13.1+flow*2.7-5*y)
    length = (.12+.39*bass+.20*h.level+.20*impact)*core*(.61+.71*lean)
    length *= np.where(front,1.,.55)*(.64+.36*primed)
    flame = np.clip((length-y)*21,0,1)
    fill(rgb,posts,flame*(.58+.39*hot),c["ring"])
    fill(rgb,posts,flame*lean*(.5+.45*e.air),c["flame"])
    hiss = np.sin(y*11-2.3*flow+lane*9)
    gas = np.clip((hiss-.29)*2,0,1)*front*(y > length)
    fill(rgb,posts,gas*(.50+.29*e.lift)*(1.-.54*hot),c["gas"])
    # After the initial blast, the fire runs along the hood and drops
    # burning gas back into the jets. Each eight bars changes the draught.
    if hot > .36 and s.since > 8 and primed > .3:
        windward = (d["east"] == bool(flip))
        if mode == 0:
            lip = 1.-length*.72
        elif mode == 1:
            lip = .62+.28*np.sin(flow*1.6+lane*3.1+d["east"]*3.14)
        elif mode == 2:
            lip = .95-(flow*.31+.18*lane+.48*d["back"])%1
        else:
            lip = np.where(windward,length+.16,1.-length)
        curl = np.clip((.125+.055*bass-abs(y-lip))*12,0,1)*(windward | (front & (primed > .8)))
        fill(rgb,posts,curl*(.52+.36*e.crack)*hot,c["gas"])
        fill(rgb,posts,curl*(abs(y-lip)<.049)*hot,c["flame"])
    if d["k"] < 1.4:
        valve = (d["east"] == bool(d["arm"] ^ flip))
        speed = 1.27 if mode in (0,2) else 1.65
        head = speed*d["k"]-.15*d["back"]-.16*lane+.09
        surge = np.clip((head-y)*14,0,1)*np.clip(1.-(head-y)/.39,0,1)
        fill(rgb,posts,surge*(.28+.78*hot)*(valve | front),c["jet"])
        fill(rgb,posts,(abs(y-head)<.047)*valve*hot,c["sulphur"])
    # The snare sends a backdraft under the hood. A closed hat picks
    # the steel grille out in blue on the opposite side.
    if d["sn"] < 1.15 and (primed > 0. or e.air > .36):
        u = d["spread"] if not pair else 1.-d["spread"]
        head = 1.38*d["sn"]-.17*(d["bank"]==bool(d["last"]))
        fan = np.clip((.33-abs(u-head))*9,0,1)*(d["vent"] | (d["bank"]==bool(flip)))
        fill(rgb,d["roof"],fan*(.37+.7*hot),c["flame"])
        fill(rgb,d["roof"],fan*(abs(u-head)<.08)*hot,c["jet"])
    hood = d["spark"] & (d["right"] == bool(d["last"]))
    rgb[hood & d["mesh"]] += c["flame"]*min(1.,e.air*1.6)*(.32+.68*hot)
    rgb[hood & ~d["mesh"]] += c["ring"]*e.crack*hot
    # Ignition. A contiguous blue front with a hot lip runs up the
    # columns. On the second drop the blast folds back over itself.
    if impact:
        age = s.since
        if s.drops == 1:
            wave = (age%4)*.56
        else:
            wave = (1-abs(1-(age%4)*.5))*1.54
            if age > 2:
                wave = np.where(d["east"], wave, 1.54-wave)
        front_edge = wave+.22-.17*d["back"]-.11*lane
        gap = front_edge-y
        sheet = np.clip(gap*19,0,1)*np.clip((.63-gap)*5,0,1)
        fill(rgb,posts,sheet*impact,c["flame"])
        fill(rgb,posts,(abs(gap)<.066)*impact,c["sulphur"])
        fill(rgb,d["roof"],(d["spread"] < .35+.32*bass)*impact,c["ring"])
        rgb[d["spark"] & ~d["mesh"]] += c["sulphur"]*impact*min(1.,float(np.max(wave)))
    rgb *= s.light*fuel*(.31+.69*np.clip(s.togo/8,0,1))*(1-.21*h.level)
    # The lead scrapes a match along the front rail. Its glowing head
    # catches on the pitch, with a short torn tail on the rail opposite.
    a = d["spark_age"]
    direction = 1-2*((d["notes"]+flip)%2)
    tip = -.96+min(1.,a*2.7)*(.65+1.24*d["pitch"])
    gap = tip-direction*d["pos"]
    lit = d["top"] == bool((d["notes"]//2+pair)%2 or s.since < 2)
    fire = max(np.exp(-a*2.4), h.level)
    ember = np.clip((.62-gap)*2.1,0,1)*np.clip((gap+.1)*16,0,1)
    shine = fire*s.hero_light*fuel
    fill(rgb,d["line"],ember*shine*(lit | (impact>.5)),c["sulphur"])
    fill(rgb,d["line"],(abs(gap)<.15)*lit*shine*1.38,c["match"])
    fill(rgb,d["line"],(abs(gap+.12)<.08)*~lit*shine*.76,c["sulphur"])
