"""St Elmo's fire aboard the Pineapple Jam. Each plucked note combs a violet
brush out of the front rigging, higher notes further up the shroud. The kick
heels the ship and the snare tears spray off a rolling indigo sea. The brushes
shrink to pinheads before one gold fork splits a mast and skips across the
water. Next time the current climbs the opposite mast back into the sky."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Pineapple Jam (Original Mix) - TR417", "artist": "Kraak & Smaak", "bpm": 121.0, "seconds": 343}
SWATCHES = {"brine": "#1835fa", "fire": "#852bff", "tip": "#d6cbff",
            "strike": "#ffac03", "heart": "#fff3a3"}
KNOBS = {"swell": Knob(1., .35, 1.5), "bristles": Knob(1., .45, 1.6)}
PADS = {"fork": Pad("fire", "strike"), "gale": Pad("hold", "fire")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Distances along each of the three ropes secured at a masthead.
    arm = np.maximum(1-abs(x), 1-abs(z))
    deck = np.flatnonzero((y < -.73) & ~cube.posts)
    crown = np.flatnonzero((y > .73) & ~cube.posts)
    mast = np.flatnonzero(cube.posts)
    side = np.sign(x)
    return dict(score=Score(), hero=Hero("lead", 415, 870), x=x, y=y, z=z, side=side,
                deck=deck, mast=mast, crown=crown, arm=arm, lane=g.lane.astype(np.float32),
                wave=2.9*x[deck]+1.8*z[deck], grain=g.grain,
                rod=(x[mast]*side[mast] > .91).astype(int) + 2*(abs(z[mast]) > .91),
                clock=0., roll=0., start=0, heel=1, note=9., pitch=.5, hand=-1,
                slap=9., kick=9., bolt=99., struck=1, return_up=False)


def tint(rgb, i, tone, level):
    j = np.flatnonzero(level > .008)
    rgb[i[j]] += tone * level[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 415, 870), start=0, note=9., slap=9., kick=9., bolt=99.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    b, e = f.dt/s.span, s.ear
    for name in ("kick", "slap", "note", "bolt"):
        v[name] += b
    if e.kick or s.drop:
        v["kick"], v["heel"] = 0., -v["heel"]
    if e.snap:
        v["slap"] = 0.
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .22 and v["note"] > .24):
        v.update(note=0., pitch=h.pitch, hand=-v["hand"])
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    swap, point = n//8 % 2, n//16 % 2
    if s.drop or f.pad["fork"].pressed or (s.storm > .72 and e.snap and v["bolt"] > 7 and n%8 < 2):
        v.update(bolt=0., struck=(-1 if s.drops%2 else 1) if s.drop else -v["struck"],
                 return_up=(s.drops%2 == 0) ^ bool(point))
    burst = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, burst, float(f.pad["gale"].held))
    bass = e.rumble
    v["clock"] += b*(.22+.55*go+.37*bass)*(-1 if f.reverse else 1)
    v["roll"] += (v["heel"]*e.thump-v["roll"])*(1-np.exp(-b/.16))
    t, roll = v["clock"], v["roll"]
    k, slap, age, struck = v["kick"], v["slap"], v["bolt"], v["struck"]
    flare = max(np.exp(-v["note"]/.42), h.level*.76)
    charge = min(1., max(0., s.togo/8))
    swell = f.knob["swell"]
    # Crests translate on the bass. At the strike a gold reflection starts
    # at the foot of the struck mast and folds back from the far gunwale.
    i = v["deck"]
    x, z = v["x"][i], v["z"][i]
    wave = np.cos(v["wave"]*(1+.41*(s.scene%3)) + t*1.7 + roll*x + .42*np.sin(3*z-t))
    crest = wave > .79 - swell*(.42*bass+.22*go)
    front = np.where(z > .6, 1., .12)
    tint(rgb, i, c["brine"], crest*front*(.32+.55*go+.14*bass))
    spray = (abs(wave-.6+slap) < .34)*(v["grain"][i] > .32)
    tint(rgb, i, c["tip"], spray*front*max(0., 1-slap*1.45)*(.21+.72*go))
    if age < 6:
        r = 2-x*struck-z
        skip = abs(r - abs((2.8*max(0., age-.4)+4)%8-4))
        tint(rgb, i, c["strike"], (skip < .44+.22*bass)*front*min(1.,(6-age)*.5))
    # Each sharp sound pulls the comb along the yard, offbeat hats
    # illuminate only the loose ends of its split filaments.
    i = v["crown"]
    x, z, lane = v["x"][i], v["z"][i], v["lane"][i]
    reach = (.28 + .32*go + .19*burst + .12*np.sin(3*t+x*4))*charge
    reach *= f.knob["bristles"]
    edge = reach*(.59+.63*lane) - v["arm"][i]
    near = np.where(z > .6, 1., .14 if point else .08)
    teeth = (np.sin(26*edge+lane*8+4*t) > -.20) | (edge > .52)
    tint(rgb,i,c["fire"], (edge > 0)*teeth*near*(.45+.46*go))
    hat = max(0., 1-abs(f.audio.beat-.51)*5)*min(1., 3*e.air)
    tint(rgb,i,c["tip"], (abs(edge) < .062)*near*(.28+.6*hat))
    cut = abs(x*v["heel"]+ .78 - min(2., 2.8*slap)) < .32
    tint(rgb,i,c["tip"], cut*(z > .72)*max(0.,1-slap)*(.38+.62*go))
    # The kick hoists the waterline, alternating port and starboard.
    i = v["mast"]
    x, y, z = v["x"][i], v["y"][i], v["z"][i]
    front = np.where(z > 0, 1., .11)
    rope = v["lane"][i]
    water = -1+swell*(.14+.31*bass+.43*np.exp(-k/.41)+.34*x*roll+.08*np.sin(t*3+z))
    tint(rgb,i,c["brine"], (y < water)*front*(.25+.67*go))
    tint(rgb,i,c["fire"], (abs(y-water) < .10+.08*e.thump)*front*(.33+.65*go))
    down = 1-y
    flame = (.36+.38*go+.26*burst+.21*x*np.sin(2*t))*(.47+.73*rope)*charge
    tint(rgb,i,c["fire"], (down < flame)*front*(.51+.42*go))
    if age < 3.6:
        # Four strips on the truss. The current changes conductors at
        # staggered heights, with a wider afterglow at each kink.
        up = v["return_up"] & (x*struck < 0)
        path = np.where(up, 3+y, down)
        hit = ((x*struck > 0) | up) & (z > 0)
        stroke = hit*(path < .52+3.6*age)
        bend = np.floor(path*4.7+.26*np.sin(path*17)).astype(int)
        core = v["rod"] == (bend*3+bend//3)%4
        heat = min(1., (3.6-age)*1.2)*(.6+.25*e.thump+.15*np.cos(11*path-8*age))
        rgb[i[stroke]] *= .04
        tint(rgb,i,c["strike"], stroke*heat*np.where(core | (np.sin(path*30)>.56),1.25,.49))
        tint(rgb,i,c["heart"], stroke*core*min(1.,3.6-age))
    rgb *= s.light*(.28+.72*charge)*(1-.23*flare)
    # Notes tug a white-violet tassel from the corner down a front shroud.
    hand = v["hand"]*(-1 if swap else 1)
    centre = .12+.64*v["pitch"]-.16*min(1.,v["note"])
    head = abs(y-centre-.17*(rope-.5)*np.sin(6*t+rope*5))
    show = (z>0) & ((x*hand > 0) | (burst > 0))
    if age < 3.6:
        show = (z>0) & (x*struck < 0)
        if v["return_up"]:
            show &= (path > .52+3.6*age)
    tint(rgb,i,c["fire"], show*(head < .25+.13*flare)*(.5+.48*flare)*s.hero_light)
    tint(rgb,i,c["tip"], show*(head < .09+.1*flare)*(.36+.82*flare)*s.hero_light)
    rgb *= min(1., .17+3*f.energy)
