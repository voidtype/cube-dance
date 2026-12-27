"""Expedition. A ladder bows across an ice crack, each snare a crampon striking
another rung. The lamp peers down into a seemingly endless blue shaft.
The far bank shears off at the drop. A gold headlamp on a taut safety line
swings from wall to wall. A second climber falls from the other bank next time.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Expedition - Original Mix", "artist": "Mefjus", "bpm": 172.0, "seconds": 362}
SWATCHES = {"abyss": "#0c29ed", "ice": "#00e4df", "steel": "#7e9fca",
            "lamp": "#ffb31f", "arc": "#fff4cf"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Measured along a U around the opening. Each side is one unit long.
    crown = (y > 0) & ~g.post
    deck = (y < 0) & ~g.post
    top = np.flatnonzero(crown & (z > .53))
    lower = np.flatnonzero((deck | g.post) & (z > .42))
    rear = np.flatnonzero((z < -.72) & (g.post | (cube.rails & (y > 0))))
    a = x[top]
    edge = np.abs(a) + np.maximum(0., .78-z[top])
    u = np.sign(x[lower]) * np.where(deck[lower], .5*np.abs(x[lower]), .5+g.up[lower])
    return dict(hero=Hero("bass", 48, 242), score=Score(),
                top=top, x=a, rim=edge, outside=y[top]>.88, rung=np.rint(4*a)/4,
                lower=lower, path=u, post=g.post[lower], height=g.up[lower],
                side=z[lower] < .7, lace=cube.diagonals[lower], noise=g.grain[lower],
                depth=(1-z[lower])*.5, rear=rear, far=g.up[rear]+.38*x[rear],
                step=0, here=-.75, aim=-.75, k=6., cut=6., fall=9., clock=0.,
                start=0, swing=0., bass=.0, weight=0., strike=0., skid=1., togo=99., release=99.)


def band(d, width, edge=.022):
    return np.clip((width-np.abs(d))/edge+.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(step=0, here=-.75, aim=-.75, k=6., cut=6., fall=9., start=0,
                  swing=0., weight=0., bass=0., strike=0., skid=1., togo=99., release=99.)
    # The first downbeat can precede the beat detector by one beat. Catch
    # the marked change as soon as the new phrase has audible weight.
    landed = (st["togo"] < 1 and s.togo > 90 and f.track and f.track.phrase
              and f.track.phrase.kind == "chorus" and f.energy > .12)
    st["togo"] = s.togo
    st["release"] = 0. if landed else st["release"]+dt
    early = st["release"] < 1.3 and s.since > 2
    if landed or (s.drop and st["release"] > 1.3):
        st.update(start=e.beats, swing=0., step=0, skid=(-1. if (s.drops+int(bool(landed and not s.drop)))%2 else 1.))
    count = e.beats-st["start"]
    switch = count//8%2
    flip = count//16%2
    scene = s.scene%4
    go = max(s.drive, .68*e.drive, min(1., max(0., 11-s.since)))
    st["weight"] += (go-st["weight"])*(1-np.exp(-dt/.52))
    weight = st["weight"]
    live = min(1., f.energy*3.3)
    st["clock"] += dt
    st["k"] = 0. if e.kick or landed or s.drop else st["k"]+dt
    st["cut"] = 0. if e.snap else st["cut"]+dt
    st["fall"] += dt
    st["bass"] += (h.level-st["bass"])*(1-np.exp(-dt/.18))
    bass = st["bass"]
    st["strike"] = 1. if h.note else st["strike"]*np.exp(-dt/.48)
    if e.snap:
        st["step"] = (st["step"]+1)%12
        st["aim"] = .75-.25*abs(st["step"]-6)
        if st["step"] in (3,9):
            st["fall"] = 0.
    st["here"] += (st["aim"]-st["here"])*(1-np.exp(-dt/.066))
    k, cut = st["k"], st["cut"]
    loose = max(0., min(1., 1.6*s.storm-.35)) if s.drops else 0.
    if s.calm>3 and s.since>18:
        loose *= max(0.,1-(s.calm-3)/4)
    double = s.drops >= 2 and scene != 2
    wide = max(0., min(1., (10-s.since)*.5))
    if early:
        loose = wide = weight = 1.
    anchor = st["skid"] * (1-2*flip)
    gain = live*(1. if early else s.light)*(.32+.68*min(1., max(0., s.togo)/8))*(1.+.24*wide)
    gold = live*s.hero_light

    # Aluminium across the gap. Middle rungs sit on the lower chord.
    x, rim = st["x"], st["rim"]
    sag = .28+.30*bass+.08*np.cos(st["clock"]*1.57)
    chord = st["outside"] == (abs(x)>sag)
    rung = band(x-st["rung"], .046)
    bridge = (.065+.56*rung)*(.19+.81*chord)*(rim<.96)
    boot = band(x-st["here"], .115)*(.8+.42*e.crack)
    top = c["steel"]*(bridge*(1.-loose))[:,None]
    top += c["ice"]*((rim>.90)*(rim<1.12)*(.26+.33*weight))[:,None]
    # The snare breaks the ladder in two from the centre, or from its anchor.
    if loose > .01:
        dist = abs(x) if switch else (1.-anchor*x)*.5
        fold = band(dist-.98*min(1.,cut*1.3), .17)*max(0.,1.-cut)
        rope = (dist < .32+.6*bass)*chord
        top += c["steel"]*((.43*rope+.28*rung*~chord)*loose)[:,None]
        top += c["arc"]*(fold*loose)[:,None]
    else:
        top += c["arc"]*(band(abs(x-st["here"])-.48*cut,.055)*max(0.,1.-cut)*.85)[:,None]
    rgb[st["top"]] += top*gain + c["lamp"]*(boot*(1-loose)*gold)[:,None]

    # A dark fault runs all the way through the base. Its lips change width on bass notes.
    u, y, wall = st["path"], st["height"], st["post"]
    depth, lace = st["depth"], st["lace"]
    lip = .36-.16*bass-.054*st["strike"] + .06*np.sin(st["clock"]*.49+7*depth)
    lip += loose*(u*anchor>0)*(.1+.1*e.thump)
    edge = abs(u) - lip
    bank = ~wall & (edge > 0) & (edge < .14+.045*weight)
    ice = bank*(.30+.34*bass)*(.07+.93*~lace)
    ice += band(edge,.047)*~wall*(.56+.35*e.thump)
    # Kick tears a blue wedge out of each wall, with a white edge of shattered ice.
    reach = .11+.79*min(1.,k*1.6)
    if scene == 1:
        reach = 1.-reach
    wedge = band(y-reach,.18+.065*wide)*wall*max(0.,1.15-k)*(.25+.75*weight)
    chips = (st["noise"]>.54)*band(y-reach,.09)*wall
    dark = wedge+.07*bank*lace
    ice += chips*max(0.,1.-k)*weight
    # Depth soundings keep falling after the feet have moved on.
    fall = st["fall"]
    stripe = (y+.84*fall+.12*np.sign(u))%1.
    dark += wall*(stripe<.165)*(.24+.43*max(0.,1.-fall/5))*(1.-loose)
    if loose > .01:
        fracture = band(y-(.12+.68*bass),.096+.055*wide)*wall
        dark += loose*fracture*(.6+.38*st["strike"])
        ice += wall*band(y-(1.-cut*1.35),.14)*max(0.,1.-cut)*loose
    body = c["ice"]*ice[:,None] + c["abyss"]*dark[:,None]
    st["swing"] += dt*(np.pi/(2., 3., 1.5, 2.)[scene])*(1+.32*st["strike"])
    # The front beam travels continuously down one post, across the floor and up the other.
    if loose > .01:
        phase = st["swing"]
        centre = anchor*(1.09+.28*bass)*np.cos(phase)
        radius = .135+.055*st["strike"]+.055*wide
        lamp = band(u-centre,radius)
        halo = band(u-centre,radius+.11)
        if double:
            second = -centre if not switch else -1.22*np.cos(phase+.82)
            lamp = np.maximum(lamp,.83*band(u-second,radius))
            halo = np.maximum(halo,.82*band(u-second,radius+.1))
        lamp *= loose*(1.-.86*st["side"])
        halo *= loose*(1.-.84*st["side"])
        body *= (1.-.75*halo)[:,None]
        body += c["lamp"]*(.74*halo)[:,None]
        body += c["arc"]*(lamp*(.54+.23*e.crack))[:,None]
    rgb[st["lower"]] += body*gain
    # The far wall catches only echoes, in deep blue.
    echo = band((st["far"]+.42*st["clock"])%1.-.5, .065+.04*switch)
    rgb[st["rear"]] += c["abyss"]*(echo*gain*weight*(.12+.26*loose))[:,None]
