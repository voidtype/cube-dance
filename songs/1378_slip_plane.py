"""Saturate. A cut through a hillside in stripes of ochre, umber and red clay.
The high percussion taps green water into the cracks. Each bass growl bends a seam
and exposes gold in the rock. At the drop the whole face slips to one side and piles
up against the footlights. The next landslide splits at the crown and goes both ways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Saturate - Original Mix", "artist": "Mefjus", "bpm": 172.0, "seconds": 326}
SWATCHES = {"clay": "#ff3819", "ochre": "#ff940d", "umber": "#9e2710",
            "gold": "#ffea69", "seep": "#00bd80"}


def setup(cube):
    g = Place(cube)
    # Crop the distant corners. Keep the raised edge of each stratum behind the DJ.
    rim = (g.z > .34) & (~g.corner | (g.z > .89) | cube.diagonals)
    i = np.flatnonzero(rim | (g.post & (abs(g.x)>.89)))
    x, y, z = g.x[i], g.y[i], g.z[i]
    return dict(hero=Hero("bass", 45, 166), score=Score(), i=i, x=x, y=y, z=z,
                tilt=.18*x + .14*z + .044*np.sin(5*x-3*z+2*y),
                split=.28*np.abs(x) + .19*z + .04*np.sin(7*z+2*y),
                ledge=(y < -.75), face=(z>.68), grain=g.grain[i],
                 river=x+.43*z+.17*y,
                time=0., start=0, note=0, hit=9., kick=9., snap=9.,
                pressure=0., soak=0., lean=1., mass=0., trickle=0., height=.5)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(start=0, note=0, hit=9., kick=9., snap=9., pressure=0.,
                  soak=0., lean=1., mass=0., trickle=0., height=.5)
    if s.drop:
        st.update(start=e.beats, note=0, soak=1., mass=1.)
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["hit"] += dt
    if h.note:
        st["note"] += 1
        st["hit"] = 0.
        st["height"] = .15+.7*h.pitch
    n = e.beats-st["start"]
    swap, reverse, act = n//8%2, n//16%2, s.scene%4
    split = (s.drops >= 2) != (act == 2)
    wide = min(1.,max(0.,(12.-s.since)/3))
    power = max(s.drive, .72*e.drive, wide)
    st["mass"] += (power-st["mass"])*(1-np.exp(-dt/.55))
    go = st["mass"]
    alive = min(1.,f.energy*3.6)
    pinch = .27+.73*min(1.,max(0.,s.togo)/8)
    shock = np.exp(-st["hit"]/.48)
    st["pressure"] += (h.level-st["pressure"])*(1-np.exp(-dt/.14))
    bass = st["pressure"]
    st["lean"] += ((1-2*reverse)-st["lean"])*(1-np.exp(-dt/1.2))
    st["trickle"] += dt*(.06+.34*e.air+.18*e.crack)
    wet = max(e.lift, min(1.,s.calm/18), .28+.25*e.air)
    st["soak"] += (wet-st["soak"])*(1-np.exp(-dt/3))
    x, y, z = st["x"], st["y"], st["z"]
    face, grit = st["face"], st["grain"]
    lean = st["lean"]
    terrain = st["split"] if split else st["tilt"]
    slope = terrain*lean
    # The seam bends around the pitch of the current note. Pull the cut apart
    # along that seam, moving rock above it much farther than rock underneath.
    fault = y + slope - (2*st["height"]-1)
    bend = (.045+.14*bass+.13*shock)*np.clip(1.-abs(fault),0,1)
    profile = y + slope + bend*(1.+.52*x*lean)
    profile += .062*np.sin(st["time"]*.56+3*x+5*z)*st["soak"]
    impact = s.since < 3.2
    edge = 1.32 - .51*min(4.,s.since)**1.65
    if impact:
        profile += np.clip((profile-edge+.25)*2,0,1)*min(1.4,s.since*.74)
    # The falling face becomes shorter after impact, with compressed folds at the base.
    packed = min(1.,s.storm)*go if s.drops else 0.
    profile += packed*(.18+.18*bass)*np.maximum(-y,0)
    density = (1.9, 2.55, 1.52, 2.12)[act]
    level = profile*density + .24*st["soak"]
    layer = level - np.floor(level)
    even = (level%2 < 1)
    thickness = .205+.105*go+.078*bass+.044*wide
    solid = np.clip((thickness-layer)*26,0,1)
    dark = np.clip((y+.99+2*slope-2.24*(1-st["soak"]))*3, 0, 1)
    # Most of the water disappears into the rock. Only fissures catch the light.
    wetline = (abs(layer-.72)<.043+.035*e.air) & (grit>.28)
    vein = wetline*(.19+.60*dark)*(.54+.46*face)
    ground = solid*(.55+.16*go-.24*dark)*(.51+.49*face)
    colour = c["clay"] if swap else c["ochre"]
    other = c["ochre"] if swap else c["clay"]
    rock = colour*(ground*even)[:,None] + other*(ground*~even)[:,None]
    rock += c["umber"]*((layer<.075)*.48)[:,None]

    # Snares cut branching channels down the face. Kick throws up a bank of scree.
    cut = st["snap"]
    if cut < 1.1:
        channel = np.abs(y + .34*lean*x + .23*z - 1.36 + cut*2.94)
        vein += np.clip((.255-channel)*8,0,1)*(.33+.39*go)*(1-.48*cut)
    k = st["kick"]
    if k < 1.2:
        ridge = -.99 + (1.12 if swap else .79)*k*(2.-1.8*k) + .24*terrain
        pile = (abs(y-ridge)<.19) & (grit>.16)
        rock += c["clay"]*(pile*go*max(0.,1.05-k))[:,None]
    lip = st["ledge"] & (abs(st["river"]-.32*lean)<.28+.44*bass)
    rock += c["ochre"]*(lip*packed*(.33+.35*e.thump))[:,None]
    if impact:
        scar = abs(y + terrain*1.55*lean - edge)
        rock += c["clay"]*(np.clip((.53-scar)*5,0,1)*.85)[:,None]
        rock += c["gold"]*((scar<.125)*.63)[:,None]
    # Water keeps creeping into the roof even between strokes.
    drip = ((st["river"]*1.76-st["trickle"])%1 < .15) & (y>.77)
    vein += drip*(.33+.5*e.air)
    rock += c["seep"]*vein[:,None]
    # Freshly fractured rock shines on the bass. Alternate a single split
    # with many thin glints along the bedding planes.
    if act == 3 or swap:
        seam = (layer < .056+.06*shock) & (abs(fault)<1.33)
    else:
        seam = abs(fault) < .06+.105*shock+.058*bass
    glint = seam*(.25+.48*shock+.21*bass)*(.33+.67*face)
    # As the slip passes, a black hollow opens behind it. The slow return
    # of the upper ledge leaves time to see the displaced material at the foot.
    if s.since < 6:
        hollow = (y + terrain*1.55*lean > edge+.52) & (y > -.38)
        rock *= (1.-hollow*min(.93,max(0.,(6.-s.since)*.32)))[:,None]
    rock *= (1.-.48*glint)[:,None]
    rock *= s.light*pinch*(.8+.22*wide)*alive
    rock += c["gold"]*(glint*s.hero_light*alive)[:,None]
    # The last dry seam in the tail.
    rock += c["umber"]*((layer<.14)*face*(1.-alive)*.48)[:,None]
    rgb[st["i"]] += rock
