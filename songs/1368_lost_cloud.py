"""A patch of shade goes looking for its cloud along a strip of ripe barley.
The voice gilds the two lips of the shadow. Kicks comb the crop apart, bass
bends the rows and a snare lifts chaff off the posts. At the drop the white
cloud catches up over the roof and takes its shadow dancing. On the return
it splits into two thunderheads and the field rolls in from the other end.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lost", "artist": "Hybrid Minds", "bpm": 175.0, "seconds": 334}
SWATCHES = {"straw": "#ffb622", "earth": "#d55108", "sky": "#377ac7",
            "sun": "#fff894", "vapour": "#dcfaff"}


def setup(cube):
    g = Place(cube)
    # Unroll two square fields from the bottom centre, positive up the left.
    u = (4 / np.pi * np.arctan2(-g.x, -g.y)).astype(np.float32)
    face = np.abs(g.z) > .74
    rows = np.flatnonzero(~face)
    grain = (.5 + .5*np.sin(25*u + 4*g.lane)).astype(np.float32)
    return dict(hero=Hero("voice", 280, 820), score=Score(), u=u, face=face, g=g,
                front=g.z > .74, rows=rows, grain=grain, fringe=(.115*np.cos(12*u), .115*np.sin(12*u)), wind=0., strike=8.,
                chaff=8., lean=0., note=8., side=1, origin=0., shadow=0., base=0)


def edge(x):
    return np.clip(x, 0, 1)


def dist(u, centre):
    d = np.abs(u-centre)
    return np.minimum(d, 8-d)


def add(rgb, intensity, tone):
    for k in range(3):
        rgb[:, k] += intensity*tone[k]


def render(f, rgb):
    t, c = f.state, f.colour
    h, g, u = t["hero"], t["g"], t["u"]
    s = t["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        t.update(strike=8., chaff=8., note=8., wind=0., base=0, lean=0.)
    if s.drop:
        t.update(origin=t["shadow"], base=e.beats)
    for key, hit in (("strike", e.kick), ("chaff", e.snap), ("note", h.note)):
        t[key] = 0. if hit else t[key]+db
    if h.note:
        t["side"] *= -1
    t["wind"] += db
    t["lean"] += float((e.rumble-t["lean"])*(1-np.exp(-db*4)))
    b = e.beats-t["base"]
    pair, answer = b//16 % 2, b//8 % 2
    w, bass = t["wind"], t["lean"]
    live = min(1., 4*f.energy)
    drive = max(s.drive, min(1., s.storm*1.2) if s.since < 12 else 0.)
    blown = min(1., drive + .25*s.storm)
    locked = s.drops and (s.storm > .5 or drive > .55)
    second = s.drops >= 2
    impact = float(edge((12-s.since)/4))
    field = t["front"]
    # A lone shadow climbs, hesitates and drifts back. On the downbeat it
    # dives for the foot of the frame just as the cloud races in overhead.
    loose = 2.65*np.sin(.105*w) + .42*np.sin(.29*w)
    sky = .98*np.sin(.38*s.since) + .26*np.sin(.81*s.since)
    if second:
        sky = -sky
    if locked:
        catch = float(edge(1-s.since/2.5))**2
        centre = t["origin"]*catch + sky*(1-catch)
        sky = 1.8*catch*(1 if t["origin"] < 0 else -1) + sky*(1-catch)
    else:
        centre = loose
    centre, sky = float(centre), float(sky)
    t["shadow"] = centre
    # The darker back furrow moves a little later than the front one.
    sep = dist(u, centre) + .05*(t["grain"]-.5)
    width = .35+.15*h.level+.08*bass
    shade = edge((sep-width)*3.6)
    if locked and second:
        shade = np.minimum(shade, edge((dist(u, -centre)-.26)*4.8))
    reach = 1.65 + .25*blown + .32*bass + .22*impact
    rear = (g.z < -.74) * edge((.34-np.abs(sep-1.24-.31*float(np.sin(w))))*9)
    harvest = edge((reach-sep)*5) * (field + rear*(.3+.31*drive))
    awns = .46 + .54*edge(1.6*t["grain"]+.28*np.sin(6*u-w))
    gold = harvest*awns*(.48+.19*blown+.21*bass)
    # Low rolling bands of amber between front and back. Bass physically
    # pushes their crests forward, reversing the wind every four bars.
    r = t["rows"]
    z = g.z[r] * (1 if pair else -1)
    ridge = np.cos(7*z - 3.4*bass + .72*w + g.x[r]*1.7)
    rows = edge((ridge-.32+.35*bass)*4) * (g.y[r] < 0)
    rgb[r] += (rows*(.28+.58*bass)*(.65+.35*drive))[:, None]*c["earth"]

    # The beater parts the barley in two. The answer comes from above.
    beat = t["strike"]
    if beat < 1.45:
        arc = np.abs(u) if s.scene%2 == 0 else 4-np.abs(u)
        split = np.abs(arc-2.8*beat)
        fan = edge((.59-split)*5)*edge((1.45-beat)*2)
        gold += fan*(field + .38*(g.z < -.74)*pair)*(.12+.78*drive)
    add(rgb, gold*shade, c["straw"])

    # The cloud is a broad scalloped mass with a blue underside and gaps
    # of clear sky, mirrored in the second chorus.
    if locked:
        radius = dist(u, (4-sky+4)%8-4)
        if second:
            radius = np.minimum(radius, dist(u, (sky+8)%8-4))
        lip = radius + t["fringe"][0]*float(np.cos(2*w)) - t["fringe"][1]*float(np.sin(2*w)) + .17*(1-g.z)
        puff = .48 + .20*impact + .13*e.thump + .13*h.level
        clouds = edge((puff+.34-lip)*7)*(field + .55*(g.z < -.74)*f.cube.diagonals)
        add(rgb, clouds*(.42+.42*drive), c["sky"])
        add(rgb, edge((puff-lip)*7)*field*(.64+.27*impact), c["vapour"])
        if pair or impact:
            tops = edge((.35-np.abs(z-.45*np.sin(w)))*6)*(g.y[r] > 0)
            rgb[r] += (tops*(.38+.33*impact))[:, None]*c["sky"]
    # A burst of chaff twists off alternating shoulders.
    age = t["chaff"]
    if age < 1.35:
        height = g.y*(1 if not answer else -1) - (2*age-.78)
        spray = edge((.44-np.abs(height+.33*(t["grain"]-.5)))*6)
        flight = spray*g.post*(.32+.68*(g.grain>.40))*edge(1.5-age)
        add(rgb, flight*shade*(.22+.93*drive), c["sun"])
    tame = min(1., .28+.085*max(0., s.togo))
    rgb *= s.light*live*tame*(.84+.16*impact-.18*h.level)

    # Syllables catch the rim of the shade, alternating which end shines.
    age = t["note"]
    d = dist(u, centre+t["side"]*(width+.22+.54*float(h.pitch)))
    glint = edge((.19+.22*h.level-d)*9)*field
    glint *= edge((sep-width+.06)*9)
    glint += edge((.17-np.abs(sep-width-.18))*9)*field*.42
    add(rgb, glint*(.52+.74*h.level+.54*np.exp(-age*4))*live*s.hero_light, c["sun"])
