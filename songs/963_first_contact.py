"""A lilac net bows around something trying to get in. A little amber eye pursues
the dent from the inside, each clear synth note pulling it to a different knot.
Kicks stretch the hem, bass plucks the sides, claps tear the net back in depth.
At contact the mesh splits into concentric ripples and the colours trade places.
After the long break a second visitor presses in from the opposite direction.
"""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "The Encounter - Miles From Mars Remix", "artist": "Ace Ventura/Freedom Fighters/Miles From Mars", "bpm": 134.0, "seconds": 429}
SWATCHES = {"net": "#a45bff", "lip": "#e6bbff", "eye": "#ff9906", "hot": "#fff08a",
            "inside": "#4520dd", "wire": "#ec6808"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # A square hoop in each plane. The inner and outer cords are offset by half a knot.
    post = g.post
    cross = cube.rails & (np.abs(z) > .74) & (np.abs(x) < .77)
    depth = cube.rails & ~cross
    hem = cross & (y < 0)
    roof = cross & (y > 0)
    hoop = np.flatnonzero(~depth)
    u = np.where(post, y, x)
    skew = np.where(post, np.abs(x), np.abs(y))
    return dict(score=Score(), hero=Hero("lead", 305, 1030), hoop=hoop, x=x[hoop], y=y[hoop],
                front=z[hoop] > 0, lace=cube.diagonals[hoop],
                knots=(u[hoop] * 5.2 + 2.1 * skew[hoop] + 1.4 * np.abs(z[hoop])),
                posts=np.flatnonzero(post), height=y[post], side=np.sign(x[post]),
                floor=np.flatnonzero(hem), foot=np.abs(x[hem]), ceiling=np.flatnonzero(roof),
                ticks=np.abs(x[roof]), ribs=np.flatnonzero(depth), along=(.77-z[depth]) / 1.54,
                pair=(x[depth]*y[depth] > 0), phase=0., kick=8., snap=8., note=8.,
                calls=0, which=0, aim=.25, eye=.25, dent=.25, speed=0., bass=0., origin=0, past=0)


def add(rgb, idx, colour, power):
    k = np.flatnonzero(power > .006)
    where, val = idx[k], power[k].astype(np.float32)
    for j in range(3):
        rgb[where,j] += val * colour[j]


def ring(d, r, half):
    return np.clip((half - np.abs(d-r))*34 + .5, 0, 1)


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["hero"]
    s = a["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        a.update(kick=8., snap=8., note=8., speed=0., calls=0, origin=0, bass=0., eye=.25, aim=.25, dent=.25)
        a["past"] = 0
        if f.track and f.track.elapsed is not None:
            # Keep the correct visitor if the deck jumps straight to the break.
            for left, right in zip(f.track.phrases, f.track.phrases[1:]):
                if left.kind == "chorus" and right.kind != "chorus" and right.time <= f.track.elapsed:
                    a["past"] += 1
    if s.drop:
        a.update(origin=e.beats, eye=.25, aim=.25, dent=.25, speed=0., kick=0., snap=0.)
    beat = max(0, e.beats - a["origin"])
    block, act = beat // 8 % 4, s.scene % 4
    opening = max(0., min(1., (12 - s.since)/4))
    drive = max(s.drive, opening)
    energy = min(1., 3.4*f.energy)
    second = s.drops + a["past"] >= 2
    a["phase"] += dt
    a["kick"] = 0. if e.kick else a["kick"] + dt
    a["snap"] = 0. if e.snap else a["snap"] + dt
    a["bass"] += (e.rumble - a["bass"]) * (1-np.exp(-dt/.13))
    bass, t = a["bass"], a["phase"]
    if e.snap:
        a["which"] ^= 1

    # The pitch chooses a bearing. Repeated notes alternate above and below the
    # same knot. The heavier visitor follows on a damped spring.
    a["note"] += dt
    if h.note:
        a["calls"] += 1
        a["note"] = 0.
        bearing = (h.pitch-.5)*.58 + (.052 if a["calls"]%2 else -.052)
        a["aim"] = (.25, .0, .50, .75)[act] + bearing * (-1 if block & 1 else 1)
    if a["note"] > 1.4:
        a["aim"] += dt * (.028 + .045*drive) * (1 if block < 2 else -1)
    close = max(0., 1-s.togo/8) if s.since > 12 else 0.
    target = .25 if close > 0 or s.since < .65 else a["aim"]
    a["eye"] += ((target-a["eye"]+.5)%1-.5)*(1-np.exp(-dt*(5+8*drive)))
    pull = (a["eye"] - a["dent"] + .5)%1-.5
    a["speed"] += (pull*(2.4+drive*2)-a["speed"])*(1-np.exp(-dt*4))
    a["dent"] += a["speed"]*dt
    theta = 2*np.pi*a["dent"]
    px, py = np.cos(theta), np.sin(theta)
    r = .89/max(abs(px),abs(py))
    X, Y = a["x"], a["y"]
    d = np.hypot(X-r*px,Y-r*py)
    twin = second or (act == 2 and drive > .55)
    if twin:
        d = np.minimum(d, np.hypot(X+r*px,Y+r*py))
    scale = np.where(a["front"], 1., .29*drive).astype(np.float32)
    swapped = (s.drops + a["past"]) % 2
    mesh, lip, eye, pupil = (("wire","eye","net","lip") if swapped else ("net","lip","eye","hot"))
    # The stitches bow inwards close to the dent. On impact the torn edge
    # propagates along the taut membrane, leaving an empty hole in the middle.
    knock = np.exp(-a["note"]/.34)
    rad = .40 + .14*bass + .14*knock + .22*opening
    if s.since < 2:
        rad = .18 + s.since*.95
    weave = np.cos(6.283*a["knots"] + 4*np.maximum(0., 1.2-d) * (1+bass)
                   + (1.6 if block >= 2 else -1.6)*np.sin(t*1.57))
    cord = (weave > (.86-.15*drive)) & (d > rad+.10) & ~a["lace"]
    cord &= a["front"] & (d < 1.05 + drive * (1.4 if act != 3 else .86))
    add(rgb,a["hoop"],c[mesh],cord * scale * (.36+.23*drive+.22*opening))
    rim = ring(d,rad,.083+.033*drive)
    if opening or block in (1,3):
        rim = np.maximum(rim,ring(d,rad+.39,.05)*max(opening,.63*drive))
    add(rgb,a["hoop"],c[lip],rim*scale*(.54+.18*h.level+.25*opening))

    # Kick sends two tension pulses outwards. The clap pulls alternate
    # diagonals into the distance and the offbeat picks the top seam.
    k, j = a["kick"], a["snap"]
    foot = a["foot"] if block < 2 else .77-a["foot"]
    add(rgb,a["floor"],c[mesh],ring(foot,k*1.36,.207)*drive*1.25)
    along = a["along"] if act%2 == 0 else 1.-a["along"]
    tear = ring(along,1.43*j,.185+.085*opening)
    pair = np.where(a["pair"] == a["which"],1.,.32+.47*opening)
    add(rgb,a["ribs"],c[lip],drive*tear*pair)
    off = max(0., 1.-abs(f.audio.beat-.54)*5.5)
    add(rgb,a["ceiling"],c[pupil],ring(a["ticks"],.16+.44*off,.095)*off*e.air*drive)
    # Opposed waves on the posts separate on the low notes, then fold back.
    level = (.13+.57*bass) * a["side"] * (1 if block%2 else -1)
    strand = ring(a["height"],level,.143+.048*bass)
    if act in (1,3) or opening or second:
        strand = np.maximum(strand,ring(a["height"],-level,.095)*.84)
    add(rgb,a["posts"],c["inside"],strand*drive*(.56+.56*bass))
    if opening:
        add(rgb,a["ribs"],c[mesh],ring(a["along"],.5+.28*np.sin(t*3.14),.162)*opening*.84)
    rgb *= s.light*(1-.72*close)*(.98-.26*knock)*(1+.29*opening)

    phi = 2*np.pi*a["eye"]
    u,v = np.cos(phi),np.sin(phi)
    q = .89/max(abs(u),abs(v))
    mark = np.hypot(X-q*u,Y-q*v)
    if second:
        mark = np.minimum(mark,np.hypot(X+q*u,Y+q*v))
    size = .194+.09*knock+.04*h.shine
    rgb[a["hoop"][a["front"] & (mark < size+.085)]] *= .09
    add(rgb,a["hoop"],c[eye],ring(mark,0,size)*a["front"]*(.75+.49*h.level))
    add(rgb,a["hoop"],c[pupil],ring(mark,0,size*.59)*a["front"]*(.32+.85*knock))
    rgb *= energy*s.hero_light
