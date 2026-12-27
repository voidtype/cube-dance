"""A Diplodocus in a green glass case. An ivory neck uncoils from a skull high
on the right, down the left jamb and under the crowd to a thread of tail.
A growl pulls a vertebra out and lets it clack home. Kicks stamp the feet and
snares prise the jaws apart. The first tail crack ripples back to the head,
the second splits the ribs in pairs, the last sends the shock both ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Diplodocus - Kill The Noise Remix", "artist": "Noisia/Kill The Noise", "bpm": 172, "seconds": 164}
SWATCHES = {"ivory": "#ffd995", "tooth": "#ffffe2", "case": "#00ae61",
            "marrow": "#92ff33", "foot": "#ed490a"}


def setup(cube):
    g = Place(cube)
    # One arc-length scale all the way from the head to the tip of the tail.
    u = np.full(cube.n, -1, np.float32)
    for i, (a, b) in enumerate(((7,3),(3,1),(1,5),(5,4),(4,0))):
        ix, t = cube.route(a,b)
        u[ix] = i + t
    spine = np.flatnonzero(u >= 0)
    ribs = np.flatnonzero((u < 0) & (cube.posts | cube.rails) & ((g.z > .6) | (g.lane > .56)))
    # Paired bones on the ribs start at their two ends and curl in.
    r = np.min(np.abs(cube.xyz01[ribs] - 0.5), axis=1) * 2
    feet = np.flatnonzero((g.y < -0.26) & (g.z > -0.82))
    skull = np.flatnonzero(g.gaps[:,7] < 0.92)
    return dict(score=Score(), growl=Hero("bass", 70, 275), at=g,
                trunk=spine, u=u[spine], outside=g.lane[spine] > 0.83,
                ribs=ribs, r=r, group=(g.x[ribs] * g.z[ribs] > 0),
                feet=feet, sole=np.minimum(g.gaps[feet,1], g.gaps[feet,5]),
                skull=skull, jaw=g.gaps[skull,7], lower=cube.posts[skull],
                time=0., snap=8., kick=8., struck=0, age=9., target=1., swell=0.)


def put(rgb, ix, c, level):
    j = np.flatnonzero(level > .006)
    if j.size:
        rgb[ix[j]] += level[j,None].astype(np.float32) * c


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["growl"]
    s = a["score"].follow(f,h)
    e, g, dt = s.ear, a["at"], f.dt / s.span
    if f.discontinuity:
        a.update(snap=9., kick=9., age=9., swell=0., time=0., struck=0)
    a["time"] += dt
    a["kick"] = 0. if e.kick else a["kick"] + dt
    a["snap"] = 0. if e.snap else a["snap"] + dt
    a["age"] += dt
    if h.note:
        a["struck"] += 1
        a["age"] = 0.
        a["target"] = (int(10*h.pitch) + (0,4,1,7)[a["struck"]%4]) % 11
    a["swell"] += (e.rumble-a["swell"])*(1-np.exp(-dt/.17))
    bass, time = a["swell"], a["time"]
    blast = min(1., max(0., (12-s.since)/3))
    drive = max(s.drive * (min(1., .18+time/40) if not s.drops else 1.), blast)
    lift = min(1., max(0., s.togo/9))
    block = (e.beats // 8) % 4
    act = (s.scene + s.drops) % 4
    alive = min(1., 3.6*f.energy)
    # A string of spool-shaped bones with flared collars. The lengthening
    # spaces between them take up the displacement of the vertebra that jumps.
    u, ix = a["u"], a["trunk"]
    grow = min(5., 1.12 + .060*time + 1.6*drive)
    count = (4., 3., 5., 3.)[act]
    wave = np.sin(u*4.5 - time*(.58+drive*2.25))
    shift = .024 * wave * (.6 + 1.6*bass)
    # The return stroke rolls from the tip towards the skull.
    stroke = s.since % 8 if s.storm > .56 else 99.
    reach = (3.-u)%5.
    if s.drops == 2:
        reach = u
    elif s.drops >= 3:
        reach = np.abs(u-2.5)
    lash = np.clip(1.-np.abs(reach-1.65*stroke)/.88, 0., 1.)
    age = a["age"]
    jump = max(0., 1-age/.75)**2
    gap = u - (.25 + a["target"]*.235)
    pull = np.clip(1.-abs(gap)*2.6, 0, 1)
    shift += .17*lash + (.145 if block%2 else -.145)*jump*pull
    tooth = np.abs(((u + shift)*count + .5) % 1 - .5)
    width = (.124 + .032*drive + .027*bass + .044*blast) * np.clip(1.8-.31*u,.32,1.)
    body = (tooth < width) & (u < grow) & (u > .14) & (~g.corner[ix] | (f.cube.diagonals[ix] & (blast > .5)))
    collar = (tooth > width*.62)
    socket = body * (.47 + .40*collar + .10*wave) * (1-.80*pull*jump)
    put(rgb, ix, c["ivory"], socket * (.6+.31*drive+.30*blast))
    wire = (u > 2.95) & ~g.corner[ix] & (u < grow) & a["outside"]
    put(rgb, ix, c["case"], wire * (.35+.6*bass))
    put(rgb, ix, c["tooth"], lash*(.35+.6*collar))
    # A stamp hits both front feet and throws a low arc across the floor.
    k = a["kick"]
    if k < 1.2:
        r = a["sole"]
        stomp = np.clip(1.35 - abs(r-.87*k)*5.,0,1)
        put(rgb, a["feet"], c["foot"], stomp*(~g.corner[a["feet"]] | (f.cube.diagonals[a["feet"]] & (k < .16)))*(1-k/1.2)*(.45+.68*drive))
    # The bass flexes pairs of ribs. On the return they fold the other way.
    r = a["r"]
    opening = .14 + .53*bass + .12*np.sin(time*1.55)
    if block >= 2:
        opening = 1.-opening
    ribs = np.where(a["group"], r, 1.-r) if act in (1,3) else r
    span = .066+.098*drive+.05*blast
    bands = np.abs(ribs-opening)
    if s.drops >= 2 and block != 3:
        bands = np.minimum(bands, abs(ribs-(1.-opening))+.065)
    put(rgb, a["ribs"], c["case"], (bands < span)*(~g.corner[a["ribs"]]) * (.50+.6*bass+.30*blast)*(.3+.7*drive))
    put(rgb, a["ribs"], c["marrow"], (bands < .045)*(~g.corner[a["ribs"]]) * (.35+.51*drive)*bass)
    # Black eye socket, diagonal teeth, and two halves of a snapping jaw.
    j, d = a["skull"], a["jaw"]
    snap = max(0.,1.-a["snap"]/.96)
    mouth = .18 + .41*snap + .07*h.level
    jaw = np.where(a["lower"],mouth,.19+.19*snap)
    put(rgb, j, c["ivory"], (d < .13)*(.36+.35*g.grain[j])*(g.lane[j]>.45)*(~f.cube.diagonals[j]))
    put(rgb, j, c["tooth"], ((abs(d-jaw)<.053+.06*snap) & (~g.corner[j]))*(.39+.61*snap))
    put(rgb, j, c["marrow"], f.cube.diagonals[j]*(.45+.55*h.level))
    if snap > 0:
        put(rgb, a["ribs"], c["ivory"], (abs(r-.95*snap)<.11)*snap*drive*.82)
    rgb *= s.light*(.24+.76*lift)*alive*(1-.17*jump)
    # The displaced bone stays luminous until it locks back into its socket.
    hot = (~g.corner[ix] | f.cube.diagonals[ix]) * np.clip(1.4-abs(gap-shift)*6.5,0,1)
    put(rgb, ix, c["marrow"], hot*(.26*h.level+1.14*jump)*s.hero_light*alive)
    put(rgb, ix, c["tooth"], hot*collar*max(0.,1-abs(age-.5)*5)*s.hero_light*alive)
