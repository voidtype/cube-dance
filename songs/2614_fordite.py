"""Detroit's body shop builds a gem from baked overspray. The synth tips a fan of paint
across the front, changing enamel on each return. In the break only the grey crust and
one wet stripe survive. The low press bites, snare teeth tear the roof, then the saw
exposes woodgrain stripes in the drop. The next cut parts two matching halves."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Detroit", "artist": "Rockwell", "bpm": 172.0, "seconds": 277}
SWATCHES = {"fleet": "#fff4cd", "avocado": "#aacc21", "wine": "#d00334",
            "flake": "#0074ff", "ash": "#938a83", "chrome": "#b1ecff"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    axis = np.abs(cube.xyz).argmin(1)
    post, cross, deep = axis == 1, axis == 0, axis == 2
    # Unroll the four sides of the front onto the spray jig. A tilted nozzle
    # hits the left-hand upright before the right and the floor before the roof.
    u = np.choose(axis, (x, y, z)).astype(np.float32)
    lean = np.where(post, x, y) * .27 + .13 * z
    face = ~deep & (z > 0)
    i = np.flatnonzero((face & (~g.corner | cube.diagonals)) | (deep & (y > 0) & ~g.corner))
    j = np.flatnonzero((y < 0) & (g.arm < .88) & (~g.corner | (z>0) | cube.diagonals))
    k = np.flatnonzero((y > .78) & (cross | deep) & (~g.corner | (z>0)))
    p = np.flatnonzero(post & ~g.corner)
    return dict(score=Score(), hero=Hero("lead", 310, 780),
                jig=(i, u[i], lean[i], np.where(face[i], 1., .48).astype('f'),
                     np.sin(7*x[i] + 4*y[i] - 3*z[i])*.073 + .12*np.sin(4*u[i]+3*lean[i]),
                     g.grain[i]),
                press=(j, g.arm[j], np.sign(x[j]*z[j]), z[j]),
                saw=(k, np.abs(u[k]), z[k], np.sign(x[k])),
                dies=(p, y[p], np.sign(x[p]), z[p]),
                time=0., stroke=0., hit=9., slash=9., tilt=.5, cut=0, jaw=1, bass=0.)


def dye(rgb, ix, col, amt):
    for a in range(3):
        rgb[ix, a] += col[a]*amt


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(time=0., stroke=0., hit=9., slash=9., tilt=.5, cut=0, jaw=1, bass=0.)
    if s.drop:
        st.update(time=0., stroke=0., hit=0., slash=0.)
    st["time"] += dt
    if e.kick:
        st["hit"], st["jaw"] = 0., -st["jaw"]
    if e.snap:
        st["slash"] = 0.
    if h.note:
        st["tilt"] = h.pitch
        st["cut"] += 1
    t, age, sn = st["time"], st["hit"], st["slash"]
    st["hit"] += dt
    st["slash"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.25))
    b = st["bass"]
    act = (s.scene + s.drops) % 4
    bar = int(s.since if s.drops else e.beats) // 8
    drive = max(s.drive, .7*e.drive)
    open_cut = s.since < 10
    run = max(drive, float(open_cut))
    alive = min(1., f.energy*3.7)
    high = s.storm > .63 or open_cut
    double = high and (s.drops % 2 == 0 or act == 3)
    hold = min(1., .22 + .095*max(0., s.togo)) if s.since > 12 else 1.

    # A pair of stamping blocks meet the bottom corners. On the return
    # stroke the opposite diagonal has the deeper impression.
    j, r, pair, z = st["press"]
    wall = .10 + .18*b + .43*max(0., 1.-age*1.55)**2
    lip = wall - r - .14*(pair != st["jaw"])
    die = np.clip(22*lip, 0, 1)*(.49+.43*e.thump)*np.where(z > 0, 1., .65)
    dye(rgb, j, c["wine"], die * run * ((z>0) | (age<.39)))
    dye(rgb, j, c["avocado"], (np.abs(lip)<.066)*e.thump*run*.83)

    # Bass flexes the two blue dies in opposite directions. The bass opens
    # a black slot through each when the press turns over.
    p, y, side, depth = st["dies"]
    gap = np.abs(y - (.32 if bar%2 else -.34)*side*(1.-1.75*b))
    doors = (gap < .07 + .28*b) & (gap > (.084 if act%2 else .035))
    dye(rgb, p, c["flake"], doors*((depth>0) | (side==st["jaw"]))*(.34+.55*b)*run*np.where(depth>0, 1., .57))

    k, d, depth, side = st["saw"]
    travel = d if bar%4 < 2 else 1.-d
    teeth = (np.sin(32*travel-8*min(sn,1.)) > -.28)
    rip = np.clip(1.25-np.abs(travel-1.6*sn)*2.1, 0, 1)
    dye(rgb, k, c["avocado"], rip*teeth*run*((depth>0) | high))
    dye(rgb, k, c["chrome"], teeth*(side==st["jaw"])*e.air*.28*(depth>0)*run)
    rgb *= (1-.32*h.shine)*s.light*hold

    # The carriage slides freely between notes. On an attack it takes
    # a fresh bite with a rake set by pitch. Four paint colours lie in order.
    st["stroke"] += dt*(.105 + .24*run + .13*h.level) + (.105 if h.note else 0.)
    q = st["stroke"]
    sweep = 1.-2.*abs(q%2-1.)
    i, u, tilt, power, grain, specks = st["jig"]
    rake = (.62+st["tilt"]*1.4)*(-1 if bar%2 else 1)
    track = u + tilt*rake
    if double:
        track = np.abs(track)*1.7-.85
    cut = track - .85*sweep
    w = .34 + .11*run + .095*h.level + .18*open_cut
    if high:
        # Curled strata cut at an oblique angle. A different cross section
        # is exposed at each note, with a thin specular edge facing the saw.
        vein = (u + tilt*.64 + grain + .065*np.sin(6*u + t*1.1))*5.1
        stripe = (np.floor(vein + .59*q + st["cut"]).astype(np.int32) % 4)
        wet = np.clip(18*(w-np.abs(cut)), 0, 1)
        shine = np.abs(cut + .68*w)<.055
        pigment = (.76+.24*h.level)*wet*(.76+.24*specks)
    else:
        stripe = (int(q)+np.floor((cut+.16)*1.9).astype(np.int32))%4
        wet = np.clip(15*(w*.78-np.abs(cut)), 0, 1)
        shine = (np.abs(cut - (.2 if int(q)%2==0 else -.2)) < .075) & (power>.7)
        crust = (np.abs(cut+grain) < w+.065) & (wet < .2)
        dye(rgb, i, c["ash"], crust*power*(.17+.22*specks)*(power>.7)*alive*hold*s.light)
        pigment = wet*(.54+.31*h.level)*(power>.7)
    paints = np.array([c[n] for n in ("fleet","avocado","wine","flake")])
    paint = paints[stripe]*pigment[:,None] + c["chrome"]*(shine*(.42+.76*h.level))[:,None]
    rgb[i] += paint*(power*alive*s.hero_light*hold*(1.18 if open_cut else 1.))[:,None]
