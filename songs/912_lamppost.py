"""Singin' in the Rain. A bent gold streetlamp shines down through silver
streaks. Every syllable pops three yellow joints to a new pose inside a
moving umbrella shadow. At the drop the canopy shuts and the first stamp
throws turquoise water all the way up the posts. The second puddle answers
in pairs, then the rain runs backwards and the street turns into a mirror."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Singin' in the Rain", "artist": "Mint Royale", "bpm": 131.0, "seconds": 210}
SWATCHES = {"lamp": "#ffd34f", "bulb": "#fff6b5", "rain": "#9bbfde",
            "pool": "#006e94", "splash": "#00e3ec", "coat": "#ff7400"}


def setup(cube):
    x, y, z = (cube.xyz/1.30).T
    lane = np.zeros(cube.n, np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    lamp = np.flatnonzero((z>.76) & (((x<-.76) & cube.posts & (z>.9) & (x<-.9)) |
                          ((x<-.76) & (y>.76) & ~cube.diagonals) |
                          ((x<-.36) & (y>.76) & cube.rails) |
                          ((x<-.76) & (y<-.76) & cube.diagonals)))
    # Give each strand a different starting height. Let slanting streaks
    # catch on the upper and lower trusses as well as falling between them.
    rain = np.flatnonzero(cube.posts | (cube.rails & (z>-.74)) | (cube.diagonals & (z>0) & (y<0)))
    streaks = 2.1*y[rain] + .87*x[rain] - .67*z[rain] + lane[rain]*2
    post = np.flatnonzero(cube.posts)
    shoes = np.flatnonzero((y<-.76) & ~cube.posts)
    roof = np.flatnonzero((y>.76) & ~cube.posts & (z>0.))
    dance = np.flatnonzero((z>.76) & (cube.posts | (y<-.76)))
    # Distance along a U from lamp head to the kerb and back up again.
    street = x[dance].copy()
    street[cube.posts[dance]] = (np.sign(x[dance])*(1. + y[dance]*.65+.5))[cube.posts[dance]]
    return dict(score=Score(), song=Hero("voice", 315, 765), time=0., start=0, rain=rain,
                rx=x[rain], rz=z[rain], ry=y[rain], streaks=streaks, lane=lane[rain],
                speed=.73+.59*lane[rain], fall=0., lamp=lamp, wick=y[lamp], bulb=x[lamp]>-.51,
                post=post, high=.5+.65*y[post], near=z[post]>0, east=x[post]>0,
                shoes=shoes, pavement=x[shoes], depth=z[shoes], puddle=abs(x[shoes])+1.-z[shoes],
                roof=roof, edge=x[roof], v=z[roof], rib=cube.diagonals[roof],
                dance=dance, street=street, elbow=z[dance]>.90, kick=9., clap=9.,
                pose=0, foot=0, pos=-1.44, hat=-.84, flick=0., open=1.)


def add(rgb, group, value, tone):
    i = np.flatnonzero(value>.006)
    if i.size:
        hit, val = group[i], value[i].astype(np.float32, copy=False)
        for j in range(3):
            rgb[hit,j] += val*tone[j]


def bar(d, width):
    return np.clip(55*(width-abs(d))+.5, 0, 1)


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["song"]
    s = w["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(time=0., start=0, fall=0., kick=9., clap=9., pose=0, foot=0,
                 pos=-1.44, hat=-.84, flick=0., open=1.)
    if s.drop:
        w.update(start=e.beats, open=0., pos=-.67, pose=0)
    w["time"] += db
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+db
    w["clap"] = 0. if e.snap or s.drop else w["clap"]+db
    if e.kick:
        w["foot"] += 1
    t, k, a = w["time"], w["kick"], w["clap"]
    block = (e.beats-w["start"])//8
    flood = min(1., max(0., 12.-s.since))
    drive = max(flood,s.drive)
    bass = min(1., .72*e.rumble+.47*f.audio.bass)
    wet = max(flood, drive*min(1., 1.25*s.storm)) if s.drops else 0.
    alive = min(1., 4.3*f.energy)
    build = .24+.76*min(1.,max(0.,s.togo)/8) if s.since>16 else 1.
    step = w["foot"]%2
    # A freeze on each syllable, with a little recoil. Later phrases let
    # the dancer kick away from the pole and land on the opposite kerb.
    if h.note:
        w["pose"] = (w["pose"]+1)%6
        w["flick"] = h.pitch
        marks = (-1.57,-1.15,-.66,-1.26,-.43,-1.78) if not s.drops else (-1.26,-.82,-.27,.43,1.23,.72)
        w["pos"] = marks[w["pose"]] * (-1 if block%4>=2 and s.drops else 1)
    elif e.snap and h.since > 1.1*s.span and drive > .45:
        # The instrumental break takes over the popping in the vocal gaps.
        w["pose"] = (w["pose"] + 1)%6
        w["pos"] = (-1.34,-.97,-.42,.42,1.34,.12)[w["pose"]]
        w["flick"] = bass
    w["hat"] += (np.clip(w["pos"],-.92,.92)-w["hat"])*min(1., db*2.35)
    w["open"] += (1.-wet-w["open"])*min(1.,db*1.8)
    cover = w["open"]
    # A moving cylinder of dry air below the domed fabric. Its rim cuts
    # out bright crescents as it grazes the post and the edge of the roof.
    r2 = (w["rx"]-w["hat"])**2 + (w["rz"]-.94)**2
    shelter = (r2 < .65*cover) & (w["ry"] < .95-.53*r2)
    backwards = s.drops>=2 and block%4 == 2 and drive>.4
    w["fall"] += db*(.56+.91*drive+.43*e.air)*(-1 if backwards else 1)
    gap = (w["streaks"] + w["speed"]*w["fall"])%1.
    streak = np.clip(1.-gap/(.118+.081*e.air+.046*wet),0,1)
    add(rgb, w["rain"], streak*(~shelter)*(.53+.33*drive)*np.where(w["rz"]>0,1.,.54), c["rain"])
    brim = bar(r2-.58*cover,.13)*(w["ry"]>.42)*(w["ry"]<.93)
    add(rgb, w["rain"], brim*cover*(.44+.5*h.shine), c["splash"])

    # The lantern hangs from a hook, and only its outermost wire runs
    # down to the road. A clap flings the canopy ribs out along the roof.
    add(rgb, w["lamp"], np.where(w["wick"]>.75,.79,.49)+.17*e.thump, c["lamp"])
    add(rgb, w["lamp"], w["bulb"]*(.48+.36*h.level), c["bulb"])
    radius = abs(w["edge"] - .6*w["hat"]) + 1.-w["v"]
    spokes = bar(radius-.12-1.65*a, .18+.13*wet)
    snap = max(0.,1.-a/1.27)
    # Two brass tips outline the dry patch against the dark top beam.
    tips = bar(abs(w["edge"]-w["hat"])-.69*cover,.083)*(w["v"]>.88)
    add(rgb, w["roof"], tips*cover*.82, c["coat"])
    add(rgb, w["roof"], spokes*snap*(.52+.48*drive)*(w["edge"]>-.36), c["rain"])
    add(rgb, w["roof"], w["rib"]*(.10*e.air+.46*snap)*drive*(w["edge"]>0.), c["splash"])

    # Ripples left by the bass. Every kick pushes a new ring out of the
    # puddle. Watch it travel away from the foot that just touched down.
    x, z = w["pavement"], w["depth"]
    d = abs(x-(.48 if step else -.48)) + 1.-z
    pool = bar((w["puddle"]*(1.06 if block%2 else .76)-bass*.4-t*.14)%1.-.5, .105+.117*bass)
    add(rgb, w["shoes"], pool*(.43+.44*bass)*(.63+.37*drive)*(z>-.72), c["pool"])
    ripple = bar(d-2.4*k,.18+.14*bass) * max(0.,1.-.64*k)
    add(rgb, w["shoes"], ripple*drive*(.63+.34*wet), c["splash"])
    # Water breaks into two ballistic sheets which land at different
    # times. The second chorus swaps their heights from post to post.
    y, east, near = w["high"], w["east"], w["near"]
    active = east==bool(step)
    if s.drops>=2:
        active = active == near
    beat = min(1.,k/1.12)
    height = (4*beat*(1.-beat)) * (.31+.61*wet) * np.where(active | (flood>.5),1.,.58)
    spray = bar(y-height,.077+.10*wet) + .49*bar(y-.48*height,.048)
    add(rgb, w["post"], spray * max(0.,1.-beat**3)*drive*np.where(near,1.,.59), c["splash"])
    if wet > .08:
        splash = bar(y - (.06 + .59*bass),.056) * (~active | (flood>.5))
        add(rgb, w["post"], splash*wet*.74,c["rain"])
    rgb *= float(alive*build*s.light*(.84+.16*flood-.18*h.shine))

    age = h.since/s.span
    pop = max(0.,1.-3.*min(age,a if age>1.1 and drive>.45 else age))
    bend = (.13+.24*w["flick"]+.11*pop) * (1 if w["pose"]%2 else -1)
    u = w["street"]
    off = u - w["pos"] + bend*pop*.28
    arm = bar(off-bend,.114)*w["elbow"]
    leg = bar(off+bend*.86,.144)*~w["elbow"]
    body = bar(off,.093+.052*h.level)
    energy = alive*s.hero_light*(.48+.52*build)
    # Cut out the dancer before adding the coat so that an outstretched
    # arm doesn't turn white when it crosses a splash.
    silhouette = bar(off,abs(bend)+.13)
    rgb[w["dance"]] *= (1.-.92*silhouette)[:,None]
    add(rgb,w["dance"], (arm+leg)*(.88+.32*pop+.21*h.shine)*energy, c["coat"])
    add(rgb,w["dance"], body*(.62+.53*h.level+.24*pop)*energy, c["bulb"])
    if s.drops >= 2 and wet > .1:
        add(rgb,w["dance"], bar(u+w["pos"]-bend*.34,.15)*wet*energy*.75,c["lamp"])
