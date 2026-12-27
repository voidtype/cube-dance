"""Two decks of cabin lights slide into the berth. A pair of searchlights picks out the pitched
calls on the front towers, over a navy hull scalloped by black tyres. Kicks ram the buffers and
snares cast lines from the bollards. The bow gate falls and paired headlamps pour down the ramp.
In the lull only the cabins and their reflections move. On the return two ramps peel apart."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Terminus", "artist": "Metrik", "bpm": 174.0, "seconds": 264}
SWATCHES = {"hull": "#0625bc", "wake": "#008adc", "lamp": "#fff8c9",
            "cabin": "#ff9320", "signal": "#ff3010"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Station along each straight beam, excluding the laced end fittings.
    runs = []
    for axis, coord in enumerate((x, y, z)):
        idx = np.concatenate(cube.paths[4*axis:4*axis+4])
        runs.append((idx, coord[idx] / np.max(abs(coord[idx])),
                     np.sign((y, x, x)[axis][idx]), np.sign((z, z, y)[axis][idx])))
    ends = np.flatnonzero(cube.corners)
    return dict(score=Score(), call=Hero("lead", 275, 585), runs=runs,
                ends=(ends, np.sign(x[ends]), np.sign(y[ends]), z[ends] > 0, cube.diagonals[ends]),
                time=0., hit=9., line=9., port=1, beam=0., roll=0., start=0, side=1, return_trip=False)


def light(rgb, idx, tint, v):
    v = np.asarray(v, np.float32)
    for j in range(3):
        rgb[idx, j] += v * tint[j]


def stripe(x, w):
    return np.clip((w - abs(x))*48 + .5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["call"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(time=0., hit=9., line=9., roll=0., start=0, beam=0., return_trip=False)
    if s.drop:
        st["start"] = e.beats
        if f.track and f.track.elapsed is not None:
            st["return_trip"] = any(a.kind == "chorus" and b.kind != "chorus"
                                    and b.time < f.track.elapsed
                                    for a, b in zip(f.track.phrases, f.track.phrases[1:]))
    n = e.beats - st["start"]
    answer, reverse = (n//8) % 2, (n//16) % 2
    act = (n//32 + s.drops) % 4
    st["time"] += db
    t = st["time"]
    st["hit"] = 0. if e.kick or s.drop else st["hit"] + db
    if e.snap:
        st["port"] *= -1
        st["line"] = 0.
    else:
        st["line"] += db
    if h.note:
        st["side"] *= -1
        st["beam"] = 1.44*h.pitch - .72
    st["roll"] += (e.rumble - st["roll"]) * (1 - np.exp(-db*7))
    bass = st["roll"]
    rush = np.clip((17 - s.since)/5, 0, 1)
    go = max(s.drive, rush)
    gate = bool(s.drops and (s.storm > .68 or rush > 0))
    second = s.drops > 1 or st["return_trip"]
    near = min(1., .26 + s.opened/40 + .35*go)
    surge = (1-.55*min(1., max(0., (9-s.togo)/6))) * (1+.37*rush)
    live = min(1., f.energy*3.6)
    kick = st["hit"]
    pull = st["line"]
    lean = 1 if reverse else -1
    tide = .12*np.sin(t*.39) * (1-go)
    # Upper and lower rows of moving windows, their dark mullions widening as we approach.
    i, x, deck, face = st["runs"][0]
    front = face > 0
    size = .28 + .18*near + .07*answer
    p = (x + lean*(t*(.055 + .12*go) + tide) + deck*.08) / size
    pane = abs(p - np.floor(p) - .5)
    if not gate:
        reach = (x*lean < near*2-.36) | (deck < 0)
        windows = (pane < .19) * reach * front * ((deck > 0) | (go > .45) | (x*lean < tide))
        light(rgb, i, c["cabin"], windows * (.46 + .38*h.level + .13*(deck>0)))
        sea = (pane > .38) & (deck < 0) & (front)
        light(rgb, i, c["hull"], sea*(.35 + .58*bass))
    else:
        # Headlamp pairs break out from the hinge, acquiring a second lane on the return.
        a = abs(x) if second or act == 2 else (1+x*lean)*.5
        spacing = .72 if answer else .94
        lane = (a - s.since*(.78 if act != 3 else 1.15) + (deck>0)*.43) % spacing
        pair = stripe(abs(lane-.26)-.113, .065)
        road = ((deck < 0) & (front | (act==3))) | (second & front) | ((act == 3) & front)
        light(rgb, i, c["lamp"], pair*road*(.55+.64*front))
        light(rgb, i, c["signal"], stripe(lane-.63, .095)*road*(.54+.3*front))
        light(rgb, i, c["cabin"], (pane<.21)*(~road)*front*.77*(abs(x) > .35))
        if s.since < 2:
            light(rgb, i, c["wake"], (deck<0)*front*stripe(x, min(1., .13+s.since))*(2-s.since)*.6)
    # A kick forces the black fenders tight against the hull, then rebounds towards the corners.
    ram = .15 + .77*(1-np.exp(-kick*3.8))
    light(rgb, i, c["wake"], stripe(abs(x)-ram, .24)*go*(deck<0)*max(0.,1.1-kick))
    i, z, side, roof = st["runs"][2]
    edge = .26*np.sin(.32*t) + .31*bass
    rubber = stripe(z-edge, .45+.24*bass) * (abs(z-edge) > .18-.12*e.thump)
    light(rgb, i, c["hull"], rubber*(roof<0)*(.24+.9*go)*((side==lean) | (act==2)))
    if gate:
        lane = (z - s.since*1.4 + side*.43*reverse) % 1.12
        light(rgb, i, c["lamp"], stripe(abs(lane-.45)-.16,.095)*(roof<0)*.92)
    # Lines shoot along the top and drop down the posts. The alternating one is taut first.
    light(rgb, i, c["cabin"], stripe(z+1-3*pull,.34)*(roof>0)*go)
    glint = stripe((z+.5)% .5-.25,.067)*(roof>0)
    light(rgb, i, c["wake"], glint*e.air*(.3+.65*go)*(side==st["port"]))
    i, y, side, face = st["runs"][1]
    front = face > 0
    water = -.72 + .74*bass + tide
    notch = stripe(y-water, .265+.135*bass) * (abs(y-water)>.085)
    light(rgb, i, c["hull"], notch*(.27+.8*go)*(.48+.52*front)*(front | (act==3)))
    bolt = stripe(y+1-2.55*kick, .285)
    light(rgb, i, c["wake"], bolt*go*(.57+.53*front)*(front | (answer==1)))
    knot = stripe(y*side*st["port"]-1+2.3*pull, .25)
    light(rgb, i, c["cabin"], knot*go*(.53+.6*front)*(front | (reverse==1)))
    if gate and s.since < 2.4:
        height = (y*side if second else y)
        blade = stripe(height-.84+1.6*s.since**2, .48)
        light(rgb, i, c["lamp"], blade*(.34+.81*front))
    j, sx, sy, front_end, lace = st["ends"]
    hit = (sy<0)*go*(.18+.78*e.thump)*front_end*(lace if gate else ~lace)*((e.thump>.55) | (sx==st["side"]))
    light(rgb, j, c["signal"], hit)
    light(rgb, j, c["cabin"], (sy>0)*front_end*(~lace if gate else lace)*(sx==st["port"])* (.22+.72*e.crack))
    if gate:
        light(rgb, j, c["wake"], (sy>0)*front_end*lace*(.4+.5*rush))
    rgb *= live*s.light*surge*(1-.19*h.shine)
    # Hold the height of each call through its decay. Opposite tower answers in reflection.
    pitch = st["beam"] + .21*(h.pitch-.5) + tide
    main = side == st["side"]
    centre = np.where(main, pitch, -pitch if answer or second else pitch)
    radius = .145 + .17*h.level + .13*rush
    beam = stripe(y-centre, radius) * front
    core = (.35+.85*h.level+.38*np.exp(-h.since/s.span*4)) * (.32+.68*main)
    light(rgb, i, c["lamp"], beam*core*s.hero_light*live)
