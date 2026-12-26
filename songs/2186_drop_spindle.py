"""A boxwood drop spindle hanging from a strand of moonlight. Each clear synth
attack makes a knot in the thread. Rings in the wood slip backwards, then stand
still on the offbeat. The treadle hits the floor and the comb snaps shut above.
The first drop winds one long helix up through the whorl. Later drops ply two
opposite twists together, leaving just the knotted strand in the long break.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Strobe (Victor Ruiz Remix)", "artist": "", "bpm": 130.0, "seconds": 410}
SWATCHES = {"boxwood": "#ff900e", "heart": "#e23b03", "moon": "#d9faff",
            "twist": "#008eac", "shuttle": "#6fffe2"}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T/1.3
    j = np.flatnonzero(g.post)
    a = g.around[j].astype(np.float32)
    u = g.up[j].astype(np.float32)
    # Two outer faces of the front trusses hold the stationary thread.
    outside = z+abs(x)
    line = np.flatnonzero(g.post & (outside > outside[g.post].max()-.075))
    rims = []
    for top in (False, True):
        i = np.flatnonzero(cube.rails & (cube.top == top))
        rims.append((i, (4*g.around[i]).astype(np.float32), abs(x[i]), z[i]>.8))
    pins = np.flatnonzero(g.corner)
    return dict(score=Score(), hero=Hero("lead", 302, 568),
                posts=(j,u,a,z[j]>0, x[j]>0),
                line=(line, g.up[line], x[line]>0),
                rims=rims, pins=(pins, cube.top[pins], cube.diagonals[pins], x[pins]>0, z[pins]>0),
                age=0., tooth=0., note=.5, hand=False, strike=9., comb=9.,
                mark=0, knots=[], height=.77)


def strip(d, half):
    return np.clip(1+(half-abs(d))*86,0,1)


def wrap(a):
    return a-np.rint(a)


def add(rgb, i, tone, a):
    for k in range(3):
        rgb[i,k] += a*tone[k]


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        v.update(age=0., tooth=0., strike=9., comb=9., mark=0, knots=[], height=.77)
    if s.drop:
        v.update(age=0., mark=e.beats, height=.105)
    v["age"] += db
    t, p = v["age"], f.audio.beat
    n = e.beats-v["mark"]
    step = (n//8)%4
    scene = (s.scene+s.drops)%4
    double = s.drops>1 and scene!=3
    direction = 1 if step < 2 else -1
    slam = max(0., min(1., (13-s.since)/5))
    go = max(s.drive, slam)
    bass = min(1.,1.34*e.rumble)
    if h.note:
        v["hand"] = not v["hand"]
        v["note"] = h.pitch
        v["knots"] = [(0., h.pitch, v["hand"])] + v["knots"][:3]
    v["knots"] = [(a+db,b,d) for a,b,d in v["knots"] if a<2.8]
    v["strike"] = 0. if e.kick else v["strike"]+db
    v["comb"] = 0. if e.snap and (p<.35 or p>.86) else v["comb"]+db
    # Apparent reverse rotation comes from phase, never extinguishing the wood.
    v["tooth"] += db*direction*(.035+go*(.19,.04,-.09,.31)[step])
    turn = v["tooth"]+.046*np.sin(6.283*p)*go
    if s.since < 8:
        v["height"] = .105+.095*s.since
    else:
        target = .14+.66*(1-(max(0., t-8) % 64)/64)
        if s.togo<18:
            target = min(target, .1+.027*s.togo)
        v["height"] += (target-v["height"])*(1-np.exp(-db/1.6))
    y0 = v["height"]
    i,y,a,front,right = v["posts"]
    weight = .43+.57*front
    # A tilted spinning disc, with an engraved gap and a sharp lip.
    tilt = np.sin(6.283*(a-turn))
    d = y-y0-(.048+.066*go)*tilt
    width = .05+.05*go+.027*bass+.03*slam
    body = strip(d,width)*(1-strip(d+.021,.017))
    lip = strip(d-width,.028)
    add(rgb,i,c["heart"],body*(.52+.36*go)*weight)
    add(rgb,i,c["boxwood"],(lip+.52*body*(tilt*.5+.5))*weight)
    # The bass catches the loose end on the sixteenth before the kick.
    bite = max(0.,1-abs(p-.80)*5)*bass
    phase = a*direction + turn - t*(.20+.32*go) - .12*bite
    turns = (1.4,1.85,2.4,1.15)[scene]
    thread = strip(wrap(turns*y+phase),.052+.037*bass+.023*slam)
    if double or step==3:
        thread = np.maximum(thread, strip(wrap(turns*y-phase+.5),.053))
    add(rgb,i,c["twist"],thread*weight*(.65+.48*bass)*go)
    add(rgb,i,c["moon"],strip(wrap(turns*y+phase),.034+.024*slam)*go*weight*(.53+.47*slam))
    # The treadle and the comb work from opposite ends of the rails.
    i,u,x,front = v["rims"][0]
    k = min(1.,v["strike"]*1.7)
    foot = strip(wrap(u-.5+.37*direction*k),.087+.038*bass)
    if step%2:
        foot = strip(abs(wrap(u-.5))-.39*k,.088)
    add(rgb,i,c["boxwood"],foot*(.37+.63*front)*go*(1-.51*k))
    i,u,x,front = v["rims"][1]
    teeth = strip(wrap(3*u+turn),.132)
    snap = v["comb"]
    sweep = strip(abs(wrap(u-.5))-.43+.91*snap,.122)
    add(rgb,i,c["moon"],sweep*(.48+.45*front)*go)
    add(rgb,i,c["twist"],teeth*(.34+.55*e.air)*go)
    # The hat turns the crossed lacing into little alternating spokes.
    i,top,cross,right,front = v["pins"]
    off = min(1.,3*e.air)*max(0.,1-abs(p-.56)*4.6)
    spoke = (cross ^ right ^ bool(n%2))
    add(rgb,i,c["shuttle"],top*spoke*off*(.53+.47*front))
    add(rgb,i,c["heart"],(~top)*(~spoke)*go*(.38+.62*e.thump))
    rgb *= s.light*(1-.22*h.shine)
    # The lead ties a bright knot at a pitch-dependent height, then it
    # slides down to the whorl. Leave a single filament above it.
    i,y,right = v["line"]
    pair = (right == v["hand"])
    line = (y>y0)*(.19+.15*pair+.10*h.shine)*(1-.56*go)
    knots = np.zeros_like(y)
    for age, pitch, hand in v["knots"]:
        h0 = y0+(.95-y0)*(.42+.55*pitch)*max(0.,1-age/2.6)
        bead = strip(y-h0,.063+.047*pitch)*(right==hand)*np.exp(-age/1.25)
        knots = np.maximum(knots,bead)
    add(rgb,i,c["moon"],(line+knots)*s.hero_light)
    j,y,a,front,right = v["posts"]
    knot = strip(y-v["note"]*.54-.23,.087)*front*(right==v["hand"])
    add(rgb,j,c["shuttle"],knot*max(h.level,np.exp(-h.since/s.span*3.1))*s.hero_light)
    # Enlarge the last knot across the front of the truss in the break.
    add(rgb,j,c["twist"],strip(y-y0-.15,.085)*front*(right!=v["hand"])*(1-go)*s.hero_light)
    rgb *= (.26+.74*min(1.,3*f.energy))*(.35+.65*np.clip(s.togo/10,0,1))*(1+.22*slam)
