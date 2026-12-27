"""Something Like. Tangerine rackets scoop a white shuttle between mint sidelines.
It rockets off the strings, almost stops, then drifts down to the waiting racket.
The kick plants a foot, hats tick off points and the bass pulls the net sideways.
At the drop seven shuttles smash through without slowing. In the rematch the
returns cross them in midair, feathers trailing from both ends of the court.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Something Like", "artist": "GTA", "bpm": 130.0, "seconds": 256}
SWATCHES = {"mint": "#35fca0", "court": "#008956", "rim": "#ff5904",
            "cork": "#ffcf68", "feather": "#fafff8"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x, g.y, g.z
    base = (y<0) & ~g.post
    floor = np.flatnonzero(base & (z>.24))
    arc = np.flatnonzero(~base & (z>.69))
    sides = np.flatnonzero((cube.rails & (abs(x)>.74) & (y>0) & (z<.69)) |
                           (g.post & (z<0)))
    # Unroll the top of the frame from one racket to the other. Smooth the bends
    # just enough for the nose of a shuttle to sweep across the corner lacing.
    u = np.sign(x[arc])*(abs(x[arc])+1-y[arc])
    return dict(score=Score(), hero=Hero("lead", 520, 1210), arc=arc,
                path=u, side=np.sign(u), front=z[arc]>.88, high=g.corner[arc],
                strings=cube.diagonals[arc], grain=g.grain[arc],
                floor=floor, x=x[floor], z=z[floor], mesh=cube.diagonals[floor],
                sides=sides, far=(1-z[sides])+(1-y[sides]), right=x[sides]>0,
                time=0., foot=9., bat=9., hat=9., breath=0., turn=1,
                age=0., duration=2., pos=-1.9, aim=1.9, origin=-1.9,
                start=0, note=0, strokes=0, direction=1, lift=0., air=0.)


def bar(d, r):
    return np.clip((r-np.abs(d))*27+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(foot=9., bat=9., hat=9., breath=0., turn=1, age=0., duration=2.,
                  pos=-1.9, aim=1.9, origin=-1.9, start=0, note=0, strokes=0,
                  direction=1, lift=0., air=0.)
    if s.drop:
        st.update(start=e.beats, strokes=0, age=0., duration=.93,
                  origin=-2.3, pos=-2.3, aim=2.3, direction=1, bat=0.)
    n = e.beats-st["start"]
    answer, change = n//8%2, n//16%2
    scene = s.scene%4
    fast = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive, .71*e.drive, fast)
    live = min(1., 3.7*f.energy)
    light = live*s.light*(.33+.67*min(1.,max(0.,s.togo/8)))*(1.+.22*fast)
    st["time"] += dt
    st["age"] += dt
    st["bat"] += dt
    st["hat"] += dt
    st["foot"] += dt
    st["breath"] += (e.rumble-st["breath"])*(1.-np.exp(-dt/.15))
    bass = min(1.,st["breath"])
    st["lift"] *= np.exp(-dt/.26)
    if h.note:
        st["note"] += 1
        st["lift"] = 1.
    if e.kick or s.drop:
        st["foot"] = 0.
        st["turn"] *= -1
    if (e.air > st["air"]+.033 and st["hat"]>.21) or (e.beat and e.air>.11):
        st["hat"] = 0.
    st["air"] = e.air
    # A sharp return can interrupt a float. Each note flicks the skirt open,
    # including the little grace notes that come too close to change ends.
    flight = st["age"]/st["duration"]
    if s.since > 1.1 and ((e.snap and flight>.37) or (h.note and flight>.52)
                          or (e.beat and flight>=.95 and e.rumble>.23)):
        direction = -1 if st["pos"]>0 else 1
        st.update(age=0., bat=0., strokes=st["strokes"]+1, origin=st["pos"],
                  direction=direction, aim=direction*(2.26-.78*h.pitch),
                  duration=(2.75-1.7*go)*(.79 if answer else 1.))
        flight = 0.
    t = min(1.,flight)
    travel = t if fast else .77*(1.-(1.-t)**4)+.23*t*t
    p = st["origin"]+(st["aim"]-st["origin"])*travel
    st["pos"] = p
    direction, bat, foot = st["direction"], st["bat"], st["foot"]
    u, side = st["path"], st["side"]

    # Footwork. A pair of shoes with hard soles, sliding in and stopping
    # either side of a net which bends towards the serving player.
    x,z = st["x"], st["z"]
    offset = st["turn"]*(.22+.48*bass)*(-1 if change else 1)
    net = abs(x-offset+.18*(1-z))
    mesh = ((x*5.5-.24*st["note"])%1.<.45) & (z>.72)
    floor = c["court"]*((net<.6)*(.18+.76*mesh))[:,None]
    floor += c["mint"]*(bar(net,.10+.17*bass)*(.53+.4*bass))[:,None]
    active = x*st["turn"]>0
    slide = .92-.37*min(1.,1.8*foot)
    shoe = bar(abs(x)-slide,.17+.065*go)*(~st["mesh"])
    sole = (.25+.51*np.exp(-foot/.51))*(.48+.52*active)
    floor += c["rim"]*(shoe*sole*go)[:,None]
    studs = (abs(x)>.77) & st["mesh"]
    floor += c["mint"]*(studs*(.16+.47*np.exp(-st["hat"]/.23))*(.5+.5*active))[:,None]
    if fast:
        # The net ripples out from the middle under the weight of the volley.
        wave = bar(abs(x)-(.49+.28*np.sin(np.pi*s.since)),.18)
        floor += c["mint"]*(wave*.58*fast)[:,None]
    rgb[st["floor"]] += floor*light

    # Racket hoops are the two intersections of a ring with each post.
    # The serving hoop snaps up, the receiver opens around the landing spot.
    serve = side != direction
    swing = max(0.,1.-bat/1.03)**2
    centre = np.where(serve, 2.32-1.15*swing, abs(st["aim"])+.22*(1.-t))
    if scene == 2:
        centre -= .48*bass
    distance = abs(u)-centre
    radius = .28+.16*bass+.115*answer
    hoop = bar(abs(distance)-radius,.082+.064*go)
    strings = (abs(distance)<radius)*(.12+.34*st["front"])*swing*serve
    hoop *= .56+.39*np.where(serve,swing,t)
    line = (abs(u) > 1.18) & ~st["front"] & (abs(distance)>.23)
    move = c["court"]*(line*(.12+.34*go))[:,None]
    move += c["rim"]*(hoop+strings)[:,None]
    snap = bar(abs(u)-(1.06+.92*bat),.23)*max(0.,1.-bat)*go
    move += c["mint"]*(snap*(.66+.34*serve))[:,None]
    # A broken white tape for the hats and mint marks keeping score.
    ticks = (abs(u)<.79) & ((u*5+.5*answer)%1<.34)
    score = (side == (1 if st["strokes"]%2 else -1)) | (go>.75)
    move += c["mint"]*(ticks*(.17+.46*np.exp(-st["hat"]/.25))*(1-fast))[:,None]
    move += c["mint"]*(st["strings"]*score*(.34+.26*e.air))[:,None]
    move += c["rim"]*((st["high"] & ~st["strings"] & ~score)*.38)[:,None]

    # Keep the nose distinct from the trailing comb, which opens on the riff.
    d = (p-u)*direction
    spread = .53+.34*st["lift"]+.27*h.level
    ribs = (d>.13) & (d<spread) & ((d*6.4)%1<.59)
    feathers = ribs*(.27+.59*st["front"]) + bar(d-spread,.046)*.73
    nose = bar(d,.13+.055*st["lift"])
    if s.since < 7.:
        # Six more through the same gap. Later volleys come from opposite ends.
        # Stagger the six impacts so that separate feather fans stay legible.
        for j in range(1,7):
            age = s.since-j*.89
            if not 0. <= age <= 1.56:
                continue
            way = -1 if s.drops >= 2 and j%2 else 1
            gap = -2.54+4.1*age-way*u
            nose = np.maximum(nose,bar(gap,.16)*.84)
            fan = (gap>.23) & (gap<1.04)
            feathers += fan*(.25+.49*(st["grain"]>.53))
        # The rackets turn broadside, revealing their orange strings.
        frame = (abs(u)>1.18) & (abs(u)<2.43) & (abs(distance)<radius)
        move += c["rim"]*(frame*(.51+.29*st["front"])*fast)[:,None]
    if scene in (1,3) and go>.4:
        feathers += bar(u+p,.19)*go*.56
    burst = bar(abs(u)-1.05,.42)*st["grain"]**2*max(0.,1.-bat*1.4)
    move *= (1.-.82*np.minimum(1.,nose+feathers))[:,None]
    rgb[st["arc"]] += move*light
    rgb[st["arc"]] += (c["feather"]*(feathers+burst)[:,None] +
                       c["cork"]*(nose*1.16)[:,None])*s.hero_light*live

    # The feathers that miss the court tumble away from the audience.
    drift = (st["far"]-.88*st["time"]-.55*st["right"])%1.6
    flecks = (drift < .13+.11*go) | ((drift>.47)&(drift<.54))
    rgb[st["sides"]] += c["mint"]*(flecks*(.18+.26*e.crack)*light*go)[:,None]
