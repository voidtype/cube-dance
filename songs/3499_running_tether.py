"""Follow You. An apricot runner follows a teal guide up the hills of the front frame.
Each sung attack pulls the cord tight. A sustained vowel carries them up a post.
Kicks leave warm strides beneath them, snares tug the far end of the rope.
On the first drop she overtakes and lanes unroll ahead. On the second they split
at the starting line and take opposite paths, touching hands twice a lap."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Follow You (feat. Danyka Nadeau)", "artist": "Au5, Danyka", "bpm": 128.0, "seconds": 260}
SWATCHES = {"runner": "#ff8731", "guide": "#00e0bd", "track": "#fa4810",
            "deep": "#008c97", "cord": "#ffefc2"}
KNOBS = {"stride": Knob(1, .45, 1.7), "slack": Knob(1, .42, 1.65)}
PADS = {"overtake": Pad("fire", "runner"), "split": Pad("toggle", "guide")}


def setup(cube):
    x, y, z = cube.xyz01.T*2-1
    side = cube.rails & (abs(x) > abs(z))
    # Four edges to a lap. Give all the lacing at a bend the same time of arrival.
    lap = np.where(cube.posts, np.where(x>0, 1+y*.5, 3-y*.5),
                   np.where(y>0, 2-x*.5, x*.5))
    corner = np.where(x>0, np.where(y>0, 1.5, .5), np.where(y>0, 2.5, 3.5))
    lap = np.where(cube.corners | side, corner, lap)
    front, back = [np.flatnonzero(~side & (z*sign>0)) for sign in (1,-1)]
    # Each rail has several parallel strips. Offset the outgoing lanes across them.
    lane = np.where(cube.posts, abs(x), abs(y)) > .92
    return dict(hero=Hero("voice", 365, 1100), score=Score(), front=front, back=back,
                near=lap[front], far=lap[back], parallel=lane[front]*np.float32(.38),
                sides=np.flatnonzero(side), left=x[side], top=y[side]>0, step=.5-.5*z[side],
                pos=-.42, gap=.31, age=9., kick=9., snap=9., push=0., turn=0.,
                low=0., start=0, shoe=1, tug=1, passage=99., held=0.)


def band(d, width):
    return np.clip((width-abs(d))*52+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",365,1100), pos=-.42, gap=.31, age=9., kick=9.,
                 snap=9., push=0., low=0., start=0, passage=99., held=0., turn=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, pos=0., gap=.18, push=.29)
    if s.drop or f.pad["overtake"].pressed:
        v["passage"] = 0.
    else:
        v["passage"] += b
    n = e.beats-v["start"]
    act = (n//32)%4
    answer = n//8%2
    race = max(0., min(1., (11-v["passage"])*.5))
    go = max(s.drive, race)
    split = bool((s.drops >= 2 and (act != 1 or answer) and go>.42) ^ f.pad["split"].active)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["age"] += b
    v["held"] = v["held"]+b if h.on else 0.
    if h.note:
        v["age"], v["push"] = 0., v["push"]+.105
    voice = max(np.exp(-v["age"]/.36), h.level)
    for name, hit, foot in (("kick", e.kick or s.drop, "shoe"), ("snap", e.snap, "tug")):
        v[name] = 0. if hit else v[name]+b
        if hit:
            v[foot] *= -1
    # Eased impulse for every stride. In the quiet they rock on the starting
    # straight until the singer takes them over the bend.
    if e.kick:
        v["push"] += .12*go
    push = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= push
    v["turn"] += b
    way = -1 if f.reverse else 1
    if not f.freeze:
        v["pos"] += (push+b*(.047+.14*go+.18*low*go+.18*race+
                              .19*(v["held"]>.38)+.07*(n//16%2)*go))*f.knob["stride"]
    p = v["pos"]
    lead = race or (s.drops and go>.45 and n//16%2 == 0)
    gap = (.28+.19*(1-voice)+.12*e.crack+.12*low)*f.knob["slack"]
    v["gap"] += ((-gap if lead else gap)-v["gap"])*(1-np.exp(-b/.26))
    q = -p if split else p+v["gap"]
    # The track can be seen in front of her feet only while she's running.
    i = v["front"]
    u = way*v["near"]
    a, g = (u-p+2)%4-2, (u-q+2)%4-2
    da, dg = abs(a), abs(g)
    face = np.maximum(band(a,.245+.09*go), band(g,.22+.095*go))
    road = (a+.11)%4
    reach = .18+.64*go+.49*low+1.25*race
    marks = (road*(3+answer)+v["parallel"]-.32*e.thump)%1
    path = (road<reach)*(marks<.29+.17*low+.12*race)*(.24+.38*go+.35*race)
    if act in (1,3):
        path *= .42+.58*((v["parallel"]>0) == bool(n%2))
    pool = c["track"]*path[:,None]+c["deep"]*(face*(.24+.13*low))[:,None]
    # Blocks launched from the near edges. The foot strike and the hand
    # pulling the cord back travel in opposite directions on different rails.
    i = v["sides"]
    x, top = v["left"], v["top"]
    step = v["step"]
    stamp = band(step-1.48*v["kick"]+.06, .17+.055*low)*(~top)
    yank = band(step+1.66*v["snap"]-.88,.19)*top
    stride = (step*(2+answer)-p*1.5+.5*(x>0))%1
    paint = (stride<.115+.16*low)*(.25+.45*low+.26*race)*go
    arms = c["track"]*(paint*(~top | (act==2) | (race>.1)))[:,None]
    arms += c["runner"]*(stamp*go*np.where(x*v["shoe"]>0,1.,.46))[:,None]
    arms += c["guide"]*((yank*np.where(x*v["tug"]>0,1.,.5)+
                           top*(stride>.89)*(.26+.6*e.air))*go)[:,None]
    rgb[i] = arms
    # On the far straight the bass stretches two shadows into long banners.
    i = v["back"]
    far = way*v["far"]
    for who, tone in ((p,"track"), (q,"deep")):
        echo = (far-(who if act!=2 else -who)+.4+2)%4-2
        shape = band(echo,.085+.175*low+.24*race)
        rgb[i] += c[tone]*(shape*go*(.42+.31*low+.3*race))[:,None]
    shade = s.light*(.24+.76*min(1., max(0.,s.togo/8)))*(1-.22*voice)

    rgb *= shade
    pool *= shade
    i = v["front"]
    # Teal and apricot pools have solid heads. Only one rail carries the
    # cord when loose. As the guide calls, the knot skates to the runner.
    if not split:
        d = v["gap"]
        cord = band(a-d*.5,abs(d)*.5)*np.where((v["parallel"]>0), .7, .08+.16*voice)
        knot = band(a-d*max(0.,1-2.6*v["age"]), .052)
        pool += c["cord"]*((cord*(.38+.28*voice)+knot*.58)*s.hero_light)[:,None]
    for distance, rel, name in ((dg, -g if split else g, "guide"), (da,a,"runner")):
        width = .073+.036*voice+.023*go
        tail = band(rel+.16,.17+.093*go)*(.33+.26*go)
        head = band(distance,width)
        strength = np.maximum(tail,head)
        pool = pool*(1-.92*head[:,None])+c[name]*(strength*s.hero_light)[:,None]
        pool += c["cord"]*(band(distance,.019+.017*voice)*voice*s.hero_light)[:,None]
    rgb[i] = pool
    rgb *= min(1., .11+3.5*f.energy)
