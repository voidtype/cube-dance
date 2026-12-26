"""Three piano knocks wind up a green sugar bottle on the front truss.
It swings down on the same hot pink head, which nods and asks for another
as the voice climbs the other post. The props table tips on the chorus,
then the bottles tumble in opposing pairs and the mint splinters bounce
off all four walls. The final bottle rings in place instead of breaking."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "...Baby One More Time", "artist": "Britney Spears", "bpm": 185.96, "seconds": 211}
SWATCHES = {"bottle": "#10dd3b", "mint": "#87ffcd", "label": "#efff78",
            "pop": "#ff137a", "berry": "#af095f"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.30).astype(np.float32).T
    # Unfold the roof beam and the right post into a bent runway.
    along = np.where(y > x, x-1, 1-y)
    front = np.flatnonzero((z > .82) & ((y > .82) | (x > .82)))
    hand = np.flatnonzero((x < -.82) & (z > .82))
    board = np.flatnonzero((y < -.82) & (z > -.82))
    posts = np.flatnonzero(a.post)
    column = (x[posts]<0).astype(int)+2*(z[posts]<0)
    # A chip has a launch speed, a lane and a ballistic path along each arm.
    chips = (a.grain > .61) | (np.cos(35*x+43*z+51*y) > .64)
    corner = np.sqrt((abs(x)-1)**2+(y+1)**2+(abs(z)-1)**2)
    side = np.where(x>0, 0., .42).astype(np.float32)
    return dict(score=Score(), keys=Hero("stab", 180, 740), voice=Hero("voice", 315, 1090),
                front=front, along=along[front], board=board, hand=hand, posts=posts,
                column=column, x=x, y=y, z=z, grain=a.grain, chips=chips,
                lane=a.lane.astype(np.float32), gap=corner, side=side,
                tick=9., snap=9., hit=9., step=0, smash=9., call=9.,
                count=0, grip=-1.46, key=-1.46, pitch=.5, bass=0., time=0.,
                load=0., bell=False, ring=9.)


def add(rgb, col, power, where=None):
    on = np.flatnonzero(power > .006)
    if on.size:
        idx = on if where is None else where[on]
        v = power[on].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += col[k]*v


def bottle(rgb, i, gap, lane, c, strength):
    """Broad base, paper band, narrow neck, then a glass lip."""
    body = (abs(gap+.07)<.27) | ((gap>.20) & (gap<.44) & (lane>.43))
    add(rgb, c["bottle"], body*strength, i)
    add(rgb, c["mint"], (((gap>-.34) & (gap<-.27)) | (abs(gap-.46)<.043))*strength*.89, i)
    add(rgb, c["label"], (abs(gap+.07)<.071)*strength*.93, i)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(keys=Hero("stab", 180, 740), voice=Hero("voice", 315, 1090),
                  tick=9., snap=9., hit=9., step=0, smash=9., call=9., count=0,
                  grip=-1.46, key=-1.46, pitch=.5, bass=0., time=0., load=0., bell=False, ring=9.)
    h = st["keys"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v = st["voice"].hear(f.audio, e, f.dt, s.span)
    live = min(1., f.energy*3.2)
    bang = np.clip((11-s.since)/3, 0, 1)
    go = max(s.drive, bang)
    solo = not s.drops and st["count"] < 2 and e.beats < 14
    scene = (s.scene+s.drops)%4
    block = int(s.since if s.drops else e.beats)//8 % 4
    if s.drop:
        st["time"] = 0.
    st["time"] += dt
    t = st["time"]
    st["tick"] = 0. if e.kick or s.drop else st["tick"]+dt
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.27))
    b = st["bass"]
    for key in ("smash", "hit", "call", "ring"):
        st[key] += dt
    if v.note:
        st["call"], st["pitch"] = 0., v.pitch
    st["load"] += (v.level-st["load"])*(1-np.exp(-dt/.22))
    track = f.track
    if track and track.remaining is not None and track.remaining < 10*s.span*(track.rate or 1.):
        st["bell"] = True
    # Three attacks pull the bottle over the lintel, increasing the fall
    # on each. A rest gives the stagehand time to start again.
    if h.note and st["hit"] > .32 and st["step"] < 3 and not st["bell"]:
        if st["hit"] > 4:
            st["step"] = 0
        st["step"] += 1
        st["key"] = (-.87, -.12, 1.38)[st["step"]-1]
        st["hit"] = 0.
    st["grip"] += (st["key"]-st["grip"])*(1-np.exp(-dt/.14))
    if s.drop or (st["step"] == 3 and st["hit"] > .21):
        st.update(smash=0., step=0, count=st["count"]+1, key=-1.46)
    if st["bell"]:
        st["grip"] = 1.14
        if h.note or e.snap:
            st["ring"] = 0.
    x, y, z, lane = st["x"], st["y"], st["z"], st["lane"]
    # The props shelf buckles on the bass. Two halves kick out, leaving
    # a hole which swaps from the centre to the ends every eight beats.
    i = st["board"]
    d = np.where(z[i] > .82, abs(x[i]), 2-z[i])
    shelf = abs(d-(.50+.24*np.sin(1.5*t))) if block < 2 else abs(d-1.04)
    add(rgb, c["berry"], (shelf < .21+.63*b)*(.42+.53*b), i)
    boot = abs(d-2.18*st["tick"]-.11)
    add(rgb, c["pop"], (boot < .39)*(.4+.59*go), i)
    add(rgb, c["label"], (boot < .073)*go*.71, i)
    # Hard head nods down then springs back on a damped rebound.
    age = st["smash"]
    nod = .24*np.sin(7*age)*np.exp(-age*2.4)
    i = st["front"]
    head = st["along"]-1.72-nod
    add(rgb, c["pop"], (abs(head)<.24+.13*b)*(.6+.39*go), i)
    add(rgb, c["label"], (abs(head+.18)<.054)*(.38+.58*np.exp(-age)), i)
    # Safety glass flies along three arms from the impact, then falls
    # back into the footlights. The snare kicks the loose chips up again.
    d = st["gap"]
    if not st["bell"]:
        launch = age-(st["side"]+.42*(z < 0))*(1 if scene%2 else .55)
        speed = 3.85+.91*lane
        flight = launch*(speed-2.67*launch)
        dust = np.clip((.37+.17*bang-abs(d-flight))*4, 0, 1)
        hit = (launch >= 0)*np.where((z > 0) & (x > 0), 1., .20+.68*go)
        add(rgb, c["mint"], dust*hit*st["chips"]*(.68+.08*bang))
        snap = st["snap"]
        ridge = abs(d-.27-snap*(3.4-2*snap))
        add(rgb, c["pop"], (ridge < .18)*(.24+.51*go)*(st["grain"]>.21))
        add(rgb, c["mint"], (ridge < .22)*go*st["chips"]*.37*(.23 if solo else 1.))
    # Bottles leave the table in waves. Later they fall neck-first on
    # alternating sides. The hat catches each cap as it goes by.
    i = st["posts"]
    col = st["column"]
    offsets = ((0,.52,.23,.77), (0,.16,.53,.69), (.5,0,0,.5), (.25,.75,0,.5))[scene]
    p = (t/(1.50 if block%2 else 2.)+np.take(offsets, col))%1
    rain = 1.32-2.84*p**1.65
    delta = rain-y[i]
    if s.drops >= 2 or block == 3:
        delta = np.where(col%2 == 1, -delta, delta)
    weight = np.where(col == 0, .47, .79)*go*(.33+.61*s.storm)
    if not st["bell"] and not solo:
        bottle(rgb, i, delta, lane[i], c, weight)
        add(rgb, c["mint"], (abs(delta-.52)<.10)*e.air*go, i)
    if bang > 0:
        # Toppling table, a broken line of bottles above the crowd.
        if s.drops % 2:
            row = (y > .83) & (z > -.82)
            pitch = (2.04*x+1.73*z+.67*t)%1
        else:
            row = ((y < -.83) | ((abs(x) > .80) & (y > .85))) & (z > -.82)
            pitch = (1.64*abs(x)-1.31*z-.71*t)%1
        add(rgb, c["bottle"], row*(pitch < .65)*bang*.64)
        add(rgb, c["label"], row*(pitch < .14)*bang*.59)
    # One more. A pink glove opens at the height of the vocal, then
    # reaches along the beam with each fresh syllable.
    i = st["hand"]
    lift = min(1., st["call"]*1.51)
    palm = y[i]-.76*st["pitch"]+.52-.74*lift
    add(rgb, c["pop"], (abs(palm)<.23+.27*st["load"])*(.43+.49*v.shine), i)
    add(rgb, c["berry"], (abs(palm+.52)<.16)*(.54+.42*go), i)
    pre = .27+.73*min(1., s.togo/8) if s.since > 12 else 1.
    rgb *= live*s.light*pre*(.80+.14*bang)*(1-.19*h.shine)
    i = st["front"]
    show = 1. if st["bell"] else np.clip((age-.14)*2.8, 0., 1.)
    bottle(rgb, i, st["along"]-st["grip"], lane[i], c,
           show*(.73+.30*h.level)*live*s.hero_light*pre**.5)
    # Bright dents in the cap count out the knocks even during the swing.
    if st["step"] and not st["bell"]:
        marks = abs(st["along"]+1.67-.35*(st["step"]-1)) < .13
        add(rgb, c["label"], marks*np.exp(-st["hit"]/.75)*live*s.hero_light, i)
    if st["bell"]:
        pulse = abs(abs(st["along"]-1.14)-1.7*st["ring"])
        add(rgb, c["mint"], (pulse < .13)*live, i)
