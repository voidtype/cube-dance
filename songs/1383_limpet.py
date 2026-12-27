"""One ribbed limpet holds fast on the right pier of No Matter What.
Each pitched attack opens a fiery eye in the shell. Sheets of bottle-green
water hammer it from four bearings, with the sub pulling out gravel beneath.
The first breaker roofs the pier over and drains in strands. Later breakers
collide from opposite directions. The limpet reappears one notch lower.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Matter What", "artist": "Mistabishi", "bpm": 173.74, "seconds": 393}
SWATCHES = {"pool": "#007364", "sea": "#3ab59b", "foam": "#a6ebcf",
            "ochre": "#ff5606", "chalk": "#ffe8bb"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    pier = np.flatnonzero(g.post & (x > 0) & (z > 0))
    rib = (x[pier]+z[pier]-1.54)*2.16
    # Wave normals have different slopes, but all pass through the shell.
    cuts = [(y+a*(x-.88)+b*(z-.88)).astype(np.float32)
            for a, b in ((.62,-.38), (-.82,.36), (.30,.85), (-.41,-.76))]
    base = np.flatnonzero(y < -.65)
    crest = np.flatnonzero(y > .62)
    posts = np.flatnonzero(g.post)
    return dict(hero=Hero("lead", 325, 960), score=Score(), g=g, cuts=cuts,
                x=x, y=y, z=z, pier=pier, rib=rib, clock=0., level=.35, count=0,
                base=base, crest=crest, posts=posts, sub=0., clap=9., kick=9.,
                bank=0, note=8., note_size=.5, flow=0., fizz=(g.grain>.38),
                weight=np.where(z > .65, 1., .49).astype(np.float32),
                gravel=(x[base]+.73*z[base]), foam=(x[crest]-.65*z[crest]),
                strand=(g.lane.astype(np.float32)-.5)*.52)


def sat(a):
    return np.clip(a, 0, 1)


def put(rgb, c, v, i=None):
    for k in range(3):
        if i is None:
            rgb[:, k] += v*c[k]
        else:
            rgb[i, k] += v*c[k]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["g"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., level=.35, sub=0., clap=9., kick=9., note=8., count=0, flow=0., bank=0)
    if s.drop:
        st.update(count=e.beats, flow=0.)
    if h.note:
        st["note_size"] = float(h.pitch)
    if e.snap:
        st["bank"] ^= 1
    for event, key in ((e.kick,"kick"), (e.snap,"clap"), (h.note,"note")):
        st[key] = 0. if event else st[key]+dt
    st["sub"] += float((e.rumble-st["sub"])*(1-np.exp(-dt*5.5)))
    sub = st["sub"]
    live = min(1., 3.6*f.energy)
    go = float(max(s.drive, min(1., (10-s.since)*.5)))
    n = e.beats-st["count"]
    bearing = (s.scene + s.drops + n//16%2*2)%4
    echo = n//8%2
    strong = float(sat((11-s.since)/3))
    st["clock"] += dt
    st["flow"] += dt*(.18 + .49*go + .19*sub)
    st["level"] += (.35-.115*min(5,s.drops)-st["level"])*min(1.,dt*.56)
    level = st["level"]
    timer = st["flow"]
    x, y, z = st["x"], st["y"], st["z"]
    # A groundswell tilts up to the rock, folds and retreats, never
    # disappearing behind the pier. A notch of shallow water at its back.
    surge = float(.78*np.sin(timer)+.24*np.sin(timer*2)) + .21*sub
    d = st["cuts"][bearing] - (level+surge)
    if echo:
        d = -d
    extent = .18 + .084*go + .053*sub
    body = sat((extent-np.abs(d))*12)
    rim = sat((.087-np.abs(d-extent+.045))*16)
    weight = st["weight"]
    put(rgb, c["sea"], body*weight*(.36+.36*go+.14*sub))
    put(rgb, c["foam"], rim*weight*(.27+.55*go)*st["fizz"])

    # Sub pulls two torn shelves of gravel through the foot of the pier.
    i = st["base"]
    low = np.abs(st["gravel"] - .48*float(np.sin(.45*timer)))
    bank = sat((.105+.235*sub-np.abs(low-.83))*9)
    bank *= (z[i] > -.48) | ((x[i] < 0) if echo else (x[i] > 0))
    put(rgb, c["pool"], bank*(.58+sub)*(.54+.46*go), i)
    # Kick displaces water up opposing pilings. Each backbeat tears a
    # strip of spray sideways along the ceiling, breaking up at its ends.
    i = st["posts"]
    age = st["kick"]
    if age < 1.55:
        r = y[i] + .88 - 2.36*age + .62*age**2 + .32*x[i]*(-1 if echo else 1)
        jet = sat((.32-np.abs(r))*9)*sat(1.65-age)
        put(rgb, c["sea"], jet*(.16+.85*go)*weight[i], i)
        put(rgb, c["foam"], jet*(r>.17)*go, i)
    i = st["crest"]
    age = st["clap"]
    if age < 1.4:
        a = st["foam"]*(1 if st["bank"] else -1)
        flight = sat((.36-np.abs(a+1.32-2.65*age))*6)
        chips = .32+.68*st["fizz"][i]
        put(rgb, c["foam"], flight*chips*(.15+.79*go)*weight[i]*sat(1.6-age), i)

    # First a curl that hooks over the roof, then the fall, drawn out
    # into rivulets. The second sea has a counterwave with a black seam.
    if s.since < 11:
        a = s.since
        head = 1.36-abs(a-1.55)*(.99 if a<1.55 else .6)
        fall = y+.34*x+.23*z+st["strand"]*min(1.,a/3) - head
        if s.drops >= 2:
            fall = np.minimum(np.abs(fall), np.abs(y-.5*x-.18*z-head))
        else:
            fall = np.abs(fall)
        wall = sat((.49-fall)*7)*sat((6-a)*.8)
        put(rgb, c["sea"], wall*weight*.86)
        put(rgb, c["foam"], wall*(fall>.28)*st["fizz"]*.84)
        drain = sat((.15-np.abs(st["cuts"][(bearing+1)%4]+.7*float(np.cos(a))))*12)
        put(rgb, c["foam"], drain*strong*.63)
    rgb *= live*s.light*(.64+.36*min(1.,s.opened/28) if not s.drops else 1.)*min(1.,.23+.095*max(0.,s.togo))*(.76+.23*strong)

    # The dark cutout around the limpet stays open through the smaller
    # waves. Taper outer chords more sharply to cut a conical profile.
    i = st["pier"]
    blink = float(np.exp(-st["note"]*4))
    tall = .335 + .16*float(h.level)+.16*blink
    r = np.abs(y[i]-level)/tall + st["rib"]*.45
    reveal = float(sat((s.since-1.6)*.65)) if s.drops else 1.
    rgb[i] *= (1-sat((1.37-r)*9)*reveal)[:,None]
    rib = sat((1.04-r)*15)
    rings = sat((.22-np.abs((r*3-.24*st["note_size"])%1-.5))*13)
    light = live*s.hero_light*reveal
    bands = .06+.94*sat((.36-np.abs((r*2.6-.12)%1-.5))*22)
    put(rgb, c["ochre"], bands*rib*light*(.85+.45*float(h.level)), i)
    put(rgb, c["chalk"], rib*light*(bands*rings*.66 + (r<.21+.35*blink)*(1.25*blink+.4)), i)
