"""Eleven friends behind one skinny pink bedroom door. A new outfit squeezes in
each bar. The voice rattles the latch, grey slippers climb the back stairs.
The door flies open and everybody falls into a heap, rolls and bounces to their feet.
The next party dances in pairs, then the whole row does a high kick."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Girls Just Want to Have Fun", "artist": "Cyndi Lauper", "bpm": 120.8, "seconds": 236}
SWATCHES = {"door": "#ff0068", "skirt": "#ff4c00", "sleeve": "#00ecd4",
            "boot": "#ffd514", "socks": "#ffe3f1", "dad": "#8790a1"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # Unfold the three-sided dance floor. Zero is the centre of the threshold.
    side = np.isin(g.edge, (3, 7, 9, 11)) & ~g.corner
    floor = np.flatnonzero((z > .5) & ~side & (cube.posts | (y < .5) | g.corner))
    along = np.where(cube.posts | g.corner, np.sign(x-.5)*(.5+y), x-.5)
    roof = np.flatnonzero((z > .5) & cube.rails & ~side & (y > .5))
    room = np.flatnonzero(side)
    stair = np.flatnonzero(cube.posts & (z < .5) & (x > .5))
    return dict(hero=Hero("voice", 510, 1160), score=Score(), floor=floor, along=along[floor],
                roof=roof, x=x[roof]-.5, room=room, depth=z[room], top=y[room]>.5,
                right=x[room]>.5, stair=stair, y=y[stair], lace=cube.diagonals[floor],
                post=cube.posts[floor], lane=g.lane[floor], outer=(z[floor] > .95), number=np.arange(11),
                last=np.zeros((cube.n, 3), np.float32),
                kick=9., clap=9., note=9., step=0, clock=0., star=0, origin=0, verse=0,
                dresses=("sleeve","boot","door","skirt","sleeve","door","boot","sleeve","skirt","door","boot"))


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w["last"].fill(0)
        w.update(kick=9., clap=9., note=9., step=0, clock=0., star=0, origin=0, verse=0)
    if s.drop:
        w.update(origin=e.beats, step=0, clock=0.)
    party = s.since < 16 or (s.drops and s.storm > .64)
    if party:
        w["verse"] = e.beats
    count = min(11, 3 + max(0, e.beats-w["verse"])//4)
    w["clock"] += dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["clap"] = 0. if e.snap else w["clap"]+dt
    w["note"] = 0. if h.note else w["note"]+dt
    if h.note:
        w["star"] = (w["star"]+1+int((count-1)*min(.99, h.pitch))) % (11 if party else count)
    if e.beat:
        w["step"] = (w["step"]+1) % 12
    n, t = e.beats-w["origin"], w["clock"]
    reply, mirror = n//8 % 2, (n//16+s.drops) % 2
    style = (s.scene+s.drops-1) % 3
    opening = max(0., min(1., (12-s.since)/3))
    hot = max(s.drive, opening, min(1., e.voice*1.4))
    live = min(1., 4*f.energy)
    wind = .34+.66*min(1., max(0., s.togo/8))
    gain = live*s.light*wind
    heel = float(np.exp(-3.4*w["kick"]))
    clap = float(np.exp(-3*w["clap"]))
    call = max(h.level, float(np.exp(-3*w["note"])))
    row, a = w["floor"], w["along"]
    sign = -1 if mirror else 1
    # The grey footsteps climb a single rear post, alternating short and long.
    if not party:
        shoe = abs(w["y"]-(.13+.067*w["step"]))
        rgb[w["stair"][shoe < .062+.025*(n%2)]] += c["dad"]*(gain*.64)
        # Door jamb, narrowing to a slit on the side she's squeezed up against.
        jamb = (a*sign < -.5) & (w["outer"] | (w["lane"] < .24+.18*heel)) & (w["post"] | w["lace"])
        rgb[row[jamb]] += c["door"]*(.73+.17*heel)*gain
        rgb[row[abs(a*sign+.86+.24*h.pitch) < .075+.06*call]] += c["boot"]*live*s.hero_light

    # Coloured blocks file along the four depth rails. Bass presses them
    # towards the door. The snare sends the sleeves out in the opposite direction.
    d = w["depth"]
    pos = (d-.5)*4.2+2.5 + (.38*e.rumble-.23*clap)*np.where(w["top"], -1, 1)
    cell = np.floor(pos).astype(int)
    which = (cell*2 + w["right"] + 4*w["top"] + 2*reply) % 11
    width = .32+.105*hot+.16*opening
    clothes = (abs(pos-cell-.5) < width*.5) & (which < (11 if party else count))
    clothes &= (w["top"] == bool(reply)) | (w["right"] == bool(mirror)) | (opening > .1)
    colours = np.array([c[name] for name in w["dresses"]])
    intensity = .35+.28*hot+.24*opening+.22*np.where(w["top"], clap, e.rumble)
    rgb[w["room"][clothes]] += colours[which[clothes]]*(gain*intensity[clothes,None])

    # The hook throws the two halves of the pink lintel apart. Clapping hands
    # meet in the gap. On the second phrase they swap directions.
    x, roof = w["x"], w["roof"]
    reach = .082+.235*call
    pull = min(1., w["note"]*2.7)
    centre = .09+.32*(pull if reply else 1-pull)
    door = abs(abs(x)-centre)
    rgb[roof[door < reach*.6]] += c["door"]*(.62+.58*call)*live*s.hero_light
    rim = abs(door-reach*.6)
    rgb[roof[rim < .034+.022*call]] += c["socks"]*live*s.hero_light*(.48+.69*call)
    hands = abs(abs(x)-(.4-.35*clap)) < .039+.083*clap
    rgb[roof[hands]] += c["sleeve"]*clap*gain
    # A clap kicks both upper corners out like elbows.
    elbows = (abs(a) > 1.43-.18*clap) & w["lace"]
    rgb[row[elbows]] += c["sleeve"]*gain*clap*.67
    if party and opening:
        rgb[roof[abs(x) > .18]] += c["door"]*gain*opening*.78

    # Eleven separate bodies. Each gets a staggered fall, a small rebound
    # and a turn on the floor before the line reforms up the jambs.
    i = w["number"]
    base = (i-5)*.246
    if party:
        age = np.maximum(0., s.since-.088*abs(i-5)-.044*(i%2))
        land = np.clip(age/1.18, 0, 1)
        getup = np.clip((age-2.25)/1.5, 0, 1)
        fall = (1-land**2)+getup**2*(3-2*getup)
        roll = .28*np.sin(age*3.4)*np.minimum(land, 1-getup)
        bounce = np.maximum(0., np.sin((age-1.18)*5.7))*np.exp(-2*abs(age-1.18))
        place = base*(.47+.53*fall+.21*bounce)+roll
        group = i if style == 0 else i//2 if style == 1 else abs(i-5)
        hop = np.sin(group*(1.14 if style != 2 else .54)+t*2.9)
        leap = (.055*hop+.155*heel*((group+n)%2-.5)+.125*clap*np.sign(base))*hot
        place = sign*(place+leap*getup)
        size = (.061+.023*e.rumble+.014*opening)*(.47+.53*fall)
        shown = 11
    else:
        # A crowded line grows out of the gap at the foot of the door.
        place = sign*(1.31-(i+.5)*1.82/count + .055*np.sin(t*2.5+i)+.12*heel)
        size = np.full(11, (.49+.16*e.rumble+.09*heel)/count)
        shown = count
    star = w["star"] % shown
    for j in range(shown):
        gap = a - float(place[j])
        solo = j == star
        half = float(size[j])*(1+.53*solo*call)
        body = (abs(gap) < half) & (w["post"] | w["lace"] | (abs(a) < .49) | (opening > 0) | solo)
        depth = .66+.25*hot+.27*opening+.21*heel
        rgb[row[body]] += colours[j]*depth*gain*(1-.23*h.shine*(not solo))
        if solo or (party and (j+n)%3 == 0):
            sock = abs(gap+sign*half*.79) < .018+.027*solo*call
            rgb[row[sock]] += c["socks"]*live*s.hero_light*(.32+.8*solo*call+.34*clap)

    # Let colours change immediately, retaining a little of the previous
    # block as it leaves. This softens rapid changes on the offbeats.
    old = w["last"]
    rgb *= .66
    rgb += old*.34
    old[:] = rgb
