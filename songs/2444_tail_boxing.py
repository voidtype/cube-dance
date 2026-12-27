"""Two red kangaroos spar on the front uprights. Their ears cock to the hats,
their hindquarters squat on the bass and their tails brace along the side rails.
In the break they sit back and feint. At the drop two gold soles shoot across
the floor, buckling the other animal into a blue arc of flying grit. Next round
both kick at once and the shock runs back up the tails to the rafters."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bassline Kickin", "artist": "Pegboard Nerds", "bpm": 128.0, "seconds": 237}
SWATCHES = {"rust": "#ed3908", "hide": "#ff8128", "sole": "#ffe7a0",
            "bruise": "#102bff", "grit": "#55baff"}
KNOBS = {"reach": Knob(1., .55, 1.35), "spring": Knob(1., .25, 1.55)}
PADS = {"double kick": Pad("fire", "sole"), "southpaw": Pad("toggle", "bruise")}


def setup(cube):
    x, y, z = cube.xyz.T
    face = z > .94
    side = cube.rails & (abs(x) > .995)
    return dict(score=Score(), hero=Hero("bass", 50, 238),
                post=np.flatnonzero(cube.posts & face), back=np.flatnonzero(cube.posts & ~face),
                ears=np.flatnonzero(cube.corners & face & (y > 0)),
                heels=np.flatnonzero(cube.corners & face & (y < 0)),
                tail=np.flatnonzero(side & (y < 0)), dust=np.flatnonzero(side & (y > 0)),
                jaw=np.flatnonzero(cube.rails & ~side & face & (y > 0)),
                floor=np.flatnonzero(cube.rails & ~side & face & (y < 0)),
                hand=np.sign(x), outer=abs(x) > 1.14, depth=(1-z)*.5,
                x=x, y=y, high=y > 1.15, grain=cube.rng.random(cube.n).astype(np.float32),
                t=0., leg=9., fist=9., clap=9., attacker=-1, jab=1, twin=False,
                start=0, round=0, manual=9., hat=False)


def paint(rgb, i, col, a):
    j = np.flatnonzero(a > .015)
    rgb[i[j]] += a[j, None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(leg=9., fist=9., clap=9., manual=9., start=0, round=0, hero=Hero("bass", 50, 238))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["round"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["round"] = max(1, sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["start"]
    act = (s.scene + v["round"]) % 4
    switch = (-1 if f.pad["southpaw"].active else 1)*(-1 if n//8%2 else 1)
    boom = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, boom)
    v["t"] += dt
    for name in ("leg", "fist", "clap", "manual"):
        v[name] += dt
    manual = f.pad["double kick"].pressed
    if manual:
        v["manual"] = 0.
    if s.drop or manual or (e.kick or h.note) and v["leg"] > .43:
        v["leg"] = 0.
        v["attacker"] = switch * (-1 if (n//(2 if act == 1 else 1))%2 else 1)
        v["twin"] = manual or (s.drops > 0 and (act == 2 or v["round"]%2==0 and n%4<2 or n//16%2 and n%4 == 0))
    if e.snap:
        v["clap"] = 0.
    hat = .38 < f.audio.beat < .71 and e.air > .06
    if (hat and not v["hat"]) or e.snap:
        v["jab"] *= -1
        v["fist"] = 0.
    v["hat"] = hat
    t, k, a = v["t"], v["leg"], v["attacker"]
    twin, jab = v["twin"], v["fist"]
    force = max(go, float(v["manual"] < 1.2))
    mass = min(1., .63*e.rumble + .62*h.level)
    spring = f.knob["spring"]
    push = max(0., 1-k/1.08)
    wind = min(1., max(0., (14-s.togo)/12))
    hit = max(0., k-.24)
    bend = np.sin(7*hit)*np.exp(-2.7*hit)*spring*force
    slap = max(0., 1-v["clap"]/.91)
    # Tilt the head back, then displace successive parts of the belly
    # between inner and outer truss chords as the blow travels up it.
    i = v["post"]
    y, side, out = v["y"][i], v["hand"][i], v["outer"][i]
    struck = (side != a) | twin
    bounce = .11*np.sin(t*np.pi*(.48+.52*go)+side*1.3)
    hip = -.52 + bounce - .23*mass + .36*push*force
    head = .56 + bounce - .29*mass - .28*wind + .27*struck*bend
    bow = struck * bend * np.cos(y*2.9)
    lean = y+.11-.65*wind+2*bow
    body = (abs(y-hip)<.19+.105*mass) | ((y>hip)&(y<head)&(out == (lean>0)))
    face = abs(y-head)<.12+.045*h.level
    paint(rgb,i,c["rust"],body*(.51+.42*mass+.18*boom)*(~struck | out | (go>.5)))
    paint(rgb,i,c["hide"],face*(.65+.35*go))
    paint(rgb,i,c["sole"],((abs(y-head-.065)<.042)&~out)*.98)
    shock = struck * (abs(y+.91-2.65*hit)<.29+.25*boom) * force * (k<1.15)
    blue = struck & (shock>.12) & (hit>0 or boom>0)
    rgb[i[blue]] *= .04
    paint(rgb,i,c["bruise"],blue*1.2)
    paint(rgb,i,c["grit"],blue*(abs(y+.91-2.65*hit)<.11)*.96)
    i = v["ears"]
    tip = (v["hand"][i]==v["jab"]) | (boom>.1)
    paint(rgb,i,c["hide"],f.cube.diagonals[i]*tip*(.47+.5*max(0.,1-jab*2)))
    paint(rgb,i,c["bruise"],(~f.cube.diagonals[i])*(v["hand"][i]!=a)*max(0.,slap-.1)*go)
    # Tails, first tucked underneath, then supporting the entire weight.
    i = v["tail"]
    d = v["depth"][i]
    brace = (v["hand"][i]==a) | twin
    length = .14+.21*mass+.33*brace*push+.18*wind+.14*boom
    paint(rgb,i,c["rust"],(d<length)*(.55+.35*brace+.16*boom))
    paint(rgb,i,c["hide"],(abs(d-length)<.079)*(.5+.45*go))
    i = v["heels"]
    paint(rgb,i,c["hide"],(v["outer"][i] & ((v["hand"][i]==a) | twin))*(.09+.62*push+.15*mass))
    # Fists on two different rows. A snare swats both out together.
    i = v["jaw"]
    x = v["x"][i]*v["jab"]
    u = np.where(v["high"][i], x, -x)
    reach = min(1., jab*3.6)*max(0.,1.45-jab*1.85)*f.knob["reach"]
    glove = abs(u-.89+reach*(1.03+.46*go))
    paint(rgb,i,c["rust"],(glove<.27)*(.53+.47*go))
    paint(rgb,i,c["sole"],(glove<.155)*(.23+.73*max(slap, min(1.,e.air*3))))
    # Two long soles separated by a strip of darkness. On the double
    # kick they meet toe to toe and recoil to their starting corners.
    i = v["floor"]
    x = v["x"][i]
    limb = 1-abs(x) if twin else 1-a*x
    toe = (1.15 if twin else 1.87)*min(1.,k*2.85)*f.knob["reach"]*(.37+.63*force)
    gap = toe-limb
    paint(rgb,i,c["hide"],(gap>0)*(gap<.87)*push*(.55+.55*force))
    shoe = (abs(gap)<.18) | (abs(gap-.52)<.15)
    paint(rgb,i,c["sole"],shoe*min(1.,push*2.1)*(.55+.67*force))
    # Cobalt spray rebounds into the rear posts and blows overhead.
    for key in ("dust", "back"):
        i = v[key]
        d = v["depth"][i] if key=="dust" else (v["y"][i]+1)*.5
        side = (v["hand"][i]!=a) | twin
        q = d if (act!=3) == (key=="dust") else 1-d
        wave = abs(q-(hit*1.32-.03))
        fan = (wave<.135+.12*boom)*side*force*(hit>0)
        grit = abs(q-.95*slap+.22*v["grain"][i]) < .13
        paint(rgb,i,c["bruise"],np.maximum(fan,grit*slap*go)*(.68+.32*go))
        paint(rgb,i,c["grit"],(v["grain"][i]>.69)*np.maximum(fan*.78,grit*slap*go))
    rgb *= (.2+.8*min(1.,3*f.energy))*s.light*(1-.76*wind)*(.85+.25*boom)
