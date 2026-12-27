"""Five butter-yellow spelling blocks. Each pass leaves another gap for a
turquoise handclap. Two paws bounce to the kick, the bass stretches a grass
green lead and a tail thumps behind. Bingo barrels through at the drop,
trailing a pink collar and five tumbling blocks. He doubles back on the
second run and bounds from floor to roof on the last."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Bingo Trippin' - Ben Colin Remix", "artist": "Peking Duk/Ben Colin", "bpm": 128.0, "seconds": 367}
SWATCHES = {"block": "#ffda21", "clap": "#00ffc2", "fur": "#ef5506",
            "ear": "#90300a", "biscuit": "#ffd891", "lead": "#74be06", "collar": "#ff0052"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    axis = np.argmin(abs(cube.xyz), axis=1)
    front = (axis!=2) & (z>0)
    face = np.flatnonzero(front)
    # One continuous playground, measured clockwise from the top centre.
    dist = np.where(axis==1, 1-.5*y, np.where(y>0, .5*abs(x), 2-.5*abs(x)))
    arc = (np.sign(x)*dist)[face].astype(np.float32)
    sky = np.flatnonzero(front & (axis==0) & (y>0))
    bin_id = np.clip(np.rint(x[sky]/.337).astype(int)+2, 0, 4)
    post = np.flatnonzero(axis==1)
    lawn = np.flatnonzero((axis!=1) & (y<0))
    u = np.where(axis==2, z, x)
    tail = np.flatnonzero((axis==0) & (z<0) & (y>0))
    hands = np.flatnonzero((y>0) & (axis==2))
    return dict(score=Score(), hero=Hero("stab", 310, 1080), face=face, arc=arc,
                grain=g.grain[face], sky=sky, bin=bin_id, gap=abs(x[sky]-.337*(bin_id-2)),
                lawn=lawn, grass=abs(u[lawn]), near=front[lawn], lace=cube.diagonals[lawn], knot=g.lane[lawn]>.76,
                tail=tail, x=x[tail], post=post, up=(y[post]+1)*.5, side=np.sign(x[post]),
                fore=z[post]>0, toe=g.lane[post].astype(np.float32), hands=hands,
                reach=(1-z[hands])*.5, fingers=g.lane[hands].astype(np.float32),
                t=0., age=9., k=9., sn=9., hand=1, index=-1, phrase=0, begin=0,
                hits=np.zeros(5, np.float32), slaps=np.zeros(5, np.float32))


def paint(rgb, i, hue, v):
    use = np.flatnonzero(v>.004)
    if use.size:
        light, ii = v[use].astype(np.float32), i[use]
        for k in range(3):
            rgb[ii, k] += hue[k]*light


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["hero"]
    s = a["score"].follow(f, h)
    db, e = f.dt/s.span, s.ear
    if f.discontinuity:
        a.update(t=0., age=9., k=9., sn=9., index=-1, phrase=0, begin=0, hand=1)
        a["hits"].fill(0)
        a["slaps"].fill(0)
    if s.drop:
        a.update(begin=e.beats, index=-1, age=9., t=0.)
    a["t"] += db
    t = a["t"]
    beat = e.beats-a["begin"]
    block, scene = beat//8, s.scene%4
    alive = min(1., 3.5*f.energy)
    rush = min(1., max(0., (11-s.since)/3))
    go = max(rush, s.drive)
    a["k"] += db
    a["sn"] += db
    a["age"] += db
    if e.kick or s.drop:
        a.update(k=0., hand=-a["hand"])
    clap = e.snap and a["sn"]>.91
    if clap:
        a["sn"] = 0.
    # A new spelling round after every five attacks. Leave an extra hole
    # every other round so that the audience can still read the pattern.
    a["hits"] *= np.exp(-db/.64)
    a["slaps"] *= np.exp(-db/.38)
    if (h.note or clap or (e.beat and a["age"]>.77)) and a["age"]>.30:
        if a["index"]==4:
            a["phrase"] += 1
        a["index"] = j = (a["index"]+1)%5
        a["hits"][j] = 1.
        a["age"] = 0.
    holes = (a["phrase"]//2)%6
    if clap:
        a["slaps"][max(0,a["index"])%max(1,holes)] = 1.
    # Brown tail visible above the table. A kick reverses the wag.
    wag = .58*np.sin(3.14*t+.74*e.rumble)
    d = abs(a["x"]-wag)
    paint(rgb, a["tail"], c["ear"], np.clip((.27-d)*12, 0, 1)*(.46+.49*go))
    paint(rgb, a["tail"], c["biscuit"], np.clip((.086-d)*31, 0, 1)*(.37+.36*e.thump))
    # The lead stretches until the buckle snaps back. Knotted ends stay
    # visible in the break while Bingo waits to be let off.
    i, x, near = a["lawn"], a["grass"], a["near"]
    end = .86-.36*e.rumble-.18*near
    lead = np.clip((x-end)*21, 0, 1)*(~a["lace"])*(near | a["knot"])
    paint(rgb, i, c["lead"], lead*(.23+.57*go)*(.40+.60*near))
    buckle = np.clip((.083-abs(x-end))*27, 0, 1)
    paint(rgb, i, c["collar"], buckle*(.21+.62*go)*(near | a["knot"]))
    # Paws hit at different heights. In a gallop a second pair follows
    # the first pair half a stride behind.
    i, y, toe = a["post"], a["up"], a["toe"]
    leg = (a["side"]==a["hand"])
    jump = np.maximum(0, 1-(a["k"]-.39-.12*(~leg))**2*5.8)
    pos = .16 + (.31+.24*leg)*jump + .072*toe
    if scene%2:
        pos = np.where(leg, 1-pos, pos)
    paw = np.clip((.108-abs(y-pos))*27, 0, 1)
    pad = np.clip((.051-abs(y-pos-.16))*52, 0, 1)
    paint(rgb, i, c["fur"], paw*(a["fore"] | (toe>.59))*(.16+.74*go)*(.43+.57*a["fore"]))
    paint(rgb, i, c["biscuit"], pad*go*a["fore"]*(.48+.51*a["fore"]))
    if block%2 or rush:
        paint(rgb, i, c["collar"], np.clip((.058-abs(y-1+pos))*42, 0, 1)*go*.71*a["fore"])
    # Two hands sweep in along the side rails and strike the front posts.
    palm = .84-1.29*a["sn"]
    pinch = np.clip((.153-abs(a["reach"]-palm+.13*a["fingers"]))*14, 0, 1)
    paint(rgb, a["hands"], c["clap"], pinch*(.27+.65*go))
    smack = np.clip((.09-abs(y-.78+.48*a["sn"]))*29, 0, 1)
    paint(rgb, i, c["clap"], smack*a["fore"]*(.41+.50*go))
    dim = min(1., .19+.097*s.togo)
    rgb *= alive*dim*s.light*(1-.16*h.level)
    # Play the syllables as chunky keys. The missing ones are struck flat
    # in turquoise. On the release each flies along its own ballistic arc.
    play = min(1., max(0., (s.storm-.55)*3))
    out = max(rush, play)
    i, j, d = a["sky"], a["bin"], a["gap"]
    hit = a["hits"][j]
    slap = np.maximum(a["slaps"][j], hit*(j<holes))
    key = np.clip((.115+.024*hit-d)*50, 0, 1)
    light = alive*s.hero_light*(.37+.63*dim)
    paint(rgb, i, c["block"], key*(j>=holes)*(.24+.93*hit)*(1-out)*light)
    paint(rgb, i, c["clap"], (d<.14)*slap*light*(1-.87*out))
    if out>.02:
        i, x = a["face"], a["arc"]
        stride = t%8
        reverse = -1 if (block//2+s.drops)%2==0 else 1
        centre = -.79+stride*.52
        if s.drops>=3:
            centre = 1.44-.95*np.cos(t*np.pi*.5)
        elif scene==2:
            centre = 1.55*np.sin(t*.785)
        # A bounding body, a collar, then floppy ears, with a torn fur outline.
        delta = abs(x*reverse-centre)
        delta = np.minimum(delta, 4-delta)
        fur = .29+.19*a["grain"]+.062*np.sin(t*6.28)
        body = np.clip((fur+.04-delta)*26, 0, 1)
        rgb[i] *= (1-.92*out*body)[:,None]
        paint(rgb, i, c["fur"], np.clip((fur-delta)*20, 0, 1)*out*light*1.16)
        collar = np.clip((.066-abs(delta-.215))*42, 0, 1)
        paint(rgb, i, c["collar"], collar*light*out)
        paint(rgb, i, c["biscuit"], (delta<.105)*light*out)
        for k in range(5):
            age = max(0.,stride-.31*k-.29)
            toss = (1-np.exp(-age*2.1))*min(1.,2*(8-stride))
            pos = (k-2)*.17 + toss*((k-2)*.58 + .35*np.sin(age*3.14+k))
            delta = abs(x-reverse*pos)
            dist = np.minimum(delta, 4-delta)
            width = .051+.027*abs(np.cos(4.71*age))
            tile = np.clip((width-dist)*49, 0, 1)
            accent = .57+.53*a["hits"][k]+.22*rush
            paint(rgb, i, c["block"] if k>=holes else c["clap"], tile*accent*out*light*(1-.92*body))
