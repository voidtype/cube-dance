"""Faded. Stare at a cobalt dot in a black moat in the middle of the top beam.
The singer dilates the pupil and sends two blue rings through the soft peach,
mint and lilac spots round it. Each bar of staring erases a little more.
Blink on the drop and the dot jumps to a corner. The spots come back cut
out in negative, then slide apart like a double image on the second drop."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Faded (Extended Club Mix)", "artist": "Wolfgang Gartner/Marc Griffin",
        "bpm": 128.0, "seconds": 318}
SWATCHES = {"pupil": "#153aff", "glint": "#a5efff", "peach": "#ff925a",
            "mint": "#58ffb6", "lilac": "#c182ff", "brick": "#ff320c",
            "pink": "#ff008e", "lime": "#c4ff00"}
KNOBS = {"focus": Knob(.5), "dilate": Knob(1., .55, 1.65)}
PADS = {"blink": Pad("fire", "pupil"), "negative": Pad("toggle", "pink")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unroll each picture frame. Zero is the middle of the top.
    u, v = x / np.maximum(abs(x), abs(y)), y / np.maximum(abs(x), abs(y))
    p = np.where(abs(u) > abs(v), 1-np.sign(u)*v*.5 + (u<0)*2,
                 np.where(v>0, .5*u, 2-.5*u)) % 4
    frame = cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))
    front = frame & (z>0)
    rail = np.flatnonzero(~frame)
    return dict(score=Score(), hero=Hero("voice", 335, 850),
                frame=np.flatnonzero(frame), p=p[frame], front=front[frame],
                side=np.sign(x[frame]), top=y[frame]>0,
                rail=rail, z=z[rail], rail_top=y[rail]>0, right=x[rail]>0,
                beat=0, clock=0., blink=99., kick=9., snap=9., sidekick=1,
                rings=[], dot=0., size=0., print_rgb=np.zeros_like(cube.xyz,dtype=np.float32), bass=0., drops=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v["print_rgb"].fill(0)
        v.update(beat=0, clock=0., blink=99., kick=9., snap=9., rings=[],
                 dot=0., size=0., bass=0., drops=0, hero=Hero("voice",335,850))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    v["clock"] += db
    v["blink"] += db
    if s.drop:
        v["drops"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["drops"] = max(s.drops, sum(q.kind=="chorus" and
                (not j or phrases[j-1].kind!="chorus") for j,q in enumerate(phrases)
                if q.time <= (f.track.elapsed or 0)))
    drops = v["drops"]
    if s.drop or f.pad["blink"].pressed:
        v.update(blink=0., beat=e.beats, dot=.5 if drops%2 else 2.5, rings=[])
    n = e.beats-v["beat"]
    act = (n//32+drops)%4
    flip = 1 if n//8%2 else -1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["sidekick"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-db/.17))
    k, a, bass = v["kick"], v["snap"], v["bass"]
    bloom = min(1.,max(0.,(10-v["blink"])/2))
    go = max(s.drive,bloom)
    sharp = bloom>0 or (s.drops>0 and s.storm>.65 and s.calm<3)
    if not sharp and v["blink"]>12:
        v["dot"] = 0.
    elif sharp and n%16==0 and e.beat and n>0:
        v["dot"] = (v["dot"] + (1 if act%2 else -1))%4
    inverse = sharp != f.pad["negative"].active
    palette = ("pink","lime","brick") if inverse else ("peach","mint","lilac")
    eye = v["dot"]
    double = sharp and drops>=2
    if h.note or v["blink"]==0:
        v["rings"] = v["rings"][-2:] + [[0., eye, .55+.76*h.pitch]]
        v["size"] = 1.
    v["size"] = max(v["size"]*np.exp(-db/.34), h.level*.66)
    # Every fourth bar loses pigment. In the last eight beats even the
    # negative disappears, leaving the stare alone above the crowd.
    stare = (1-.13*((n//4)%6)) if not sharp else (1-.09*((n//4)%8))
    stare = max(stare,bloom)*min(1., max(0.,s.togo/9))
    i, p, front = v["frame"], v["p"], v["front"]
    back = ~front
    # Bass moves the two halves apart. Kick lifts the lower pair, snap
    # shears the upper pair sideways, then the soft edges settle again.
    push = .25*max(0.,1-k*1.4)**2
    shear = .17*v["sidekick"]*max(0.,1-a*1.6)
    shift = np.where(v["top"], shear, push*v["side"])
    shift += v["side"]*(.21*bass-.09)*flip
    shift += .07*np.sin(v["clock"]*.66+p*3)
    if act==2:
        shift += .23*np.sin(v["clock"]*1.5)*v["side"]
    elif act==3:
        shift += .19*flip*np.cos(v["clock"]*.8)
    density = 2 if n//16%2 or double else 1
    u = (p+shift*go+.25*back+.25)*density
    cell = np.floor(u).astype(int)%(4*density)
    gap = abs(u-np.floor(u)-.5)
    if double:
        gap = abs(gap-(.12+.08*np.sin(v["clock"]*1.57)))
    rad = (.127+.068*go+.062*bass+.045*bloom)*(.52+.48*stare)
    if double:
        rad *= .43
    feather = (.033 if inverse else .20)*(1.35-.95*f.knob["focus"])
    patch = np.clip((rad-gap)/feather+.42,0,1)
    intensity = (.32+.40*go+.28*bloom)*(.41+.59*stare)
    colour = np.stack([c[key] for key in palette])
    weight = np.where(front,1.,(.34+.14*(act==1))*go*((cell+flip+act)%3==0))
    rgb[i] = colour[(cell+act+back)%3]*(patch*weight*intensity)[:,None]

    # The short edges show the speed of the blink. Kick prints forwards,
    # clap retreats, offbeat hats leave a thin extra image at the top.
    j,z = v["rail"],v["z"]
    top = v["rail_top"]
    speed = z*flip
    q = np.where(top, speed-1.02+a*3.3, speed+1.02-k*2.8)
    mark = np.clip((.29+.10*go-abs(q))*10,0,1)
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,3*e.air)
    ghost = (abs(z-.48)<.14)*top*hat
    rgb[j] += (mark*go*.68)[:,None]*c[palette[1]]
    rgb[j] += (ghost*.56)[:,None]*c["glint"]
    if bloom:
        trail = abs(z-.62*np.cos(np.pi*v["blink"]+v["right"]*np.pi))
        rgb[j] += ((trail<.22)*bloom)[:,None]*c[palette[0]]
    # Give the pigment a short exposure while leaving the pupil sharp.
    paper = v["print_rgb"]
    paper += (rgb-paper)*(1-np.exp(-db/(.026 if s.since<.25 else .105)))
    rgb[:] = paper
    rgb *= s.light*(.14+.86*min(1.,s.togo/8))*(1-.24*v["size"]*(1-bloom))

    # A fresh pair of coloured afterimages on each syllable, disappearing
    # as they approach the opposite beam. The fixation point never drifts.
    power = s.hero_light
    for ring in v["rings"]:
        ring[0] += db
        age, origin, velocity = ring
        r = abs((p-origin+2)%4-2)
        d = r-.13-age*velocity
        ink = np.clip((.08-abs(d))*32,0,1)*front*max(0.,1-age/1.72)
        lit = np.flatnonzero(ink>.01)
        rgb[i[lit]] += (ink[lit]*power)[:,None]*c["pupil"]
    v["rings"] = [r for r in v["rings"] if r[0]<1.72]
    r = abs((p-eye+2)%4-2)
    if double:
        r = np.minimum(r,2-r)
    iris = (.067+.066*v["size"]+.045*bloom)*f.knob["dilate"]
    dark = front & (r<iris+.105)
    rgb[i[dark]] = 0
    rgb[i[front & (r<iris)]] = c["pupil"]*power
    rgb[i[front & (r<iris*.23)]] = c["glint"]*power*(.55+.45*v["size"])
    rgb *= min(1.,.16+3*f.energy)
