"""Dawn in a monarch roost. Folded wings hang like dead leaves in blue shade.
The first copper ray climbs the right post, then warms the other branches.
A syllable opens two great spotted wings facing the crowd. On the downbeat
the whole roost opens and takes off. Later flights split, bank in pairs,
pour back down to the roots and rise through each other at the last dawn."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Dawn - feat. S.Y.F.", "artist": "Pete Tong", "bpm": 120.0, "seconds": 480}
SWATCHES = {"shade": "#2862d7", "husk": "#a03d0f", "copper": "#ff3902",
            "gold": "#ffac10", "spot": "#fff1be"}
KNOBS = {"Wingspan": Knob(1, .55, 1.32), "Breeze": Knob(1, .2, 2.2)}
PADS = {"Take off": Pad("fire", "gold"), "Fold": Pad("hold", "shade")}


def setup(cube):
    i = np.concatenate(cube.paths)
    x, y, z = cube.xyz[i].T
    axis = np.repeat(np.arange(12)//4, [len(q) for q in cube.paths])
    u = np.choose(axis, [x, y, z]).astype(np.float32)
    side = np.sign(x)
    front = (axis != 2) & (z > 0)
    post = axis == 1
    top = ~post & (y > 0)
    # Each branch gets its own pair of insects, with small differences
    # between the two strips facing the crowd, as on a folded hindwing.
    phase = np.repeat(cube.rng.uniform(0, 6, 12), [len(q) for q in cube.paths])
    reach = ((1.3-x)*.28 + (1.3-z)*.13 + (1.3+y)*.05).astype(np.float32)
    lace = np.flatnonzero(cube.diagonals)
    a,b,d = cube.xyz[lace].T
    return dict(score=Score(), hero=Hero("voice", 290, 980), i=i, u=u, side=side,
                front=front, post=post, top=top, foot=~post & ~top, phase=phase.astype(np.float32),
                reach=reach, depth=np.where(front, 1., np.where(z<-.8,.49,.68)).astype(np.float32),
                lace=lace, high=b>0, east=a>0, near=d>0,
                clock=0., wind=0., warm=0., kick=9., snap=9., pitch=.5,
                flight=99., note=9., syllable=0, base=0)


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,980), kick=9., snap=9., flight=99., note=9.,
                 base=0, clock=0., wind=0., warm=0., syllable=0, pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["Take off"].pressed:
        v.update(flight=0., base=e.beats, wind=0.)
    else:
        v["flight"] += b
    if h.note:
        v.update(syllable=v["syllable"]+1, note=0., pitch=h.pitch)
    else:
        v["note"] += b
    n = e.beats-v["base"]
    act = (s.scene + max(0,s.drops-1))%3
    flight = v["flight"]
    flock = min(1.,max(0.,(11-flight)/3))
    go = max(s.drive, flock)
    t = v["clock"]
    v["wind"] += b*(.055+.32*go+.21*e.rumble)*f.knob["Breeze"]
    alive = min(1., .2+3*f.energy)
    warm = min(1., .07+s.opened/165+e.lift) if not s.drops else max(.14,go,e.lift)
    v["warm"] += (warm-v["warm"])*(1-np.exp(-b/4))
    i,u,side,post,top = v["i"],v["u"],v["side"],v["post"],v["top"]
    front = v["front"]
    sun = np.clip((max(v["warm"],flock)*1.22-v["reach"])*5,0,1)
    # A kick shakes the roots, a clap opens the canopy from the middle.
    root = np.abs(np.abs(u)-min(1.3,1.65*v["kick"]))
    clap = np.abs(np.abs(u)-min(1.35,1.95*v["snap"]))
    heel = v["foot"]*(root<.32)*max(0.,1.-v["kick"])
    rustle = top*(clap<.27)*max(0.,1.-v["snap"])
    wing = f.knob["Wingspan"]
    fold = f.pad["Fold"].held
    # The roost. First the insects barely shiver. In flight they lift off
    # their branch in a staggered wave, with a second brood flying against it.
    phase = v["phase"]
    flap = .5+.5*np.cos(phase+3.35*v["wind"]+2.4*u)
    if act == 0:
        way = 1.
    elif act == 1:
        way = side
    else:
        way = np.where(front,1.,-1.) * (-1 if n//8%2 else 1)
    free = max(flock, s.storm*go if s.drops else 0.)
    shift = (.045+.065*go)*np.sin(phase+v["wind"]*2)
    shift += free*way*.62*np.sin(v["wind"]*(1.+flock*.32)+phase*(1-flock))
    copies = 1. if (n//16%2 or act==1) else 1.48
    pos = (u-shift)*copies + .5
    d = np.abs(pos-np.rint(pos))
    extent = .074+(.055+.10*flap)*sun + go*(.025+.081*e.rumble)
    extent = np.maximum(extent, flock*(.26+.09*np.cos(min(flight,8)*3.14+phase*min(flight,1.))))
    if fold:
        extent *= .34
    r = d/np.maximum(.035, extent*wing*(.62+.38*front))
    leaf = (r<1.) & (r>.09) & ((r<.57)|(r>.73))
    spot = (r>.87)&(r<1.)
    power = v["depth"]*(.54+.17*go+.29*flock)
    brown = (r<.39)&(sun<.3)
    paint = leaf*power
    amber = sun*paint
    husk = brown*(paint-amber)
    blue = paint-husk-amber
    pearl = spot*power*(.14+.6*sun)
    gold = (heel+rustle)*go*v["depth"]
    # White flecks on the X lacing. Hats answer the wing beats off the beat.
    j = v["lace"]
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.52)*5)
    answer = v["east"] == bool(n//8%2)
    high = v["high"]
    edge = np.where(high,.23+.7*e.crack,.15+.72*e.thump)
    mark = np.where(answer, edge, .22+.58*hat)*go
    rgb[j] += (c["gold"] if s.drops else c["shade"])*(mark*(.10+.90*v["near"]))[:,None]
    fade = s.light*(.29+.71*min(1.,s.togo/8))*(1-.18*h.shine)
    rgb[j] *= fade

    # Front soloist. A dark body between two lobes, a black vein and
    # ivory eye spots right at the tips. Each syllable changes its perch.
    voice = max(h.level, np.exp(-v["note"]/.53))
    centre = .34*np.sin(.54*t)+.44*(v["pitch"]-.5)
    if flight<4:
        rise = -.69+1.4*min(1.,flight/3)
        centre = (rise, side*rise, -.52*np.cos(flight*2.1))[act]
    elif n//8%2:
        centre = side*centre
    lean = .10*side*(1 if v["syllable"]%2 else -1)
    dist = np.abs(u-centre-lean)
    spread = (.21+.34*voice+.15*go+.19*flock)*wing*(.34 if fold else 1)
    r = dist/spread
    on = post & front
    lobes = (r>.09)&(r<1)&((r<.53)|(r>.66))
    body = on & lobes
    light = s.hero_light*(.58+.42*voice)
    solo = body*light
    veil = fade*(~on)
    ray = on & (side>0) & (np.abs(u+1.-2.*v["warm"])<.09)
    cold = .68*(1.-max(v["warm"],flock))
    amber = amber*veil + solo*(1.-cold)
    gold = gold*veil + solo*(r<.53)*(.20+.29*voice)+ray*s.hero_light*(1.-free)
    pearl = pearl*veil + solo*(r>.82)
    blue = blue*veil + solo*cold*(r>.53)
    husk *= veil
    for k in range(3):
        rgb[i,k] = (c["copper"][k]*amber + c["gold"][k]*gold + c["spot"][k]*pearl
                    + c["shade"][k]*blue + c["husk"][k]*husk)
    rgb *= alive
