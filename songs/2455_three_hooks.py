"""Melo is a three-toed sloth asleep along a branch. One ivory claw at a time
lets go, hesitates and steps over the others. A note plants a jade rosette
in the moss, pitch choosing its place. The kick bends the bough down and the
clap shakes off copper leaves. On the first release the sloth dangles from
one claw and swings. Later it swings right under the floor and meets its twin."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Melo", "artist": "Pryda", "bpm": 126.0, "seconds": 514}
SWATCHES = {"moss": "#799c53", "lichen": "#bdde91", "jade": "#00ff96",
            "hook": "#ffedc4", "leaf": "#ff791d", "bark": "#a94813"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.30).T
    # Unroll the two squares, zero at the middle of the branch.
    top = np.isin(g.edge, [10, 5])
    bottom = np.isin(g.edge, [1, 8])
    face = top | bottom | g.post | g.corner
    u = np.where(top, x*.5, np.where(bottom, np.sign(x)*2-x*.5,
                                      np.sign(x)*(1-y*.5))).astype(np.float32)
    bark = np.flatnonzero(top & (z > 0))
    rim = np.flatnonzero(face)
    limbs = np.flatnonzero(~face)
    posts = np.flatnonzero(g.post)
    grain = g.grain[rim]
    tuft = np.sin(74*u[rim] + 1.9*g.lane[rim]) + grain
    return dict(score=Score(), hero=Hero("lead", 278, 520), time=0., base=0,
                bark=bark, ridge=(y[bark] > .985), x=x[bark]*.5, rim=rim, u=u[rim],
                fur=(.46 + .28*(tuft > .05) + .26*(tuft > 1.1)).astype(np.float32),
                front=z[rim] > 0, lace=~g.corner[rim] | cube.diagonals[rim],
                limbs=limbs, depth=(1-z[limbs])*.5, tree=y[limbs] > 0,
                bank=np.sign(x[limbs]), posts=posts, down=(1-y[posts])*.5,
                right=x[posts] > 0, near=z[posts] > 0, kick=8., clap=8., toss=1,
                buds=[], bass=0., hat=0., last=.5)


def dab(rgb, idx, tone, light):
    j = np.flatnonzero(light > .008)
    if j.size:
        where, val = idx[j], light[j]
        for channel in range(3):
            rgb[where,channel] += tone[channel]*val


def band(d, width):
    return np.clip((width-np.abs(d))*95+.5, 0, 1)


def ring(d):
    return d - 4*np.rint(d*.25)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(time=0., base=0, buds=[], kick=8., clap=8., bass=0., hat=0.,
                  hero=Hero("lead", 278, 520))
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    st["time"] += dt
    if s.drop:
        st["base"] = e.beats
    n = e.beats-st["base"]
    bar = n//8
    act = (s.scene + max(0, s.drops-1)) % 4
    flip = 1 if bar % 2 else -1
    t = st["time"]
    alive = min(1., f.energy*3.6)
    opening = np.clip((t-3)/9, 0., 1.) if not s.drops else 1.
    go = max(s.drive, s.storm*.88)*opening
    release = np.clip((12-s.since)*.25, 0., 1.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    if e.snap:
        st["toss"] *= -1
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.14))
    bass, k, a = st["bass"], st["kick"], st["clap"]
    hat = f.audio.treble
    st["hat"] = max(st["hat"]*np.exp(-dt/.15), min(1., 4*max(0., hat-st["last"])))
    st["last"] = hat
    build = min(1., .13+.87*max(0., s.togo)/8)
    # Three slow grasps. The rear foot overtakes both its neighbours every 32 beats.
    step = t/32
    turn = int(step)
    reach = np.clip((step-turn-.29)*2.5, 0., 1.)
    reach = reach*reach*(3-2*reach)
    slots = np.array([-.39,-.234,-.078,.078,.234,.39,.234,.078,-.078,-.234])
    feet = [slots[(turn+j)%10] for j in range(3)]
    feet[0] += (slots[(turn+3)%10]-feet[0])*reach
    grip = feet[1]
    free = max(release, min(1., s.storm**2*1.4))
    x = st["x"]
    i = st["bark"]
    wood = (.16+.35*st["ridge"])*(.48+.25*e.rumble)
    dab(rgb,i,c["bark"],wood*(1-.67*free))
    for j, point in enumerate(feet):
        raised = np.sin(np.pi*reach) if j == 0 else 0.
        toes = band(x-point, .044+.014*(j == 1)) * (1-.74*raised)
        toes *= np.where(st["ridge"] | (x < point), 1., .26)
        dab(rgb,i,c["hook"],toes*(1.05 if j == 1 else .86*(1-free)))

    # Arc length on the real frame, with the weight lingering at each end.
    phase = s.since if s.drops else t
    angle = np.pi*phase/(4 if act in (0, 2) else 2)
    swing = (1.08, 1.42, 1.88, 1.55)[act]*np.cos(angle)
    if act == 3:
        swing = 2*np.sin(angle*.5)+.22*np.sin(3*angle)
    centre = (1-free)*np.mean(feet)+free*(swing+.36*grip)
    u, front, fur = st["u"], st["front"], st["fur"]
    d = ring(u-centre)
    twin = (act in (1,3) or s.drops >= 3) and free > .3
    if twin:
        d = np.minimum(np.abs(d), np.abs(ring(u+centre)))
    size = .16+.07*opening+.10*go+.08*bass+.05*release
    coat = band(d, size)*fur*st["lace"]*(.52+.48*free)
    # Behind, a smaller shadow hangs from the opposite end.
    shadow = band(ring(u+.74*centre), .12+.16*go)*go
    dab(rgb,st["rim"],c["moss"],np.where(front,coat*(.60+.26*bass),.46*shadow*fur*st["lace"]))
    dab(rgb,st["rim"],c["lichen"],band(np.abs(d)-size+.048,.032)*front*(.6+.34*e.thump))
    # Stretched boughs on the bass. A kick sends a kink down each, reversing on the answer.
    z = st["depth"]
    tree = st["tree"]
    bias = st["bank"]*flip
    length = .08+.18*bass+.06*go+.09*bias
    tips = np.where(tree, z, 1-z if bar%4 == 3 else z)
    leaves = np.clip((length-tips)*42,0,1) * np.where(tree,1., .60*go*(bias>0))
    dab(rgb,st["limbs"],c["moss"],leaves*(.38+.49*bass)*opening)
    bend = z if bar%4 < 2 else 1-z
    slap = band(bend-1.45*k+.08*bias,.105+.035*release)*np.where(tree,1.,.82)
    dab(rgb,st["limbs"],c["leaf"],slap*go)
    dab(rgb,st["limbs"],c["hook"],band(tips-length,.045)*go*st["hat"])
    # Pairs of falling leaves separate on the snare, broad at first, turning edge-on.
    fall = st["down"]
    lead = st["right"] == (st["toss"] > 0)
    v = fall if act != 2 else 1-fall
    drift = v - 1.24*a*a + .16*(~lead)
    flakes = band(drift,.083+.024*lead)+.48*band(drift-.25,.044)*lead
    dab(rgb,st["posts"],c["leaf"],flakes*go*np.where(st["near"],1.,.48*lead))
    # Low end pulls the two sides of the hammock taut, then lets them spring back.
    bend = .25+.42*bass+.17*e.thump
    loops = band(fall-bend,.06+.033*bass) + .55*band(fall-.37*bend,.041)*st["near"]
    dab(rgb,st["posts"],c["jade"],loops*go*(.45+.39*bass)*np.where(st["near"],1.,.54*(lead if bar%2 else ~lead)))
    rgb *= s.light*build*(1-.23*h.level)
    # Every note sprouts in the fur and splits into two curved edges.
    if h.note or s.drop:
        st["buds"] = st["buds"][-3:] + [[(h.pitch-.5)*1.12, 0.]]
    for j,b in enumerate(reversed(st["buds"])):
        pos, age = b
        b[1] += dt
        if age > 3:
            continue
        gap = np.abs(ring(u-centre-pos))
        if twin:
            gap = np.minimum(gap,np.abs(ring(u+centre+pos)))
        petal = band(gap-.12*min(1.,age),.066 if not j else .031)
        fresh = np.exp(-age/.72)
        tone = c["jade"] if j else c["jade"]+.15*c["hook"]
        dab(rgb,st["rim"],tone,petal*fresh*front*(1 if not j else st["lace"])*s.hero_light*(.4+.6*build))
    rgb *= alive*(1+.24*release)
