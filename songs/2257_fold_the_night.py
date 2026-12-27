"""Some Nights. Pin a black sky by one corner and fold it in halves, one
phrase at a time. The singer catches a white star in the crease and drags
it through the violet pleats. In the last bar all the stars are piled up
under the pin. A kick shakes the cloth out, scattering them in orderly
rows. Next time it opens upside down, then from two pins at once."""
import numpy as np
from cube_dance.program import Pad, Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Some Nights", "artist": "Class Fools", "bpm": 127.0, "seconds": 168}
SWATCHES = {"night": "#4009cc", "pleat": "#922fff", "silk": "#c394ff", "star": "#fff8ff"}
KNOBS = {"pleats": Knob(1, .55, 1.5), "twinkle": Knob(1, .2, 1.8)}
PADS = {"shake": Pad("fire", "silk"), "pin": Pad("hold", "pleat")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    side = cube.rails & (abs(z)<abs(x))
    # Measure the two hems from the upper left to lower right, in edges.
    # Map the corners to the same perimeter as the beams.
    r = np.maximum(abs(x), abs(y))
    u, v = x/r, y/r
    hem = np.where(v>=abs(u), (1+u)/2, np.where(u>=abs(v), 1+(1-v)/2,
                   np.where(-v>=abs(u), 2+(1-u)/2, 3+(1+v)/2)))
    faces = []
    for a in (z>0, z<0):
        i = np.flatnonzero(a & ~side)
        faces.append((i, [(hem[i]-j+2)%4-2 for j in range(4)], cube.diagonals[i], cube.corners[i], cube.posts[i],
                      r[i]>.95))
    j = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("voice", 350, 1020), faces=faces,
                beams=(j,(1-z[j])/2,np.sign(x[j]*y[j])), t=0., anchor=0, low=0.,
                kick=9., snap=9., shake=99., note=9., pitch=.5, voice=1, hand=1,
                hinge=0, fold=1., drift=0.)


def put(rgb, i, tone, a):
    j = np.flatnonzero(a>.009)
    if j.size:
        rgb[i[j]] += tone*a[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(t=0., anchor=0, low=0., kick=9., snap=9., shake=99., note=9.,
                 hinge=0, fold=1., drift=0., hero=Hero("voice",350,1020))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["shake"] += b
    if s.drop or f.pad["shake"].pressed:
        v.update(shake=0., anchor=e.beats, fold=.12, drift=0.)
        v["hinge"] = (0, 2, 1, 3)[(s.drops-1)%4]
    n = e.beats-v["anchor"]
    scene, turn, answer = n//32%4, n//16%2, n//8%2
    t, age = v["t"], v["shake"]
    burst = min(1., max(0., (11-age)/3))
    go = max(s.drive, burst)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low, k, clap = v["low"], v["kick"], v["snap"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.36):
        v.update(pitch=h.pitch, voice=-v["voice"], note=0.)
    rise = max(np.exp(-v["note"]/.5),h.level)
    # A fold takes out half the available length. At rest the loose
    # corner swings. The successive folds stack against a single pin.
    folds = sum(s.togo<q for q in (16,8,4,2))
    aim = .5**folds if folds else .74+.26*go
    if f.pad["pin"].held:
        aim = .105
    v["fold"] += (aim-v["fold"])*(1-np.exp(-b/(.24 if age<1 else .58)))
    reach = v["fold"]
    v["drift"] += b*(.04+.16*low)*(1 if not turn else -1)
    dusk = .34+.66*min(1., f.energy*3)
    gain = s.light*dusk*(.44+.56*min(1.,max(0.,s.togo/8)))
    # Travel along the four depth beams as the cloth is pulled out.
    i, depth, side = v["beams"]
    ripple = depth if s.drops%2 else 1-depth
    slip = ripple*3.5 + side*v["drift"]
    loops = abs(slip-np.rint(slip))
    hat = min(1.,e.air*4)*max(0.,1-5*abs(f.audio.beat-.52))
    put(rgb,i,c["night"],(loops<.06+.045*low)*go*gain*.85)
    put(rgb,i,c["silk"],(loops<.036)*hat*gain*.76)
    tug = abs(depth-1.55*clap)
    put(rgb,i,c["pleat"],(tug<.24)*(side==v["hand"])*go*gain)
    if burst:
        wave = abs(ripple-(age%2)*.62)
        put(rgb,i,c["silk"],np.clip((.132-wave)*20,0,1)*burst*gain*.87)

    for back, (i, hem, diag, corners, posts, outer) in enumerate(v["faces"]):
        # Along the two hems. A second pin pulls the opposite corner
        # inwards on the third chorus, making a concertina.
        hinge = (v["hinge"]+turn+scene+2*back)%4
        u = hem[hinge]
        sign = np.sign(u)
        d = abs(u)
        twin = (s.drops>=3 and scene%2==0) or scene==2
        if twin and not folds:
            d = 2*np.minimum(d,2-d)
        lag = .09*np.sin(1.14*t+sign*1.5)*(1-burst)
        edge = 2*reach+lag*reach
        phase = d/max(.09,reach)
        fabric = d <= edge
        pinned = (abs(u)<.128) & corners
        if back:
            # The undisturbed sky behind it. A reflection appears on
            # one pair of beams when the cloth is shaken clear.
            cloth_back = fabric & outer & ~corners
            row = phase*5 + .21*sign
            star = (abs(row-np.rint(row))<.043)&cloth_back
            put(rgb,i,c["star"],star*gain*(.29+.22*burst)*f.knob["twinkle"])
            if burst:
                echo = abs(row*.4-np.rint(row*.4))<.136
                put(rgb,i,c["pleat"],echo*cloth_back*(posts==bool(answer))*gain*burst*.65)
            continue
        # Bass squeezes the fabric into valleys. Only the slopes facing
        # us shine. Every second bank of folds leans the other way.
        sway = (.18+.19*low)*np.sin(phase*3.14+v["drift"]*4+sign*answer)
        fold = phase*(2.0+.5*(scene%2))*f.knob["pleats"] + sway
        fold += .32*low*sign
        ridge = abs(fold-np.rint(fold))
        power = gain*(.49+.42*go+.13*burst)
        cloth = fabric & (~corners | diag)
        violet = (ridge < .115+.059*low+.023*burst) & cloth
        put(rgb,i,c["night"],violet*power)
        put(rgb,i,c["pleat"],(ridge<.059)*violet*power*.82)
        # A crease runs straight out on kick, a shorter one folds back
        # from one hem on clap. Both leave stars behind on the drop.
        line = abs(d-(.04+2.55*k)*reach)
        crease = np.clip((.25-line)*15,0,1)*max(0.,1-k)
        slap = np.clip((.31-abs(d-(2.-2.8*clap)*reach))*17,0,1)
        slap *= (sign==v["hand"])*max(0.,1-clap)
        put(rgb,i,c["pleat"],(crease+.86*slap)*fabric*go*power)
        put(rgb,i,c["silk"],(line<.056)*crease*outer*go*power*.7)
        lip = (abs(d-edge)<.068)&(outer|diag)
        put(rgb,i,c["pleat"],(lip|pinned)*power*(.68+.32*rise))
        # Tiny glints have a set place on the cloth. As it crumples
        # adjacent stars gather inside one another.
        row = (phase+.026*np.sin(t+phase*3.14))*6 + sign*.25
        spark = abs(row-np.rint(row))
        glint = .5+.5*np.cos(2.7*np.rint(row)+1.9*t+sign)
        stars = (spark<.047+.031*burst)&cloth&(outer|diag)
        put(rgb,i,c["star"],stars*(.22+.63*glint)*f.knob["twinkle"]*gain)
        if burst:
            put(rgb,i,c["pleat"],(ridge<.116)*cloth*burst*gain*.62)
        # A star snagged in the fold. A long ray on a single strand,
        # a short brilliant core across the beam and two detached tips.
        centre = (.22+1.51*v["pitch"]+.13*np.sin(1.2*t))*reach
        ray = abs(u-v["voice"]*centre)
        ray = np.minimum(ray,4-ray)
        radius = (.19+.14*rise)*(.65+.35*reach)
        shine = (.48+.57*rise)*s.hero_light*dusk
        # Cut a black surround so a white star cannot merge with a crease.
        j = i[ray<radius+.065]
        rgb[j] *= .19
        put(rgb,i,c["silk"],np.clip(1-ray/radius,0,1)*outer*shine)
        put(rgb,i,c["star"],((ray<.092+.038*rise)|(abs(ray-radius)<.023))*shine)
        if reach<.6:
            put(rgb,i,c["star"],pinned*diag*(1-reach)*shine)
