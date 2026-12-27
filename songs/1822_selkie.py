"""A selkie paces in lamplight. Her pearl moves with the voice and looks
up at a sealskin folded over a beam. One pleat at a time it slips down.
The drop wraps her in the skin and she slips out through the sill. The
room fills with bottle-green water, her dark back cutting a white bow
wave through the drums. On the second escape her reflection swims free."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Escape - VIP Mix", "artist": "Netsky, Darrison", "bpm": 174.0, "seconds": 361}
SWATCHES = {"lamp": "#ffad17", "seal": "#74839a", "sea": "#00b35a",
            "surf": "#5eff9b", "pearl": "#fff7d5"}
KNOBS = {"stride": Knob(1., .32, 1.95), "tide": Knob(1., .42, 1.46)}
PADS = {"dive": Pad("fire", "sea"), "reflection": Pad("toggle", "surf")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    along = cube.rails & (abs(z)<abs(x))
    # A continuous sill bent up round the two front uprights. Distance
    # from its centre doubles as the height of a breaking wave.
    i = np.flatnonzero((z>0) & ~along & (cube.posts | (y<0) | cube.corners))
    u = np.where(cube.posts | (cube.corners & (y>0)), np.sign(x)*(2+y), x)[i]
    j = np.flatnonzero(cube.rails & (y>0))
    q = np.where(along, np.sign(x)*(2-z), np.where(z>0, x, 4-x))[j]
    k = np.flatnonzero(along & (y<0))
    return dict(score=Score(), hero=Hero("voice", 405, 1140),
                sill=i, u=u, height=np.maximum(abs(u)-1,0),
                outside=(z[i]>.92), grain=cube.rng.random(len(i)).astype(np.float32),
                beam=j, q=q, back=z[j]<-.78, boards=k, depth=z[k], left=x[k]<0,
                phase=0., swim=0., time=0., beat=0, note=9., kick=9., snap=9.,
                jump=99., deep=0., fold=0., low=0., look=-1, two=False, step=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",405,1140), phase=0., swim=0., beat=0, note=9.,
                 kick=9., snap=9., jump=99., deep=0., fold=0., low=0., step=0., two=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["note"] += dt
    if h.note:
        v.update(note=0., look=-v["look"], step=v["step"]+.23+.26*h.pitch)
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.18))
    if s.drop:
        v.update(beat=e.beats, two=s.drops>=2)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["two"] |= any(p.kind=="chorus" and p.time<f.track.elapsed-32*s.span
                            for p in f.track.phrases)
    if s.drop or f.pad["dive"].pressed:
        v.update(jump=0., swim=0., fold=1.)
    else:
        v["jump"] += dt
    n, t, shot = e.beats-v["beat"], v["time"], v["jump"]
    two = v["two"] ^ f.pad["reflection"].active
    surge = min(1., max(0., (11-shot)/3))
    wet = shot<16 or (s.drops>0 and s.calm<6 and s.togo>24 and (s.drive>.45 or s.storm>.5))
    v["deep"] += (wet-v["deep"])*(1-np.exp(-dt/(.26 if wet else 2.4)))
    if shot<.1:
        v["deep"] = .76
    sea = float(v["deep"])
    room = 1-sea
    low = float(v["low"])
    go = max(s.drive,surge)
    pulse = max(h.level,np.exp(-v["note"]/.48))
    # Each call advances one step. A long vowel turns her face up the
    # nearest post. The hands of the clock are the pleats over her head.
    lurch = v["step"]*(1-np.exp(-dt/.21))
    v["step"] -= lurch
    v["phase"] += (dt*(.16+.21*go)+lurch)*f.knob["stride"]
    pace = .87*np.sin(v["phase"])
    goal = max(min(.84,.13+.12*((n//16)%7)), e.lift)
    v["fold"] += (goal-v["fold"])*(1-np.exp(-dt/2.1))
    fold = float(v["fold"])
    i, u, y, out, g = v["sill"], v["u"], v["height"], v["outside"], v["grain"]
    a = abs(u)
    high = a>1
    light = min(1.,max(.12,s.togo/8))
    # Kick opens a pool of light from beneath the pearl. The bass
    # pushes two pools up the walls, one an eighth behind the other.
    kick = v["kick"]
    ring = abs(abs(u-pace)-kick*2.45)
    skirting = abs(y-.26-.54*low-.23*np.sin(t*1.14+u))
    shadow = np.sin(7*u-1.7*t+.58*np.sin(t*.8))
    lamp = ((ring<.37)*(.31+.39*go) + (skirting<.21)*high*(.20+.43*low)
            + (a<1.16)*(shadow>.22)*(.31+.34*go))
    curtain = 2.03-1.81*fold+.11*np.sin(3*t+u)
    hem = y-curtain
    pleat = np.cos(12*hem+.88*out+2.1*e.crack)
    fur = (hem>0) & (pleat>.03) & high
    coat = fur*(.32+.26*go+.19*h.level)
    gold = np.minimum(lamp,.83)*room*(1-.83*fur)
    grey = coat*room
    glance = abs(u-v["look"]*(1+1.7*min(1.,v["note"]*1.6)))
    pearl = (np.clip(1.65-abs(u-pace)*5.6,0,1)*(.58+.30*pulse)
             + (glance<.14)*max(0.,1-v["note"])*.66)*room
    gold *= np.clip(1.-pearl,0,1)
    green, foam = 0., 0.
    if sea>.01:
        # The falling skin zips over her from both shoulders, then a
        # black spindle carves out a wake. The eye is still the pearl.
        v["swim"] += (dt*(.51+.39*low)+.47*lurch)*f.knob["stride"]
        arc = 1.23+.64*(s.scene%3==1)+.38*np.sin(.37*t)
        centre = arc*np.sin(v["swim"])
        if shot<1.2:
            centre = (1.32-.83*shot) if two else .75*shot
        waterline = (.63+.44*low+.31*np.sin(1.21*t+u*.95)+.25*e.thump)*f.knob["tide"]
        depth = waterline-y
        chop = np.sin(5.2*u+t*2.7+1.1*out+np.sin(t+u*1.7))
        # The sub rocks the waterline. Kicks force a crest up both
        # posts. Snares cut twin white combs into the receding water.
        crest = abs(y-2.6*kick)
        foamline = abs(depth)<.11+.09*go
        green = sea*((depth>0)*(chop>-.32-.48*surge)*(.66+.32*low)
                     + (crest<.34)*high*go*.79)
        foam = sea*(foamline*(.29+.26*g)+(abs(chop)<.30)*(depth>0)*(.23+.34*e.crack))
        if shot<2:
            fall = abs(a-2.94+shot*2.42)
            grey += np.clip(1.3-fall*1.48,0,1)*(.81+.17*out)
        if two:
            gap = abs(u)-abs(centre)
            direction = -1. if shot<1.2 else np.sign(np.sin(2*v["swim"]))
        else:
            gap = u-centre
            direction = np.sign(np.cos(v["swim"]))
        tail = -gap*direction
        body = (tail>-.29) & (tail<.68) & (out | (tail<.49))
        grey *= ~body
        green *= ~body
        foam *= ~body
        pearl = pearl + (abs(tail+.15)<.087)*sea*(.69+.29*pulse)
        foam += sea*((abs(tail+.38)<.085)*.63 + (abs(tail-.81)<.14)*g*.49)
        # A puff of breath for every syllable, rising away from her.
        breath = abs(a-abs(centre)-v["note"]*2.26)
        pearl += sea*(breath<.115)*max(0.,.71-v["note"]*.66)*(g>.36)*(~body)
    for ch in range(3):
        rgb[i,ch] = (gold*c["lamp"][ch]+grey*c["seal"][ch]+green*c["sea"][ch]+foam*c["surf"][ch])*s.light*light + pearl*c["pearl"][ch]*s.hero_light*light**.5

    # Pleats run off the back beam and gather over the two front posts.
    # In the sea the rail becomes a line of spray torn loose by the snare.
    j, q = v["beam"], v["q"]
    slash = abs(abs(q)-v["snap"]*3.8)
    stripe = np.sin(6.6*q+.53*t+fold*3.7)>.02
    wrap = stripe & (v["back"] | (abs(q) < .26+1.76*fold))
    sparks = np.clip((.54-slash)*4,0,1)*(.35+.38*go)
    surf = (np.cos(7*q+t*1.7)>.52) & (abs(q)<1.34+1.43*surge)
    k, z = v["boards"], v["depth"]
    trail = abs(z-1+2.75*kick+.26*v["left"])
    slats = (np.sin(8*z+1.34*t)>.45) & (z>-.55)
    for ch in range(3):
        rgb[j,ch] = ((wrap*(.25+.29*h.level)*c["seal"][ch]+sparks*c["lamp"][ch])*room
                      + (surf*(.55+.43*surge)*c["sea"][ch]+sparks*c["surf"][ch])*sea)*light*s.light
        rgb[k,ch] = ((trail<.42)*(.43+.41*go)+slats*(.25+.36*low))*(room*c["lamp"][ch]+sea*c["sea"][ch])*light*s.light
    rgb *= min(1.,.12+3.65*f.energy)
