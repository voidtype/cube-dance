"""What Is under there? A dove-grey cloth hangs from the front crown. Each
new squeal tents another violet elbow, high or low, with the bass tugging
the folds down. Kicks lift the skirt and snares tear the seam from the crown.
The cloth whips off sideways to uncover mustard, then teal pulled the other
way, then two halves at once. The last little fist rattles the loose hems."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "What Is", "artist": "Reso", "bpm": 172.0, "seconds": 332}
SWATCHES = {"dove": "#afa6c9", "mustard": "#ffa614", "teal": "#00d3a9",
            "bruise": "#8b1eff", "tip": "#ffe2ff", "fist": "#ec167c"}
KNOBS = {"Pleats": Knob(1., .55, 1.85), "Reach": Knob(1., .55, 1.45)}
PADS = {"Unveil": Pad("fire", "teal"), "Elbows": Pad("hold", "bruise")}
LAYERS = ("dove", "mustard", "teal", "mustard", "fist")


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unfold the front and back squares from the centre of the roof,
    # over the shoulders and back in along the floor.
    a = np.abs(x)
    fall = np.where(cube.posts, 2-y, np.where(y>0, a, 4-a))
    fall = np.where(cube.corners, np.where(y>0, 1., 3.), fall)
    along = np.where(cube.rails & (np.abs(x)>np.abs(z)), 1-z, fall)
    fold = along + .13*(1-z) + .13*(np.abs(x)+np.abs(y)+np.abs(z)-2.6)
    return dict(score=Score(), hero=Hero("lead", 345, 860), x=x, y=y, z=z,
                fall=fall, fold=fold, side=np.sign(x), depth=np.clip(.55+.55*z,.16,1.),
                rim=np.flatnonzero(z>.77), lace=~cube.diagonals, bias=(1-z)*.34,
                pokes=[], time=0., slap=9., jump=9., whip=99., layer=0,
                old=0, count=0, pitch=.5, start=0, low=0., last=9.)


def paint(rgb, col, strength):
    i = np.flatnonzero(strength>.01)
    rgb[i] += strength[i,None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(pokes=[], hero=Hero("lead",345,860), jump=9., slap=9., whip=99.,
                 layer=0, old=0, count=0, start=0, low=0., last=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["jump"] = 0. if e.kick else v["jump"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["whip"] += b
    v["last"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    if s.drop or f.pad["Unveil"].pressed:
        v["old"], v["whip"], v["start"] = v["layer"], 0., e.beats
        v["layer"] = (v["layer"]+1)%5
        if s.drop and f.track and getattr(f.track,"phrases",None):
            phrases = f.track.phrases
            layer = sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                        for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span)
            if layer:
                v["layer"], v["old"] = min(layer,4), min(layer-1,3)
    n, layer = e.beats-v["start"], v["layer"]
    act, switch = (n//32+layer)%4, n//8%2
    double = n//16%2
    t, low, rip = v["time"], v["low"], v["whip"]
    fan = min(1., max(0., (12-rip)/3))
    drive = max(fan, s.drive)
    x, y, z, fall, side = (v[k] for k in ("x","y","z","fall","side"))
    front = v["depth"]
    cloth, prior = c[LAYERS[layer]], c[LAYERS[v["old"]]]
    # The seam travels ahead of the loose bottom edge. On later reveals
    # the cloth tears in two, or peels up from beneath the last creature.
    cut = (x if layer==1 else -x if layer==2 else 2*np.abs(x)-1 if layer==3 else y)
    seam = cut + .16*np.sin(fall*4-t*2) + .28*(1-y) + v["bias"] - (rip*1.85-1.3)
    old = (seam>0) if rip<2.3 else None
    # Roll the folds over the shoulders. Bass draws them tight in front,
    # the more distant panel has its own slower eddies.
    sway = .14*np.sin(t*.74+fall*2.4+side*1.3)
    pull = (.13+.23*drive)*low
    u = v["fold"] + sway + side*(.12+.18*double)*np.sin(.43*t)
    u += pull*(1 if switch else -1)*np.cos(fall*1.8+z) + .14*np.sin(t*.32+z*3)
    freq = (1.12,1.48,1.8,1.28)[act]*f.knob["Pleats"]
    w = u*freq + (.13+.24*drive)*t*(side if act==2 else 1)
    gap = np.abs(w-np.rint(w))
    width = .053+.025*drive+.033*fan+.018*low
    pleat = np.clip((width-gap)*26+.4,0,1)
    weight = (.21+.26*drive+.16*fan)*(.08+.92*front)
    # As the inner cloth shrinks the loose fabric collects on the floor.
    limit = 3.9-.48*layer + .35*np.sin(t*.54+side)
    hanging = np.where(fall<limit, 1., .26+.52*(fall>3.2))
    silk = pleat*weight*hanging*v["lace"]
    if old is not None:
        paint(rgb, prior, silk*old)
        paint(rgb, c["tip"], np.clip(1.1-4*np.abs(seam),0,1)*(.36+.58*front))
        silk *= ~old
    paint(rgb, cloth, silk)
    # Kick throws a deep tuck up from both feet. A snare splits the crown
    # with a fork that runs right down to the floor.
    lift = v["jump"]
    if lift<1.35:
        crest = fall-3.78+lift*(2.5+.54*double)+.22*side*(1-2*switch)
        paint(rgb, cloth, (np.abs(crest)<.26)*(.15+.51*drive)*(.05+.95*front))
        paint(rgb, c["tip"], (np.abs(crest+.26)<.048)*drive*.38*front)
    if v["slap"]<1.15:
        split = fall + v["bias"]-v["slap"]*3.9
        paint(rgb, c["bruise"], (np.abs(split)<.30)*(.25+.7*drive)*front)
        paint(rgb, c["tip"], (np.abs(split)<.07)*(.16+.49*drive)*front)
    # Bunched hems, shaken by the growl, only on the lower rails.
    hem = np.abs(x)+.29*(1-z)+.16*np.sin(5*t+side)
    knot = np.abs(hem-(.22+.64*low))
    paint(rgb, c["bruise"], (y<-.8)*(knot<.095+.12*low)*(.18+.68*drive))
    paint(rgb, cloth, (y<-.8)*(knot<.049)*(.3+.61*low)*front)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine+.16*fan)

    # A pointed violet tent grows around each note, then slides down.
    # With the last cloth gone a clenched pink fist judders back and forth.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["last"]>.28) or s.drop:
        v["last"], v["pitch"] = 0., h.pitch
        v["count"] += 1
        sign = 1 if (v["count"]+switch)%2 else -1
        loc = (.45+2.48*(1-h.pitch)) if layer<4 else (2.92+low*.74)
        v["pokes"] = v["pokes"][-2:]+[[0.,sign,loc]]
    i = v["rim"]
    d, hand = fall[i], side[i]
    many = f.pad["Elbows"].held
    violet, core = np.zeros_like(d), np.zeros_like(d)
    for age_side in v["pokes"]:
        age, sign, spot = age_side
        age_side[0] += b
        both = many or (fan and age<.4) or (double and drive>.5 and age<.22)
        r = np.abs(d-spot-.38*age)
        if not both:
            r += 4*(hand!=sign)
        power = np.exp(-age/(.86 if many else .44))
        size = (.40+.13*h.level)*f.knob["Reach"]*(1 if layer<4 else .68)
        ridge = np.clip(1.07-r/size,0,1)*power*s.hero_light
        np.maximum(violet, ridge, out=violet)
        np.maximum(core, (r<.092)*power*s.hero_light, out=core)
    rgb[i] = rgb[i]*(1-.78*violet[:,None]) + violet[:,None]*c["bruise"] + core[:,None]*c["tip"]*.82
    v["pokes"] = [p for p in v["pokes"] if p[0]<2.4]
    rgb *= min(1.,.24+3.3*f.energy)
