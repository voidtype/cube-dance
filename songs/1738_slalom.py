"""Purple Gates. A silver pair of skis carve up the banks of a halfpipe.
The lead throws the skier from edge to edge, clipping a violet gate and
laying it flat. Kicks drive the next flags towards the crowd, snares send
powder off the outside ski. Over the lip the gates arrive twice as fast.
On the second descent the skier goes inverted and carves the roof too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Purple Gates", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 249}
SWATCHES = {"flag": "#8900ff", "tip": "#db59ff", "powder": "#198aff", "ski": "#d5ffff"}
KNOBS = {"carve": Knob(1.,.55,1.32), "powder": Knob(1.,.3,1.7)}
PADS = {"switch": Pad("fire","ski"), "invert": Pad("toggle","flag")}


def setup(cube):
    g = Place(cube)
    # Unroll the two banks and the strip of snow between. Each gate
    # hinges about a corner and falls inwards along the same strip.
    faces = []
    for sign in (1,-1):
        i = np.flatnonzero((sign*g.z>.76)&~np.isin(g.edge,[3,7,9,11]))
        x,y = g.x[i],g.y[i]
        paths = []
        for up in (1,-1):
            d = np.where(abs(x)>abs(y),.94+up*y,np.where(up*y<0,abs(x)-.94,2.82-abs(x)))
            paths.append(d.astype(np.float32))
        faces.append((i,np.sign(x),paths,g.grain[i],cube.diagonals[i]))
    j = np.flatnonzero(np.isin(g.edge,[3,7,9,11]))
    return dict(score=Score(),hero=Hero("lead",365,1210),faces=faces,j=j,z=g.z[j],
                side=np.sign(g.x[j]),up=g.y[j]>0,clock=0.,age=9.,
                beat=9.,spray=9.,hit=9.,lean=1,sidehit=1,cut=-1,skier=0.,pitch=.44,
                speed=0.,last=0,travel=0.,start=0,descent=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0.,age=9.,beat=9.,spray=9.,hit=9.,skier=0.,speed=0.,last=0,descent=0,
                 travel=0.,start=0,hero=Hero("lead",365,1210))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,travel=0.,skier=0.,speed=0.,last=0,descent=s.drops)
        # Retain the correct run when the DJ cues straight into it.
        if f.track and f.track.phrase:
            v["descent"] = max(s.drops,sum(p.kind=="chorus" and
                (not i or f.track.phrases[i-1].kind!="chorus")
                for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    rush = np.clip((12-s.since)/3,0,1)
    go = max(s.drive,rush)
    steep = s.drops and (s.storm>.57 or rush>0)
    second = v["descent"]>1
    invert = bool(second and steep and (n//8)%3!=2) ^ f.pad["invert"].active
    v["clock"] += b
    v["age"] += b
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["spray"] = 0. if e.snap or s.drop else v["spray"]+b
    v["hit"] += b
    # Strike a new edge for each lead attack. Pitch changes within a
    # held sound set a new height, even when there's no gap.
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["age"]>.27)
    gate = e.beat and n%(1 if steep else 2 if go>.45 else 4)==0
    if note or gate or f.pad["switch"].pressed or s.drop:
        if note or f.pad["switch"].pressed or s.drop:
            v.update(age=0.,pitch=h.pitch)
        if v["hit"]>.46 or f.pad["switch"].pressed or s.drop:
            v["lean"] *= -1
            v.update(hit=0.,sidehit=v["lean"])
    # A banked turn accelerates across the flat and slows at the pole.
    reach = (.98+.63*v["pitch"]+.24*go)*f.knob["carve"]
    target = v["lean"]*reach
    w = 4.6+go*3.1+3.4*steep
    rest = v["skier"]-target
    q = v["speed"]+w*rest
    v["skier"] = target+(rest+q*b)*np.exp(-w*b)
    v["speed"] = (v["speed"]-w*q*b)*np.exp(-w*b)
    if abs(v["skier"])>.87 and np.sign(v["skier"])!=v["last"]:
        v.update(last=np.sign(v["skier"]),cut=np.sign(v["skier"]),spray=0.)
    k = np.exp(-v["beat"]/.35)
    a = v["spray"]
    beat = v["hit"]
    bend = min(1.,max(0.,(beat-.14)*4.3))*max(0.,1-max(0.,beat-.44)*(2.1 if steep else 1.26))
    attack = max(np.exp(-v["age"]/.46),h.level)
    light = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    v["travel"] += b*(.12+.31*go+.38*steep+.43*k)
    # Future gates come forward along the side rails, in staggered pairs.
    j,z = v["j"],v["z"]
    row = v["up"]!=invert
    wave = (z+1)*(.5 if (n//16+s.scene)%2==0 else 1.)-v["travel"]+.23*v["side"]
    gap = abs(wave-np.rint(wave))
    flags = (gap<.047+.052*go+.04*k+.034*rush)
    snow = (gap>.31)&(gap<.37+.068*e.rumble)&~row
    rgb[j] += (flags*(.4+.46*go+.25*k))[:,None]*c["flag"]
    rgb[j] += ((gap<.042)*(.21+.63*k))[:,None]*c["tip"]
    rgb[j] += (snow*(.4+.48*go))[:,None]*c["powder"]
    rgb *= light
    for rear,(i,side,paths,grain,diag) in enumerate(v["faces"]):
        d = paths[int(invert)]
        active = side==v["sidehit"]
        if rear:
            # Just the approaching gate on the back wall, seen through
            # the opening where the previous one went down.
            far = (side==v["sidehit"]) & (d>.06) & (d<.44+.77*go+.46*rush)
            rgb[i[far]] += c["flag"]*(.22+.21*k+.22*rush)*light
            continue
        # The clipped gate folds along the ice, the far one stands up.
        hinge = bend*active
        length = .61+.52*go+.24*e.rumble+.27*rush+.16*k
        if n//8%2:
            length = length*(1-.27*active)
        end = length-hinge*(length+.74)
        pole = (d>=np.minimum(-.06,end))&(d<np.maximum(.08,end))
        cap = abs(d-end)<.093+.07*go
        band = (abs(d-end*.69)<.064)&(abs(end)>.54)
        strength = (.44+.4*go+.32*rush)
        cloth = pole*(~band)*strength*(.73+.27*active)
        # Each kick stamps the broad base of the poles. High air picks
        # out the cross bracing as a little star of reflected snow.
        base = (abs(d)<.095+.33*k)*(.34+.48*k+.20*rush)
        fan = abs(d+.12-(a*1.95)*(grain+.24))<.17+.32*a
        spray = fan*(side==v["cut"])*(grain>.43)*max(0,1-a*.84)*f.knob["powder"]
        crust = (d<-.12)&(d>-.24-.43*e.rumble-.18*rush)
        ice = (base+spray+crust*(.36+.46*go)+diag*(.1+e.air)*go*(side==v["cut"]))
        # The second lip comes into view before going upside down.
        crest = paths[1-int(invert)]
        lip = abs(crest+.5-.33*side*np.sin(v["clock"]*.97))<.115+.13*go
        cloth += lip*strength*(.55+.45*rush)*(active | (rush>.1))
        if steep and (second or n//16%2):
            cloth += ((crest>0)&(crest<.28+.46*k))*strength
        rgb[i] += (cloth*light)[:,None]*c["flag"]
        rgb[i] += ((cap+band)*strength*light)[:,None]*c["tip"]
        rgb[i] += (ice*light)[:,None]*c["powder"]
        delta = (d+.94)*side-v["skier"]
        distance = abs(delta)
        skis = (abs(distance-.185)<.112+.043*attack)
        trail = np.clip(1-distance/(.42+.54*attack),0,1)*(delta*v["speed"]<0)
        rgb[i[distance<.39]] *= .14
        rgb[i] += (trail*.79*s.hero_light)[:,None]*c["powder"]
        rgb[i] += ((skis*(.72+.54*attack)+spray*.47)*s.hero_light)[:,None]*c["ski"]
    rgb *= min(1.,.22+3.3*f.energy)
