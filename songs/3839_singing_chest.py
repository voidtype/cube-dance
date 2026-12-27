"""A dungeon chest of amethyst with a singing lock. Each note cuts one
turquoise jewel and leaves a dim impression in the lid. Bolts rattle on
the kicks and gold escapes underneath. The lock gives and the hoard
bounds up the frame. Second time the chest has grown ivory teeth. The
last time gravity reverses, and all the coins fall into the sky."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"The Legend Of Zelda - Original Mix", "artist":"Zedd", "bpm":128.0, "seconds":370}
SWATCHES = {"amethyst":"#8514fe","deep":"#4915b2","gem":"#00ffd6",
            "gold":"#ffb219","ivory":"#fff6c5"}
KNOBS = {"bounce":Knob(1,.45,1.45),"facets":Knob(1,.55,1.42)}
PADS = {"loot":Pad("fire","gold"),"bite":Pad("hold","ivory")}


def setup(cube):
    x,y,z = cube.xyz.T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    cross = abs(x[r])<abs(z[r])
    along = .5+.5*np.where(cross,x[r],z[r])
    cell = np.minimum(6,(along*7).astype(int))
    edge = abs(along*7-cell-.5)
    return dict(score=Score(),hero=Hero("lead",300,680),p=p,r=r,j=j,
                y=.5+.5*y[p], near=z[p]>0, right=x[p]>0, inner=abs(x[p])<1.15,
                front=cross & (z[r]>0), cross=cross, top=y[r]>0, u=along,
                cell=cell, edge=edge, high=abs(y[r])>1.15,
                face=z[j]>0, up=y[j]>0, diag=cube.diagonals[j], east=x[j]>0,
                notes=np.zeros(7,np.float32), ring=np.zeros(4,np.float32),
                age=9., pitch=.45, pick=3, beat=9., snap=9., tick=0., start=0,
                round=0, burst=99., coins=[], toss=0, jaw=0., hand=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,680),age=9.,beat=9.,snap=9.,round=0,
                 burst=99.,coins=[],start=0,jaw=0.)
        v["notes"].fill(0)
        v["ring"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for name in ("age","beat","snap","tick","burst"):
        v[name] += b
    if s.drop:
        v.update(start=e.beats,burst=0.,coins=[],round=s.drops)
        if f.track and f.track.phrase:
            v["round"] = sum(ph.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                             for k,ph in enumerate(f.track.phrases) if ph.time<=(f.track.elapsed or 0))
    if f.pad["loot"].pressed:
        v["burst"] = 0.
    if e.kick or s.drop:
        v["beat"] = 0.
    if e.snap:
        v["snap"] = 0.
        v["hand"] ^= 1
    n = e.beats-v["start"]
    flip = n//8%2
    paired = n//16%2
    scene = s.scene%4
    a = v["burst"]
    hoard = a<10 or (s.storm>.57 and s.drops>0 and s.drive>.35)
    teeth = f.pad["bite"].held or (hoard and v["round"]==2)
    sky = v["round"]>=3
    go = max(s.drive, min(1.,max(0.,10-a)))
    k = min(1.,v["beat"]*1.38)
    snap = min(1.,v["snap"]*1.63)
    v["notes"] *= np.exp(-b/2.15)
    v["ring"] *= np.exp(-b/1.6)
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.128 and v["age"]>.24)
    if note:
        pick = min(6,max(0,round(6*h.pitch)))
        v.update(pitch=h.pitch,age=0.,pick=pick,toss=v["toss"]+1)
        v["notes"][pick] = 1.
        v["ring"][v["toss"]%4] = 1.
    pulse = max(np.exp(-v["age"]/.32),h.level*.66)
    # Onsets launch coins in order of pitch. A kick makes the entire
    # heap jump. The second bounce is shorter and lands much sooner.
    if a==0.:
        for m in range(5):
            v["coins"].append([-.14*m,m%2,.76+.085*m,1.36+.16*m])
    if hoard and (note or e.kick):
        v["coins"] = v["coins"][-6:]+[[0.,v["toss"]%2,.5+.58*h.pitch if note else .96,
                                        1.15+.63*v["pitch"] if note else 1.8]]
    p,r,j = v["p"],v["r"],v["j"]
    y,near,right = v["y"],v["near"],v["right"]
    top,front,u = v["top"],v["front"],v["u"]
    violet,gold,gem = c["amethyst"],c["gold"],c["gem"]
    # The chest's four heavy straps. A block of purple enamel either
    # side of each rivet, with a square black socket between them.
    inv = (right ^ bool(flip)) & bool(paired)
    height = np.where(inv,1-y,y)
    lift = .07+.27*e.rumble+.11*np.sin(v["tick"]*.79)
    slide = height-lift
    hush = not hoard and (s.calm>4 or (s.opened<12 and not s.drops))
    enamel = (abs(slide)<.17)&(abs(slide)>.05)&(near | ((go>.6) & (right==bool(flip))))
    if hush:
        enamel &= right==bool(v["hand"])
    rgb[p[enamel]] = violet*(.52+.36*go)
    stud = (abs(slide)<.029)&near
    rgb[p[stud]] = gold*.88
    # Opposing bolts withdraw on the kick. The snare knocks the latch
    # back along the depth beams, the offbeat lights its little ratchet.
    d = abs(u-.5)
    bolt = ~top & (front | (~v["cross"] & (u>.56))) & (abs(d-.08-.33*k)<.095)
    if hush:
        bolt &= front & (u>.5)
    rgb[r[bolt]] = violet*(.57+.41*go)
    side = ~v["cross"] & top
    latch = side & (abs(u-(1-.91*snap))<.165)
    rgb[r[latch]] = gold*(.26+.73*go)*(1-.6*snap)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    rgb[r[side & (v["edge"]<.118)]] += gem*(hat*.72)
    # The hinged rim on the front and the cross-braces of the box.
    corner = v["face"] & (v["up"] ^ v["east"] ^ bool(v["hand"])) & (v["up"] | (go>.4))
    rgb[j[corner & ~v["diag"]]] = violet*(.51+.45*e.crack)
    socket = v["face"] & v["diag"] & (v["up"] | corner)
    box = (v["east"].astype(int)+2*v["up"].astype(int))
    rgb[j[socket]] = gem*(.2+.8*v["ring"][box[socket],None])
    if not hoard:
        # While waiting for the combination the lid floats free of its
        # matching lower lip and gold begins to seep between them.
        seam = .64+.13*np.sin(v["tick"]*.46)+.08*e.thump
        lip = near & (abs(y-seam)<.073)
        rgb[p[lip]] = c["deep"]*.96
        leak = near & (abs(y-seam+.095)<.023+.052*e.lift)
        rgb[p[leak]] = gold*(.38+.5*e.lift)
        floor = ~top & front & (v["edge"]<.22) & (d<.14+.29*e.rumble)
        rgb[r[floor]] = gold*(.4+.5*e.rumble)
        if hush:
            rgb *= .55
            rgb[r[floor]] = 0
            rgb[j[~v["up"]]] = 0
    else:
        # A split second of solid gold, breaking into seven pieces, which
        # tumble down the sides of the lid as it tips back.
        opening = min(1.,a/1.8)
        pieces = (v["edge"]<.36-.17*opening+.07*e.thump)
        tumble = (u+v["tick"]*.42)%1
        spill = np.where(v["cross"],pieces,(tumble<.25+.13*e.rumble))
        rim = spill & (top if not sky else ~top) & (front | side | (a<8))
        rgb[r[rim]] = gold*(.83+.17*e.rumble)
        line = abs(y-(opening if not sky else 1-opening))
        if a<2.3:
            rgb[p[(line<.16)&(near | (a<2))]] = gold*.8
        flash = v["face"] & (v["up"] ^ sky) & ~v["diag"]
        rgb[j[flash]] = gold*(.67+.3*e.thump)
        if scene in (1,3):
            belt = (abs(height-(.55+.28*np.sin(v["tick"]*1.57)))<.10)
            rgb[p[belt]] = gem*.73
    # A false chest. Two ranks of teeth close towards the centre with
    # each kick and spring apart on the snare.
    if teeth:
        v["jaw"] += ((.06+.36*k-.22*e.crack)-v["jaw"])*(1-np.exp(-b/.12))
        maw = abs(abs(y-.5)-abs(v["jaw"]))
        rgb[p[near & (maw<.093)]] = violet
        rgb[p[near & (maw<.055) & v["inner"]]] = c["ivory"]
        fangs = front & (v["edge"]<.17+.13*e.thump)
        rgb[r[fangs]] = c["ivory"]*.81
    for coin in v["coins"]:
        coin[0] += b
        t = coin[0]/coin[3]
        if not 0<=t<1.55:
            continue
        bounce = t>1
        q = (t-1)/.55 if bounce else t
        high = 4*q*(1-q)*coin[2]*f.knob["bounce"]*(.32 if bounce else 1.)
        if sky or (paired and scene==2):
            high = 1-high
        gap = abs(y-high)
        where = (right==bool(coin[1])) & (near | (a<5 and not bounce))
        if teeth:
            where &= (maw>.08)
        rgb[p[where & (gap<.075)]] = gold*(.65 if bounce else 1.)
        rgb[p[where & (gap<.037) & v["inner"]]] = c["ivory"]
    v["coins"] = [coin for coin in v["coins"] if coin[0]<1.55*coin[3]]
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))
    # Facets remember the notes. A new note replaces its whole setting,
    # even if the same stone is struck twice.
    row = top & front
    pick = v["pick"]
    cells = 6-v["cell"] if flip else v["cell"]
    stones = row & (v["edge"]<.28) & (~v["high"] | (v["notes"][cells]>.13))
    rgb[r[stones]] = (c["deep"]*.39+gem*v["notes"][cells[stones],None]*.61)*s.hero_light
    jewel = row & (abs(u-(6.5-pick if flip else pick+.5)/7)<(.068+.084*pulse)*f.knob["facets"])
    rgb[r[jewel]] = gem*(.72+.52*pulse)*s.hero_light
    rgb[r[jewel & v["high"] & (cells==pick)]] += c["ivory"]*pulse*s.hero_light
    rgb *= min(1.,.17+3.5*f.energy)
