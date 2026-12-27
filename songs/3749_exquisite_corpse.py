"""Where I End and You Begin. A folded drawing, chalk above and blood orange
below. A many-eyed head and a clawed tail independently follow the voice
and the bass, stopping at the black crease. The page snaps open and they
join up. The head eats its way along the tail. On the second opening the
tail grows another mouth and they take turns swallowing one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Where I End and You Begin", "artist": "Radiohead", "bpm": 122.09, "seconds": 269}
SWATCHES = {"chalk": "#e3ffdf", "shadow": "#789677", "pupil": "#faff99",
            "blood": "#ff3906", "gum": "#ff8747"}
KNOBS = {"bite": Knob(1., .35, 1.55), "fold": Knob(1., .3, 1.65)}
PADS = {"gulp": Pad("fire", "pupil"), "unfold": Pad("hold", "blood")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Lay both drawings flat along the front perimeter. Each half is two edges long.
    u = np.where(abs(x)>abs(y), np.where(x<0,y,4.6-y),
                 np.where(y>0,2.3+x,6.9-x))/2.3
    u = u%4
    face = np.flatnonzero((z>.98) & (cube.corners | cube.posts | (abs(x)<1.001)))
    side = np.flatnonzero(cube.rails & (abs(z)<.999))
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(), hero=Hero("voice",360,1080), bass=Hero("bass",54,212),
                face=face, u=u[face], outer=((abs(x)>1.23)|(abs(y)>1.23))[face],
                cross=cube.diagonals[face], side=side, rear=rear, x=x, y=y, z=z,
                time=0., voice=.46, pitch=.46, hit=9., stamp=9., slash=9., gulp=9.,
                curl=0., step=0, unfold=0., act=0, low=0., last=0., jaw=0., turn=0.)


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1080), bass=Hero("bass",54,212), time=0.,
                 hit=9., stamp=9., slash=9., gulp=9., curl=0., step=0, unfold=0.,
                 act=0, low=0., last=0., jaw=0., turn=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear, f.dt/s.span
    b = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(act=s.drops, turn=0., step=0)
        if f.track and f.track.phrase:
            v["act"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    second = v["act"]>=2
    rush = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive, rush)
    v["time"] += db
    t = v["time"]
    v["stamp"] = 0. if e.kick or s.drop else v["stamp"]+db
    v["slash"] = 0. if e.snap else v["slash"]+db
    v["hit"] += db
    v["gulp"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["hit"]>.33):
        v.update(pitch=h.pitch,hit=0.)
    v["voice"] += (v["pitch"]-v["voice"])*(1-np.exp(-db/.2))
    sing = max(h.level,np.exp(-v["hit"]/.51))
    # The bass keeps walking even through a held vocal. Its landings are
    # independent of the drum that flattens the feet.
    if b.note or (e.kick and b.level>.28):
        v["step"] += 1
        v["curl"] += (.13+.15*b.pitch)*(-1 if s.scene%2 else 1)
    if f.pad["gulp"].pressed or s.drop:
        v["gulp"] = 0.
    v["low"] += (max(e.rumble,b.level)-v["low"])*(1-np.exp(-db/.13))
    v["last"] += (v["curl"]-v["last"])*(1-np.exp(-db/.16))
    low = v["low"]
    joined = (v["act"] and s.storm>.62) or f.pad["unfold"].held or v["gulp"]<3
    v["unfold"] += (float(joined)-v["unfold"])*(1-np.exp(-db/(.095 if joined else 1.3)))
    flat = v["unfold"]
    # Each swallow inverts more paper. For the second chorus the lower
    # drawing pushes back for eight beats and grows its own set of teeth.
    v["turn"] += db*flat
    turn = v["turn"]
    phase = (turn%8)/8
    push = (1-np.cos(phase*2*np.pi))*.5
    return_bite = second and int(turn/8)%2 == 1
    direction = -1 if return_bite else 1
    swallow = max(push, max(0.,1-abs(v["gulp"]-1.6)/1.6))
    v["jaw"] += (min(1.36,swallow*f.knob["bite"]*(.83+.38*low)) - v["jaw"])*(1-np.exp(-db/.19))
    # Move the meeting point and the opposite fold separately. The black cut
    # is fixed at waist height while the page is shut.
    # Take the drawing by the opposite edge on alternate verses.
    reverse = (int(t/16)%2 == 1) if flat<.02 else second
    u = (2-v["u"])%4 if reverse else v["u"]
    fold = (1-flat)*(.14+.083*np.sin(.81*t)+.09*(1-low))*f.knob["fold"]
    shift = flat*(.18*np.sin(turn*.78) + (.48 if second else .24)*np.sin(turn*.39))
    a = (u-shift)%4
    jaw = 2+direction*flat*v["jaw"]
    opening = min(1.,t/28) if not v["act"] else 1.
    reach = .37+.25*np.cos(.78*t)+.29*(.5-v["voice"])
    nose = jaw-fold-(1-flat)*max(.05,reach)
    nose -= .48*(1-opening)
    root = fold+.04*(1-flat)
    tail = jaw+fold+(1-flat)*(.12+.28*(1-low))
    end = 4-fold-.98*(1-opening)
    d = nose-a
    q = a-tail
    i = v["face"]
    ink = (.45+.25*go+.21*rush)*(.65+.35*opening)
    # Wide head with three hollow eyes. Each syllable snaps the crest upright.
    band = (a>=root)&(d>=0)
    arch = (.12+.08*np.sin(.71*t)+.21*sing)
    ribs = ((d*5.2+arch+v["voice"])%1 < .53+.21*rush)
    spine = v["outer"] & ~v["cross"]
    eyes = abs((d-.17+.105)%.21-.105)
    eye = (d<.65)&(d>.065)&(eyes<.072)
    pupil = eye & (eyes<.028)
    crest = band & (d>.64) & (d<.71+1.1*sing) & ribs
    chalk = band & ((spine & (d>.61)) | crest | (eye & ~pupil) | (d<.086))
    rgb[i[chalk]] += c["chalk"]*ink*(.75+.25*sing)
    rgb[i[pupil & band]] += c["shadow"]*.16
    # Claws contract in bass steps, then strike out along the underside.
    tread = (q*3.6+v["last"])%1
    foot = np.exp(-v["stamp"]/.38)
    claws = (q>=0)&(a<end)
    flesh = (tread<.42+.22*low+.18*foot) | (spine & (q<.78+.54*low))
    rgb[i[claws & flesh]] += c["blood"]*(.53+.38*go+.24*foot)*(.45+.55*opening)
    nail = (tread<.092+.084*foot) | ((q<.45)&return_bite&(tread>.58))
    rgb[i[claws & nail]] += c["gum"]*(.55+.35*low)
    # Six tiny ends of lines just cross the crease. They become vertebrae.
    stubs = abs(a-2)
    stubs = np.minimum(stubs,2-stubs)
    nib = fold*(.59+.30*(v["step"]%3))
    stubs = (abs(stubs-nib)<.055)&~v["outer"]
    rgb[i[stubs]] += c["gum"]*(.42+.48*low)
    if flat>.02:
        seam = (abs(a-jaw)<.091)|(abs(a-2)>1.91)
        rgb[i[seam]] = c["pupil"]*(.67+.32*rush)*flat
    # Clapping the paper makes a pair of cuts down the long sides.
    i = v["side"]
    depth = (1-v["z"][i])*.5
    upper = v["y"][i]>0
    slit = abs(depth-v["slash"]*1.12)<.13+.08*rush
    toe = abs(depth-.62*min(1.,v["stamp"]*1.6)) < .11+.11*low
    rgb[i[upper & slit]] += c["chalk"]*(.38+.47*go)
    rgb[i[~upper & toe]] += c["blood"]*go*(.32+.65*foot)
    if flat>.02:
        # As it stands up, the drawing leaves a carbon copy on the two rear legs.
        i = v["rear"]
        leg = v["y"][i]*np.sign(v["x"][i])
        back = (abs(leg-.76*np.cos(turn*1.57))<.31+.22*rush)
        rgb[i[back]] += c["blood"]*flat*(.41+.32*rush)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    i = v["face"]
    mouth = band & (d < .10+.12*sing)
    rgb[i[mouth]] = c["pupil"]*(.65+.42*sing)*s.hero_light
    rgb *= min(1.,.09+f.energy*3.2)
