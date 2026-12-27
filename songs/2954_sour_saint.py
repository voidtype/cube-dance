"""Drizzle eats a limestone saint. The hood sits on one front shoulder, a sulphur
halo cut into it, with a ragged robe and a pool of verdigris underfoot. Every
growl opens the eye. The snare chips the marble and kicks throw up caustic spray.
At the drop the neck gives way. The head falls, bounces and rolls on the bass
while two horns grow out of the stump. The second fall splits it into two
counter-rolling halves with twin acid halos.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Drizzle - Black Sun Empire VIP", "artist": "Black Sun Empire, Audio", "bpm": 174.0, "seconds": 339}
SWATCHES = {"chalk": "#e1ead8", "sulphur": "#b5ff03", "stain": "#008c77", "rot": "#437b04"}
KNOBS = {"drizzle": Knob(1., .15, 2.), "weight": Knob(1., .5, 1.6)}
PADS = {"topple": Pad("fire", "chalk"), "horns": Pad("hold", "sulphur")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T.copy()
    lane = g.lane.astype(np.float32)
    # Unwrap the plinth at the back. Zero is the centre of the front.
    floor = np.where(np.abs(x) > np.abs(z), np.sign(x)*(2-z),
                     np.where(z > 0, x, np.sign(x)*(4-x*np.sign(x))))
    # Cache just the surfaces each object could ever touch.
    paths = {}
    for side in (-1,1):
        off = x*side-.94
        radius = off**2+(z-.94)**2
        i = np.flatnonzero(radius<.84)
        paths[side] = i,radius[i],off[i],y[i]
    i = np.flatnonzero(y<.16)
    paths[0] = i,floor[i],y[i]+.93
    rim = np.flatnonzero((np.abs(y+.93)<.15) & (z>-.26))
    cloth = np.flatnonzero((np.abs(x)>.78)&(z>.76)&(y>-.81)&(y<.54))
    crown = np.flatnonzero((z>.8)|(y>.76))
    return dict(paths=paths, pool=(rim,floor[rim]),cloth=cloth,crown=crown,score=Score(), bass=Hero("bass", 48, 235), x=x, y=y, z=z,
                chisel=np.where(g.grain>.37,1.,.38).astype(np.float32),
                horns=np.flatnonzero(cube.diagonals & (z>0) & (y>0)),
                drips=(y*1.93 + .53*x + .76*z + lane*3), speed=.42+lane*.46,
                seam=(11*(y+.18*x+.16*lane)+1.2*np.sin(4*y))[cloth],
                strike_dist=[1-y+np.abs(z-.94)*.77+.64*np.abs(x-side*.94) for side in (-1,1)],
                tips=(np.hypot(np.abs(x)-.94,y-.94)+.86*np.abs(z-.95))[crown],
                base=np.hypot(np.abs(x)-.94,y+.94)+.66*np.abs(z-.95),
                t=0., fall=999., roll=0., push=0., gust=0., kick=9., chip=9.,
                side=1, strike=1, split=False, chipped=0., bite=9.)


def paint(rgb, c, level, index=None):
    hot = np.flatnonzero(level>.001)
    if hot.size:
        amount = level[hot].astype(np.float32,copy=False)
        where = hot if index is None else index[hot]
        for j in range(3):
            rgb[where,j] += c[j]*amount


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(bass=Hero("bass", 48, 235), fall=999., roll=0., push=0., gust=0.,
                 kick=9., chip=9., bite=9., chipped=0., split=False)
    h = v["bass"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    t, x, y, z = v["t"], v["x"], v["y"], v["z"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["chip"] = 0. if e.snap else v["chip"]+b
    v["bite"] = 0. if h.note else v["bite"]+b
    if e.snap:
        v["strike"] *= -1
        v["chipped"] = min(1.,v["chipped"]+.033)
    if s.drop or f.pad["topple"].pressed:
        split = s.drops%2 == 0 and s.drops > 0
        if s.drop and f.track and f.track.phrase:
            parts = f.track.phrases
            split = sum(p.kind == "chorus" and (not i or parts[i-1].kind != "chorus")
                        for i,p in enumerate(parts) if p.time <= (f.track.elapsed or 0))%2 == 0
        v.update(fall=0., roll=0., push=0., split=split, chipped=0., kick=0., chip=0.)
    else:
        v["fall"] += b
    if s.calm > 6 and 12 < v["fall"] < 999:
        v.update(fall=999., side=-v["side"], chipped=0.)
    age, side = v["fall"], v["side"]
    fallen = age < 999
    first = max(0.,min(1.,10-age))
    drive = max(s.drive,first)
    act = s.scene%4
    power = .31+.52*drive+.17*s.storm
    pinch = min(1.,max(.12,s.togo/10))
    # Slant the streaks across each strip separately. Eroded patches become pinholes.
    v["gust"] += b*(.34+.58*drive+.2*e.air)*f.knob["drizzle"]
    rain = v["drips"] + v["speed"]*v["gust"] + .23*np.sin(.36*t+x)
    tail = rain-np.floor(rain)
    wet = np.clip(1-tail/(.095+.055*drive),0,1)
    paint(rgb,c["sulphur"],wet*wet*(.32+.45*e.air+.22*drive)*(.63+.37*z))
    # The front folds of the robe are progressively eaten away from the neck down.
    cut = .5+.5*np.sin(v["seam"]+.41*t)
    worn = v["chipped"] if not fallen else .45+.27*np.sin(t*.3)
    i = v["cloth"]
    robe = y[i] < (.53-.31*worn if not fallen else .07+.28*np.sin(t*.43+x[i]))
    paint(rgb,c["chalk"],robe*(cut>.38+.44*worn)*(.25+.38*cut)*(.66+.34*drive),i)
    paint(rgb,c["stain"],robe*(cut<.09)*(.56+.4*e.rumble),i)
    # A pool with a broken tide mark, split on the second impact.
    rim,r = v["pool"]
    tide = np.sin(r*(7 if v["split"] else 3.4)+t*(.45+drive)+.8*e.rumble)
    paint(rgb,c["stain"],(tide>.13)*(.51+.41*drive+.48*e.rumble),rim)
    kick = v["kick"]
    if kick < 1.12:
        d = v["base"]-.14-1.65*kick
        foam = np.clip(1.2-np.abs(d)*4.9,0,1)
        paint(rgb,c["sulphur"],foam*power*min(1.,(1.12-kick)*3))
    # Split off chunks on alternate shoulders. During the storm they hit the rear braces too.
    chip = v["chip"]
    if chip < 1.65:
        run = v["strike_dist"][int(v["strike"]>0)]
        shell = np.clip(1.4-np.abs(run-.32-chip*2.16)*6.8,0,1)
        paint(rgb,c["chalk"],shell*v["chisel"]*power*min(1.,1.65-chip))
    horns = f.pad["horns"].held or fallen
    if horns:
        grow = 1. if f.pad["horns"].held else min(1.,age*.77)
        # The two tips hook inwards from the broken shoulders, then fold back into depth.
        reach = (.27+.37*h.level+.17*e.thump)*grow
        i = v["crown"]
        q = v["tips"] + (.24*(x[i]*v["strike"]<0) if act%2 else 0.)
        if act >= 2:
            q = q+.26*np.sin(9*x[i]+t)*np.maximum(0,1-z[i])
        jag = (q < reach) & (q>.13)
        paint(rgb,c["rot"],jag*(1.05+.6*first),i)
        paint(rgb,c["sulphur"],jag*np.clip(1-(reach-q)*3,0,1)*1.18,i)
        rgb[v["horns"]] += c["sulphur"]*(.6+.36*first)
    rgb *= s.light*pinch*(.78+.22*first)*(1-.17*h.shine)

    # Follow one eye all the way down the post, including a small bounce, then around
    # the two front bends. Bass attacks add angular momentum, not just brightness.
    roll = max(0.,age-1.64) if fallen else 0.
    if roll > 0:
        if h.note:
            v["push"] += .29+.21*h.pitch
        step = v["push"]*(1-np.exp(-b/.27))
        v["push"] -= step
        v["roll"] += (b*(.26+.52*e.rumble)+step)/f.knob["weight"]
    turn = v["roll"]
    for sign in ([side,-side] if v["split"] else [side]):
        if roll == 0:
            height = .93 - (1.86*min(1.,age/1.64)**2 if fallen else 0)
            i,r2,off,vertical = v["paths"][sign]
            dist = np.sqrt(r2+(vertical-height)**2)
            angle = vertical-height+off
        else:
            reach = (1.48,2.26,1.05,1.8)[act]
            centre = sign*(.94*np.cos(turn)+reach*.64*np.sin(turn))
            hop = .44*max(0.,1-roll/1.15)*abs(np.sin(roll*3.9))
            i,r,vertical = v["paths"][0]
            angle = r-np.float32(centre)
            dist = np.sqrt(angle**2+(vertical-np.float32(hop))**2)
        size = (.32 if v["split"] else .43)+.11*h.level+.085*first-.05*v["chipped"]
        iris = np.abs(angle-.24*np.sin(3*turn+.9*h.pitch))<.067+.055*h.level
        face = dist<size
        rgb[i[dist<size+.085]] *= .03
        strength = (.84+.28*h.level+.15*first)*s.hero_light*(.31+.69*pinch)
        paint(rgb,c["chalk"],face*(~iris)*(.58+.42*(dist<.72*size))*strength,i)
        paint(rgb,c["sulphur"],face*iris*strength*(.57+.92*np.exp(-v["bite"]/.38)),i)
        paint(rgb,c["sulphur"],(np.abs(dist-size-.12)<.044)*strength,i)
    rgb *= min(1.,.23+3*f.energy)
