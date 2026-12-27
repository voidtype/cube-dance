"""Facade. Four tiers of iced cardboard in a shop window. A silver dragee rolls
off with the snare and punches a hole in the bottom. Each bass attack lifts
another skirt of icing to show the kraft paper. The kick boots out the base.
On the drop the frosting unrolls down the glass, leaving copper roaches running
out of the boxes. The second time the cake splits from the waist both ways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Facade", "artist": "Noisia", "bpm": 172.0, "seconds": 362}
SWATCHES = {"ice": "#fff1db", "silver": "#91cfff", "paper": "#aa430e",
            "copper": "#ff5208", "shell": "#ffb24c"}
KNOBS = {"piping": Knob(1., .45, 1.45), "scuttle": Knob(1., .25, 2.)}
PADS = {"peel": Pad("fire", "copper"), "pearls": Pad("hold", "silver")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # A continuous path from the centre of the crown to the centre of the base.
    post, cap = cube.posts, cube.corners
    beam = np.where(abs(x) < abs(z), x, z)
    u = np.where(post, y, beam)
    path = np.where(post, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    path = np.where(cap, np.where(y>0, 1., 3.), path)
    front = (z > .96)
    hem = (y < -1) & ~cap & cube.rails
    crown = (y > 1) & ~cap & cube.rails
    fold = np.floor((1+y)*2).clip(0,3).astype(int)
    lace = np.abs(4*beam - np.rint(4*beam))
    # Forward chords carry the thick sugar piping. The paper behind has bare seams.
    return dict(hero=Hero("bass", 48, 224), score=Score(), x=x, y=y, z=z, u=u,
                post=post, cap=cap, hem=hem, crown=crown, front=front, fold=fold,
                tier=(1+y)*2-fold, lace=lace, diagonal=cube.diagonals,
                glass=np.where(front,1.,np.where(z<-.96,.29,.53)).astype(np.float32),
                path=path, left=x<0, outer=(np.abs(cube.xyz)>1.22).sum(1)>=2,
                delay=(.35*np.where(post,0,np.where(crown,1,2))+.06*((np.abs(cube.xyz)>1.22).sum(1)>=2)+.18*(z<0)).astype(np.float32),
                flank=(z>-.85)&~front, rim=(abs(x)>1.22)|(abs(y)>1.22), time=0., kick=9., fall=99.,
                slot=0, split=False, side=0, beads=[], start=0, swarm=0.,
                speed=0., lift=np.zeros(4,np.float32), twitch=0., loose=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9.,fall=99.,beads=[],swarm=0.,start=0,loose=0.,twitch=0.,hero=Hero("bass",48,224))
        v["lift"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    v["fall"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if s.drop or f.pad["peel"].pressed:
        v.update(fall=0., split=s.drops%2==0, start=e.beats, swarm=1.)
    t, age = v["time"], v["fall"]
    count = e.beats-v["start"]
    flip, pair, act = count//8%2, count//16%2, count//32%3
    big = max(0.,min(1.,(12-age)/3))
    go = max(big,s.drive)
    v["swarm"] += (float(age<14 or (s.drops and s.storm>.54 and s.calm<4))-v["swarm"])*(1-np.exp(-b/2))
    bugs = v["swarm"]
    v["lift"] *= np.exp(-b/.95)
    v["twitch"] *= np.exp(-b/.35)
    if h.note:
        v["slot"] = (v["slot"] + (3 if flip else 1))%4
        v["lift"][v["slot"]] = 1.
        v["twitch"] = 1.
    v["loose"] += (h.level-v["loose"])*(1-np.exp(-b/.12))
    bass = v["loose"]
    v["speed"] += b*(.28+.56*bass+1.42*v["twitch"])*f.knob["scuttle"]
    x, y, z, u = v["x"], v["y"], v["z"], v["u"]
    front, cap, post = v["front"], v["cap"], v["post"]
    view = v["glass"]
    # Only the front is fully dressed. Re-pipe a level at a time after each break.
    level = 1+(int(t)//8)%4
    mask = front | (v["flank"] & v["rim"] & (go>.45))
    show = mask & (~post | (v["fold"]<level) | (go>.45) | (v["fold"]==v["slot"]))
    k = v["kick"]
    def add(tone, a):
        a = a.astype(np.float32,copy=False)
        for channel in range(3):
            rgb[:,channel] += a*c[tone][channel]

    # The shop light swivels away from whichever corner has just come loose.
    spot = .82*np.sin(t*.39)+.22*np.cos(t*.63)
    light = (.42+.36*np.maximum(0.,1-abs(x-spot)*.65)+.13*e.air)*view
    dist = abs(y) if v["split"] else 1.28-y
    curl = dist - (1.45 if v["split"] else 1.7)*age
    sugar = np.clip(6*curl,0,1) if age<2 else 1-bugs
    apron = v["tier"]
    lift = v["lift"][v["fold"]]*(.36+np.float32(.64)*(v["left"]==bool(flip)).astype(np.float32))
    base = .10+.43*lift+.12*bass
    tier = post & (apron>base) & (apron<base+.42*f.knob["piping"])
    trim = (v["crown"]|v["hem"]) & (v["lace"]<(.24+.07*go)*f.knob["piping"])
    bead = (v["lace"]<.09) & ~post & ~cap
    stamp = np.abs(x-spot)<.47+.28*go
    sugarwork = tier | (trim & (stamp | (go>.42) | v["hem"])) | (cap & (v["diagonal"] | (stamp & v["outer"])))
    add("ice",(sugarwork & show)*light*sugar)
    add("silver",((post & (abs(apron-base)<.079)) | bead)*show*sugar*view*(.55+.4*e.air))
    add("paper",(post & show)*(apron<base)*(.42+.55*lift)*view*sugar)
    # The kick knocks a wedge out from underneath, into both lower corners.
    gap = abs(u) - min(.98,2.1*k)
    shoe = v["hem"] & (abs(gap)<.39) & (k<.79)
    add("copper",shoe*(.24+.76*go)*view)
    add("shell",shoe*(abs(gap)<.13)*go*view)
    if age<2:
        add("ice",(abs(curl)<.29)*(z>-.2)*.86)
    if bugs>.04:
        # A broken carton. One thick strut at a time buckles under the sub.
        board = post & (apron<.16+.32*lift) & front
        add("paper",(board | (cap & v["diagonal"] & front))*bugs*(.65+.5*bass)*(.35+.65*view))
        # Segmented wing cases, with small glints at the head and paired feelers.
        # The first brood scatters from the feet. Later broods ricochet and divide.
        q = u if act!=1 else abs(u)*1.55
        direction = np.sign(x)*(1-2*flip) if pair else 1.
        if age<3:
            q = np.where(post,y+1,abs(u))
            if v["split"]:
                q = np.where(post,abs(y),1-abs(u))
            travel = age*1.55
        else:
            q = q*direction
            travel = v["speed"] if act!=2 else 1.6*np.sin(v["speed"])
        stride = 1.24 if not pair else 1.05
        tail = (travel-q+v["delay"])%stride
        body = (tail<.24+.09*bass) | ((tail>.37)&(tail<.44))
        strength = (.42+.58*view)*bugs*(~cap & (front | v["flank"] | ((z<-.85) & (post==bool(pair)))))*(.74+.26*go)
        add("copper",body*strength)
        add("shell",(tail<.102)*strength*(.62+.55*v["twitch"]))
        add("shell",(cap & front & ~v["diagonal"] & (v["left"] ^ (y>0) ^ bool(flip)))*view*bugs*(.45+.51*e.crack))
    rgb *= s.light*(.25+.75*min(1,max(0,s.togo/8)))*(.91+.31*big)

    # Gravity carries a pearl down a front post. At impact it cuts a black socket.
    if e.snap or (f.pad["pearls"].held and e.beat) or s.drop:
        v["side"] ^= 1
        v["beads"] = v["beads"][-2:]+[[0.,v["side"],bool(big or f.pad["pearls"].held)]]
    for pearl in v["beads"]:
        a, side, both = pearl
        pearl[0] += b
        center = min(3.66,.35+a*1.8+a*a*1.2)
        d = center-v["path"]
        mask = front & ((v["left"]==side)|both)
        if a>1.1:
            rgb[mask & (abs(d)<.27)] *= .06
        else:
            add("silver",mask*np.clip(1.4-abs(d)*5,0,1)*s.hero_light)
            add("silver",mask*(d>.29)*(d<.77)*.27*s.hero_light)
    v["beads"] = [p for p in v["beads"] if p[0]<1.7]
    rgb *= min(1.,.24+f.energy*3)
