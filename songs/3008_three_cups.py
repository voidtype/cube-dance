"""Mind Games. Bend a card table up around the two front posts. Three
oxblood cups swap on bass attacks, the little brass studs giving away which
is which. Watch the ivory pea through the gap when a rim tips. In the break
the hands open the cups one by one. At the drop all three lift, each with a
pea. Then none. The real one is in the dealer's sleeve at the top.
The next deal turns the whole table upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mind Games", "artist": "Emperor", "bpm": 172.0, "seconds": 360}
SWATCHES = {"cup": "#b30920", "lip": "#ff3726", "stud": "#ff953f", "pea": "#fff5cb",
            "felt": "#008957", "cuff": "#21eb99"}
KNOBS = {"shuffle": Knob(1.,.5,1.85), "tip": Knob(1.,0.,1.8)}
PADS = {"reveal": Pad("hold","pea"), "switch": Pad("fire","cup")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    deep = cube.rails & (abs(x)>abs(z))
    faces = []
    for sign in (1,-1):
        # Unroll both halves of the front square, including the crossed lacing.
        across = np.sign(x)*np.where(cube.posts, 2+sign*y, abs(x))
        cloth = np.where(z>.9,1.,.4).astype(np.float32)
        front = ~deep & (z>0)
        table = np.flatnonzero(front & (cube.posts | (y*sign<0)))
        hands = np.flatnonzero(front & (cube.posts | (y*sign>0)))
        sleeve = np.sign(x)*np.where(cube.posts, 2-sign*y, abs(x))
        side = np.flatnonzero(deep)
        faces.append((table,across[table],cloth[table],hands,sleeve[hands],
                      side,z[side],y[side]*sign<0))
    return dict(score=Score(), hero=Hero("bass",43,210), faces=faces,
                order=[0,1,2], swap=(0,1), move=1., step=0, pocket=0,
                base=0, deal=0, tick=0., heel=9., snap=9., tap=9., low=0., hand=1)


def draw(rgb, ids, mask, tone, amount):
    j = np.flatnonzero(mask)
    if j.size:
        k = ids[j]
        for a in range(3):
            rgb[k,a] += tone[a]*amount


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",43,210),order=[0,1,2],move=1.,step=0,base=0,
                 deal=0,tick=0.,heel=9.,snap=9.,tap=9.,low=0.,hand=1,pocket=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    v["heel"] = 0. if e.kick else v["heel"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["tap"] += b
    if e.snap:
        v["hand"] *= -1
    if s.drop:
        deal = s.drops
        if f.track and f.track.phrases:
            seq = f.track.phrases
            deal = max(deal,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                  for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(deal=deal,base=e.beats,move=1.,order=[0,1,2],heel=0.,tap=0.,snap=0.)
    n = e.beats-v["base"]
    t, deal = v["tick"],v["deal"]
    scene = (s.scene+deal)%3
    trick = s.since<12
    up = int(deal>0 and deal%2==0 and (s.calm<6 or trick))
    table,u,lane,hands,r,side,z,bottom = v["faces"][up]
    go = max(s.drive, float(trick))
    low, snap, heel = v["low"],v["snap"],v["heel"]
    # Swap two cups on a bass onset. Complete the last pass first, so
    # rapid growls still make a distinct move, even halfway through a deal.
    v["move"] = min(1.,v["move"]+b*f.knob["shuffle"]*(.93+go*.87+.42*h.pitch))
    if (h.note or (e.kick and v["tap"]>.82) or f.pad["switch"].pressed) and s.since>1.6:
        order = v["order"]
        v["step"] += 1
        i = (v["step"]+n//8)%2
        j = i+1
        if scene==2 and v["step"]%3==0 or f.pad["switch"].pressed:
            i,j = 0,2
        order[i],order[j] = order[j],order[i]
        v.update(swap=(i,j),move=0.,tap=0.,pocket=j)
    m = v["move"]
    glide = m*m*(3-2*m)
    hop = 4*m*(1-m)
    # The green baize concertinas under the heavy bass, then the dealer
    # slaps it flat. Kick throws two red chips down the sides.
    radius = abs(z)
    felt = (.13+.31*low+.08*go)
    draw(rgb,side,bottom & (radius<felt),c["felt"],.53+.34*go)
    draw(rgb,side,bottom & (abs(z-.76+1.98*heel)<.31),c["lip"],.43+.57*go)
    draw(rgb,side,~bottom & (abs(z+.74-1.8*snap)<.27),c["cuff"],.38+.44*go)
    if trick:
        draw(rgb,side,~bottom & (abs(radius-.48)<.25),c["cup"],1.)
    # Sleeves dart in from opposite sides. The fingers meet at the middle
    # of the top rail, then separate, leaving a slit for the stolen pea.
    reach = min(1.,snap*1.88)
    tip = 1.55*(1-reach)**2+.13+.49*min(1.,max(0.,snap-.68))
    if not trick and n//16%2:
        tip += .33*np.sin(1.4*t)
    d = abs(r)-tip
    both = trick or n//8%2
    pick = (r*v["hand"]>0) | bool(both)
    draw(rgb,hands,pick & (d>.14) & (d<.41+.24*go),c["felt"],.58+.41*go)
    draw(rgb,hands,pick & (abs(d)<.103),c["cuff"],.34+.32*e.crack)
    draw(rgb,hands,(abs(abs(r)-2.65+2.86*heel)<.25),c["lip"],go*.84)
    # A tell on each hat, stitches in the unused sleeve.
    draw(rgb,hands,(abs(r)<1.) & (np.cos(17*r)>.69),c["stud"],min(.44,1.54*e.air))
    gather = max(0.,1-s.togo/8) if not trick else 0.
    shut = s.light*(1-.82*gather)
    rgb *= shut
    # Three cup centres on the U. The cup passing behind the other loses
    # its outer strip. One, two and three studs travel with their cups.
    empty = 4.4<=s.since<6.5
    vanish = 6.5<=s.since<9.
    show = s.since<4.4 or f.pad["reveal"].active
    margin = 1.45+.31*low+.31*np.exp(-heel/.36)
    if scene==1 and not trick:
        margin += .25*np.sin(t*.89)
    for slot,which in enumerate(v["order"]):
        i,j = v["swap"]
        other = j if slot==i else i if slot==j else slot
        pos = (other-1+(slot-other)*glide)*margin
        moving = slot!=other
        tilt = hop*(1 if slot==i else -1) if moving else 0.
        hand = (slot==int(t/2)%3) if go<.4 else (slot==v["pocket"])
        reveal = 1. if show else 0. if empty else hand*max(np.exp(-v["tap"]/.67),.47*(go<.4))
        lift = min(1.,reveal*f.knob["tip"])
        delta = u-pos+.13*tilt*(lane-.7)
        wide = .37+.125*low+.08*e.thump+.105*trick
        gap = abs(delta)
        base = (gap<wide) & (gap>.28*lift) & (lane>.5 if tilt<-.42 else True)
        if not vanish:
            level = (.60+.29*go+.22*trick)*shut
            draw(rgb,table,base,c["cup"],level)
            draw(rgb,table,base & (gap>wide-.105),c["lip"],level*.79)
            # Wrap the brass marks all the way around so they read from the floor.
            for mark in range(which+1):
                stud = abs(delta-(mark-.5*which)*.235)<.078
                draw(rgb,table,base & stud,c["stud"],level*1.33)
        # Every bass note exposes the pea for an instant, unless the cups
        # are deliberately empty. All three are shown in the first flourish.
        honest = go>.4 or which==1
        if (show or (honest and hand and not empty and not vanish)) and reveal>.04:
            pea = abs(delta-.055*np.sin(4*t))<.19*lift
            draw(rgb,table,pea,c["pea"],(.46+.61*reveal)*s.hero_light*(1-.52*gather))
    if vanish or empty:
        k = min(1.,max(0.,(s.since-5.7)/.91))
        secret = abs(r-(1 if deal%2 else -1)*(.99+1.44*(1-k)**2))
        draw(rgb,hands,secret<.32,c["stud"],.84*k)
        draw(rgb,hands,secret<.16,c["pea"],1.1*k)
    if vanish:
        draw(rgb,hands,(abs(r)>.36)&(abs(r)<1.72)&(np.cos(r*7+2*t)>.05),c["cup"],.87)
    np.minimum(rgb,.85,out=rgb)
    rgb[:,1] *= .83
    rgb *= min(1.,.24+f.energy*3.5)
