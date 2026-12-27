"""Leopard Slug. Hanging from a black thorn, a spotted olive slug and a
mauve wart on the opposite post shrink by the night. The growl sends a
contraction down its foot. The twin feelers taste the sharp notes while
the kick jars drops of slime off the thorn. On the drop both parasites
balloon, twitch and pop together. The splashes stick, then crawl back
as a pair of slugs trying to swallow each other's tails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Leopard Slug - Original Mix", "artist": "Noisia", "bpm": 172.0, "seconds": 249}
SWATCHES = {"skin": "#99be0d", "belly": "#d9ff47", "slime": "#4f7214",
            "wart": "#b243a9", "ooze": "#ff87cb", "eye": "#f3ffe1"}
KNOBS = {"girth": Knob(1.,.64,1.36), "feeler": Knob(1.,.35,1.55)}
PADS = {"pop": Pad("fire","ooze"), "crawl": Pad("hold","belly")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the front square, starting at the thorn. The two
    # truss chords on either side of the thorn carry the feelers.
    i = np.flatnonzero((z>.73) & (cube.posts | cube.corners | (np.abs(x)<.78)))
    a,b = x[i],y[i]
    d = np.where(np.abs(a)>np.abs(b),
                 np.where(a<0,.5-.5*b,2.5+.5*b),
                 np.where(b<0,1.5+.5*a,3.5-.5*a))
    # Round the corners so the mantle moves freely over the lacing.
    d = np.rint(d)-np.sign(np.rint(d)-d)*np.maximum(0,np.abs(np.rint(d)-d)-.085)*1.19
    d = np.where(cube.corners[i],np.rint(d)+.32*(np.abs(a)-np.abs(b))*np.sign(a*b),d)
    side = np.flatnonzero(cube.rails & (np.abs(x)>.755) & (np.abs(z)<.76))
    lane = np.zeros(cube.n,'f')
    for r in cube.runs:
        lane[r] = cube.rng.uniform()
    outer = z[i]>.88
    return dict(h=Hero("lead",282,675),growl=Hero("bass",48,245),score=Score(),
                front=i, d=d.astype('f'), side=side, lane=lane[i],
                edge=outer, lace=cube.diagonals[i], after=np.zeros((len(i),3),"f"),
                thorn=cube.posts[i] & (a<0) & (np.abs(a)>.88) & ~outer,
                p=(.5-.5*z[side]).astype('f'), upper=y[side]>0, left=x[side]<0,
                shell=(9*lane[i]+3.2*a+1.8*b).astype('f'), clock=0., start=0,
                kick=9., clap=9., bite=9., twitch=9., pitch=.4, low=0.,
                burst=99., crawl=0., turn=1, eye=0, squeeze=0.)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.008)
    if len(j):
        rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",282,675),growl=Hero("bass",48,245),
                 clock=0.,start=0,kick=9.,clap=9.,bite=9.,twitch=9.,low=0.,
                 burst=99.,crawl=0.,turn=1,eye=0,squeeze=0.)
        v["after"].fill(0.)
    h,g = v["h"],v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g.hear(f.audio,e,f.dt,s.span)
    if s.drop or f.pad["pop"].pressed:
        v.update(burst=0.,start=e.beats,crawl=0.,turn=1 if s.drops%2 else -1)
    v["clock"] += b
    t, age = v["clock"],v["burst"]
    v["burst"] += b
    n = e.beats-v["start"]
    flip, scene = n//8%2,s.scene%3
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bite"] = 0. if g.note else v["bite"]+b
    v["twitch"] += b
    if h.note or (h.on and v["twitch"]>.27 and abs(h.pitch-v["pitch"])>.17):
        v.update(eye=1-v["eye"],pitch=h.pitch,twitch=0.)
    v["low"] += (.58*e.rumble+.42*g.level-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["squeeze"] += b*(.39+.79*low+.44*g.pitch)
    puff = max(0.,min(1.,(11-age)*.5))
    go = max(s.drive,puff)
    tense = np.clip(1-s.togo/10,0,1)
    kick,clap = v["kick"],v["clap"]
    chase = (age>3.3 and (age<16 or s.drops and s.calm<5)) or f.pad["crawl"].held
    if chase:
        v["crawl"] += v["turn"]*b*(.11+.16*low+.33*max(0.,1-3*v["bite"]))
    else:
        aim = (0.,-.39,.23,-.60)[(n//16)%4] if age>10 else 0.
        if scene==2:
            aim += .16*np.sin(.62*t)
        v["crawl"] += (aim-v["crawl"])*(1-np.exp(-b/.58))
    # The olive body grows downwards. Each eight beats the skin
    # tightens. Its reflection is shorter, and refuses to keep still.
    i,d = v["front"],v["d"]
    # At the end of a night the thorn bends under the weight.
    # On the next it springs back and the feelers point sideways.
    turn = v["crawl"]
    scale = (1-.11*(n//8%4))*(1-.52*tense)
    reach = f.knob["girth"]*(.57+.21*go+.19*low)*scale
    if age<1.55:
        reach = (1.03+.14*np.sin(6*age)+.12*low)*f.knob["girth"]
    if chase:
        reach = (.63+.22*low+.11*puff)*f.knob["girth"]
    twitch = np.exp(-v["twitch"]/.38)
    head = None
    for which in (0,1):
        centre = turn+2*which
        if not chase:
            centre += (.23 if which else .10)+(.08+.085*which)*np.sin(.73*t+which*2)
        u = d-centre
        u -= 4*np.rint(u*.25)
        if chase and v["turn"]<0:
            u = -u
        slug = which==0
        length = reach*(1 if slug or puff else .71)
        crawl = .044*np.sin(13*u-5*v["squeeze"]+v["lane"]*2)
        tail = -.31*length+crawl
        mouth = .69*length+.067*np.sin(5*v["squeeze"])+.10*twitch
        if slug:
            head = u-mouth
        if 1.55<=age<3.3:
            continue
        # Black rosettes in the skin, a smooth underside and a single
        # long unlit spine. The lump is stippled instead of spotted.
        body = (u>tail)&(u<mouth+crawl)
        ripple = np.cos(29*u+v["shell"]+1.8*v["squeeze"])
        spots = (ripple>.24)&(np.sin(12*u+v["lane"]*5)>-.22)
        if not slug:
            spots = (ripple<-.28)&~v["lace"]
        keep = ~v["thorn"] if not chase and slug else True
        band = np.abs(u-(tail+(mouth-tail)*min(1.,v["bite"]*1.72)))<.075
        strength = (.62+.22*go+.22*puff)*(1-.35*h.shine)
        paint(rgb,i,c["skin" if slug else "wart"],body*~spots*keep*strength)
        rim = (np.abs(u-tail)<.06)|(np.abs(u-mouth)<.044)
        paint(rgb,i,c["belly" if slug else "ooze"],(rim|(body & band))*keep*(.52+.32*go))
        paint(rgb,i,c["slime" if slug else "wart"],(u<tail)*(u>tail-.22)*v["edge"]*(.44+.38*low))
    # A kick shakes two heavy drops loose. On the clap a mauve
    # blister splits across the roof, leaving beads on the side rails.
    if kick<1.17:
        fall = .43+.78*kick*kick
        drop = d-fall
        paint(rgb,i,c["belly"],(np.abs(drop)<.12)*(~v["thorn"])*(.38+.58*go))
        paint(rgb,i,c["slime"],(drop<-.12)*(drop>-.4)*v["edge"]*(1-.65*kick))
    if clap<1.1:
        lip = 3.05+.97*clap
        paint(rgb,i,c["ooze"],(np.abs(d-lip)<.13)*(.3+.63*go)*(1-.59*clap))
    j,p = v["side"],v["p"]
    # Slow beads on the thorn, fast splinters at the break.
    fleck = np.sin(p*21-3*v["squeeze"]+v["left"]*2)
    pair = v["upper"] ^ v["left"] ^ bool(flip)
    trail = (fleck>.25)&(p<.35+.43*low)&(pair | (puff>.2))
    paint(rgb,j,c["slime"],trail*(.45+.55*go))
    paint(rgb,j,c["ooze"],(np.abs(p-clap)<.145)*v["upper"]*go)
    paint(rgb,j,c["skin"],(np.abs(p-kick)<.17)*~v["upper"]*go)
    if 1.55<=age<4.15:
        # The two rings of torn skin expand from the opposite ends,
        # pass through one another, then leave little pools behind.
        dt = age-1.55
        for center,tone in ((0,"belly"),(2,"ooze")):
            r = np.abs(d-center)
            r = np.minimum(r,4-r)
            dist = 1.54*dt+.25-r-.32*v["lane"]
            shell = (dist>-.21)&(dist<.39)
            paint(rgb,i,c[tone],shell*(1-.29*dt))
            paint(rgb,i,c[tone],(dist>.39)*(v["lane"]>.59)*(.58-.12*dt))
        paint(rgb,j,c["belly"],(np.abs(p-.48*dt)<.23)*.84)
    rgb *= s.light*(1-.75*tense)
    if not 1.55<=age<3.3:
        # Two feelers of different lengths take turns to extend
        # on the clear rasp above the bass. Ivory pupils at their tips.
        long = (v["edge"]==bool(v["eye"]))
        tip = (.13+.10*v["pitch"]+(.14+.17*long)*max(twitch,h.level))*f.knob["feeler"]
        shine = s.hero_light*(1-.45*tense)
        paint(rgb,i,c["skin"],(head>0)*(head<tip)*shine*.56)
        paint(rgb,i,c["eye"],(np.abs(head-tip)<.055)*shine*(.65+.57*twitch))
    # A short wet sheen trails the moving parts. Limit overlapping
    # highlights when an eye, a splash and a rim share one corner.
    now = np.minimum(rgb[i],1.)
    decay = np.exp(-b/.19)
    v["after"] *= decay
    v["after"] += (1-decay)*now
    rgb[i] = .54*now+.46*v["after"]
    rgb *= min(1.,.2+3.5*f.energy)
