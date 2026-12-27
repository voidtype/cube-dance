"""Zabava, four coats on a village swing. Run, plant both boots on the kick,
then lean out on the rolling bass. The tune picks out a laughing child whose
scarf flies the wrong way. At the drop all four ropes swing flat across the roof,
the snow still holds their footprints. Next ride they go up in opposite pairs,
and finally the whole swing bucks over the heads of the crowd."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Zabava", "artist": "Enichkin", "bpm": 180.0, "seconds": 409}
SWATCHES = {"poppy": "#ff163d", "corn": "#2959ff", "straw": "#ffaf10",
            "birch": "#b2eeff", "snow": "#4052ba"}
KNOBS = {"stride": Knob(1.,.45,1.7), "scarf": Knob(1.,.4,1.65)}
PADS = {"let go": Pad("fire","straw"), "backwards": Pad("hold","corn")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the four sides of the truss. The first quarter faces the crowd.
    r = np.maximum(abs(x),abs(z))
    u = .5*(np.where(z>=abs(x),x/r+1,np.where(x>=abs(z),3-z/r,np.where(-z>=abs(x),5-x/r,7+z/r))))
    def group(mask):
        i = np.flatnonzero(mask)
        return (i,u[i],cube.xyz01[i,1],np.where(z[i]>.67,1.,np.where(z[i]<-.65,.095,.44)).astype(np.float32),
                cube.diagonals[i],cube.rng.random(len(i)).astype(np.float32))
    return dict(hero=Hero("lead",325,830), score=Score(), floor=group(~cube.posts & (y<0)),
                sky=group(~cube.posts & (y>0)), posts=group(cube.posts),
                time=0., turn=.18, lean=0., bass=0., swing=0., count=0, start=0,
                kick=9., clap=9., laugh=9., leap=99., foot=0., accent=.5, pitch=.5,
                stride=0., tug=0., lift=0., who=0)


def fleck(rgb,i,c,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += a[j,None]*c


def coats(rgb,i,paint,index,power):
    j = np.flatnonzero(power>.012)
    rgb[i[j]] += paint[index[j]]*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,turn=.18,lean=0.,bass=0.,swing=0.,count=0,start=0,kick=9.,clap=9.,
                 laugh=9.,leap=99.,stride=0.,tug=0.,lift=0.,hero=Hero("lead",325,830))
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["time"] += b
    if s.drop:
        v.update(count=s.drops,start=e.beats,turn=.12,swing=0.)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    ride = v["count"]
    n = e.beats-v["start"]
    act = (s.scene+ride)%4
    pair = (n//8)%2
    v["leap"] = 0. if s.drop or f.pad["let go"].pressed else v["leap"]+b
    high = min(1.,max(0.,(10-v["leap"])/2))
    go = max(s.drive,high)
    build = min(1.,max(0.,(9-s.togo)/8))
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["kick"] += b
    if e.kick or s.drop:
        v.update(kick=0.,foot=v["turn"],tug=v["tug"]+.095)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.103))
    low = v["bass"]
    # One quarter of the circle per four running steps. The rope goes
    # ahead of its rider then snaps taut as the foot leaves the ground.
    pull = v["tug"]*(1-np.exp(-b/.16))
    v["tug"] -= pull
    pace = .039+go*(.088+.097*low+.045*pair)+.12*high
    v["stride"] += (pace-v["stride"])*(1-np.exp(-b/.63))
    v["turn"] = (v["turn"]+(b*v["stride"]+pull)*(1-.82*build)*f.knob["stride"]*
                 (-1 if f.pad["backwards"].held else 1))%4
    v["swing"] += b*np.pi/(4 if n//16%2 else 2)
    sway = np.sin(v["swing"])
    v["lean"] += (.34*low+.22*e.thump-v["lean"])*(1-np.exp(-b/.28))
    v["lift"] += (.12+.38*go+.22*low-v["lift"])*(1-np.exp(-b/.75))
    lift = v["lift"]*(1-build)
    v["laugh"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["laugh"]>.24):
        v.update(laugh=0.,pitch=h.pitch,accent=.14+.72*h.pitch,
                 who=int(np.rint(.5-v["turn"]))%4)
    call = max(np.exp(-v["laugh"]/.58),h.level*.71)
    paint = np.array([c["poppy"],c["corn"],c["straw"],c["birch"]])
    turn = v["turn"]
    # Each scarf has a solid leading knot and a notched tail. As the feet
    # lift, the bodies of colour move from the ground to the canopy.
    for roof,name in enumerate(("floor","sky")):
        i,u,y,face,diag,grain = v[name]
        lead = turn+(.15+v["lean"]*.51 if roof else -.12)
        gap = u-lead
        rider = np.rint(gap).astype(int)
        d = gap-rider
        rider %= 4
        if ride==2 and high:
            d = d+.135*np.where(rider%2,1.,-1.)*sway
        if roof:
            d = np.where(rider==v["who"], -d, d)
            width = (.079+.103*lift+.24*high)*f.knob["scarf"]
            tail = (d<.06)&(d>-width)&((d>-.102)|(np.cos(d*49)>-.34))
            peak = .39+.38*lift+.39*high
            coats(rgb,i,paint,rider,tail*peak*face)
            fleck(rgb,i,c["birch"],(abs(d-.074)<.024)*face*(.25+.43*high))
            # A clap throws an arc of ice crystals off the scarf tips.
            flight = v["clap"]
            if flight<.82:
                spray = abs(abs(d)-.53*flight)<.126
                fleck(rgb,i,c["birch"],spray*(grain>.68)*face*(1-flight)*go*.81)
        else:
            drift = u-v["foot"]
            boot = abs(drift-np.rint(drift))
            heel = abs(boot-.067-.18*min(1.,v["kick"]))
            impact = max(0.,1-v["kick"]*.88)
            coats(rgb,i,paint,rider,(abs(d)<.088+.021*low)*face*(.70-.40*high))
            fleck(rgb,i,c["snow"], (heel<.072)*face*impact*.91)
            fleck(rgb,i,c["birch"], (heel<.034)*face*impact*.64)
            # Offbeat snow scuffs, in the dark gaps between boots.
            off = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
            fleck(rgb,i,c["birch"], (grain>.86)*(boot>.26)*off*face)
        if high and roof:
            fleck(rgb,i,c["straw"],(abs(d+.19)<.045)*face*high)
        if high:
            fleck(rgb,i,c["corn"],diag*face*high*(.68 if roof else .34))

    # Four bowed ropes. Height changes the azimuth of the hanging line,
    # so crossing one post takes time and reads as a sweeping diagonal.
    i,u,y,face,diag,grain = v["posts"]
    gap = u-turn-(y-.35)*(.46+v["lean"]+.17*sway)
    sector = np.rint(gap)
    d = abs(gap-sector)
    who = sector.astype(int)%4
    phase = np.where(who%2,1.,-1.)
    motion = (sway,phase*sway,np.sin(v["swing"]+who*1.57),phase*np.cos(v["swing"]*2))[act]
    mid = lift+(.09+.14*go)*motion-.13*e.thump
    if high:
        mid = mid*(1-high)+high*(.86+.09*motion-.26*(ride==2)*(phase>0))
    if ride>=3 and high:
        mid -= high*.40*np.sin(v['leap']*np.pi/2)**2*(face>.8)
    coat = abs(y-mid)<.093+.029*low+.054*high
    rope = (y>mid)&(d<.075+.045*low)
    coats(rgb,i,paint,who,(coat | rope)*face*(.44+.34*go+.14*high))
    fleck(rgb,i,c["birch"],(d<.04)*rope*face*.4)
    if high:
        boot = abs(y-(.14+.69*min(1.,v['leap']*.62)))
        fleck(rgb,i,c["corn"],(boot<.13)*face*high)
    rgb *= s.light*(1-.83*build)
    # Answer every note at the very front, at its pitch. The scarf doubles
    # back on the sustained note, even when its owner has swung out of view.
    i,u,y,face,diag,grain = v["sky"]
    tip = v["accent"]+.25*np.sin(min(1.,v["laugh"])*np.pi)*(-1 if pair else 1)
    dist = abs(u-tip)
    fleck(rgb,i,paint[v["who"]],(dist<.141*f.knob["scarf"])*call*s.hero_light)
    fleck(rgb,i,c["birch"],(dist<.06)*call*s.hero_light*.82)
    rgb *= min(1.,.11+3.1*f.energy)
