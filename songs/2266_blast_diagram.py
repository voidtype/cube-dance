"""Ready To Blast. An exploded diagram of a three-by-three-by-three machine.
The bass jogs the central pistons, kick works the cross slides and clap
throws the uprights. Orange dimension lines show through the widening gaps.
The synth stamps a hot, double-notched part number onto a front piston.
The drop fires the blocks out to the end stops, hangs them up there and
then brings them back in banks. Later blasts eject opposite pairs in recoil."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Ready To Blast - Original Mix", "artist": "Cyberpunkers, Far Too Loud",
        "bpm": 128.0, "seconds": 255}
SWATCHES = {"steel": "#2a6489", "edge": "#89c1db", "paint": "#ff4200",
            "heat": "#ff7805", "spark": "#fff0be"}
KNOBS = {"stroke": Knob(1,.4,1.4), "calibre": Knob(1,.62,1.36)}
PADS = {"blast": Pad("fire","heat"), "jam": Pad("hold","paint")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    cross = cube.rails & (abs(x)<abs(z))
    side = cube.rails & ~cross
    # The twelve visible centre blocks share eight three-way end stops.
    i = np.flatnonzero(cube.edges)
    axis = np.where(cross,0,np.where(cube.posts,1,2))[i]
    u = np.where(cross,x,np.where(cube.posts,y,z))[i]
    bank = np.where(cross,y,x)[i]
    rail = np.where(axis==2, np.sign(y[i]*x[i]),np.sign(bank))
    face = np.where(axis==2,0,np.sign(z[i]))
    label = np.where(axis==0, np.where(bank>0,0,2),np.where(bank>0,1,3))
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",340,1320), bass=Hero("bass",52,244),
                slides=(i,axis,u,rail,face,label),
                bolts=(j, z[j]>0, np.sign(x[j]*y[j]),cube.diagonals[j], np.sign(y[j])),
                kick=9., snap=9., blast=99., click=9., anchor=0, number=0,
                pitch=.5, low=0., step=0., slide=0., pull=0., count=0, bank=1, jaw=1)


def add(rgb, i, col, a):
    j = np.flatnonzero(a>.01)
    if j.size:
        rgb[i[j]] += col*a[j,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snap=9.,blast=99.,click=9.,anchor=0,low=0.,step=0.,
                 slide=0.,pull=0.,count=0,hero=Hero("lead",340,1320),bass=Hero("bass",52,244))
    h, bass = v["hero"], v["bass"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    v["blast"] += b
    if s.drop or f.pad["blast"].pressed:
        v.update(blast=0., anchor=e.beats, count=v["count"]+1, step=0., slide=0.)
    n = e.beats-v["anchor"]
    scene, exchange, swap = n//32%3, n//16%2, n//8%2
    age = v["blast"]
    blast = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,blast)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick:
        v["bank"] *= -1
    if e.snap:
        v["jaw"] *= -1
    v["click"] += b
    if h.note or (h.on and v["click"]>.24 and abs(h.pitch-v["pitch"])>.17):
        # High notes jump between perpendicular slides, low ones hammer
        # the opposite end of the same pair.
        index = (v["number"]+(1 if h.pitch>.44 else 2)*(1-2*swap))%4
        v.update(number=index,click=0.,pitch=h.pitch)
    if bass.note:
        v["step"] = -1. if v["step"]>0 else 1.
    v["low"] += (max(e.rumble,bass.level)-v["low"])*(1-np.exp(-b/.135))
    v["slide"] += (v["step"]-v["slide"])*(1-np.exp(-b/.085))
    tension = max(e.lift, min(1.,max(0.,(32-s.togo)/32)))
    v["pull"] += (tension-v["pull"])*(1-np.exp(-b/.45))
    low = v["low"]
    hit = max(np.exp(-v["click"]/.49),h.level)
    kick, clap = np.exp(-v["kick"]/.33),np.exp(-v["snap"]/.31)
    level = (.28+.72*min(1.,3*f.energy))*s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    i,axis,u,rail,face,label = v["slides"]
    front, depth = face>0, face==0
    horizontal = axis==exchange
    bank = np.where(horizontal,v["bank"],v["jaw"])
    active = rail==bank
    # Offset throws. In the last bank the top and bottom move together
    # while the side posts work against one another.
    recoil = np.where(horizontal,kick,clap)
    stroke = v["slide"]*(.09+.25*low)*go*f.knob["stroke"]
    same = (scene==2)&horizontal
    drift = stroke*np.where(same,1.,rail)
    if scene==1:
        drift *= 1-2*swap
    drift += .12*recoil*bank*go
    # Pull apart over eight bars, then fire outwards in under half a beat.
    # On alternate blasts the two diagonals reach their stops in turn.
    delay = (rail<0)*(.26 if v["count"]%2==0 else 0.)
    travel = np.clip((age-delay)*2.45,0,1)
    shoot = 1-(1-travel)**3
    stay = max(0.,min(1.,(2.5-age)*2))
    latch = np.maximum(stay*shoot,float(f.pad["jam"].held))
    drift *= 1-latch
    centre = abs(u-drift)
    width = (.168+.072*low+.074*recoil+.018*blast)*f.knob["calibre"]
    width *= 1-.36*v["pull"]
    shell = abs(u)
    stop = .50+.135*v["pull"]+.09*low+.11*recoil
    stop = stop*(1-latch)+.746*latch
    if age<1.:
        stop = .32+.426*shoot
    piston = centre<width
    foot = shell>stop
    # Each face of the diagram has empty slots so the side view reads
    # through the front. The back pair only appears in the blast.
    show = front | (depth & (active | (blast>.2))) | ((face<0)&horizontal&active&(blast>.25))
    mass = show & piston & (front | (go>.28))
    end = foot & ((active & front) | (depth & (u>0) & (active | (blast>.2))))
    end &= (go>.3) | (v["pull"]>.18)
    power = (.52+.36*go+.27*blast)*level
    add(rgb,i,c["steel"],mass*power*(.72+.36*low))
    add(rgb,i,c["steel"],end*power)
    # A highlight cut across the machined steel. Clap and kick fire
    # the entire selected ram in safety orange down to the end stop.
    blade = ((abs(centre-width)<.037)&show) | ((shell<stop+.048)&end)
    add(rgb,i,c["edge"],blade*power*.83)
    thrust = (mass|end)&active
    add(rgb,i,c["paint"],thrust*recoil*go*level*1.12)
    # Broken extension lines between separated parts. Offbeat hats
    # pick out the short cross ticks on both depth rails.
    line = show & (face>=0) & ~foot & ~piston & (abs(centre-width)>.072)
    gap = np.maximum(.09,stop-width)
    mark = (shell-width)*3/gap
    dash = abs(mark-np.rint(mark))<.155
    add(rgb,i,c["paint"],line*dash*level*(.54+.4*go+.26*blast))
    hat = min(1.,4*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    add(rgb,i,c["heat"],depth*(abs(shell-.42)<.09)*hat*level)
    if blast:
        fly = abs(shell-(.13+.606*shoot))
        add(rgb,i,c["heat"],(fly<.076)*show*blast*level)
        add(rgb,i,c["paint"],mass*blast*level*.37)
    j,near,diagonal,cross,high = v["bolts"]
    lock = (diagonal==v["bank"]) & near
    add(rgb,j,c["steel"],lock*~cross*level*go*(.64+.55*kick))
    add(rgb,j,c["paint"],near*cross*(high==v["jaw"])*level*(.36+.74*clap))
    if blast:
        add(rgb,j,c["paint"],((near & ~lock)|(~near & cross & (high==v["jaw"])))*blast*level*.87)
    # Number plate. The two black slots travel with the piston. A
    # sounding note changes the plate itself, even during the build.
    plate = (label==v["number"])&front&(centre<width+.128)
    ink = abs(centre-width*.82)>.053
    q = i[(label==v["number"])&front&(centre<width+.21)]
    rgb[q] *= .025
    bright = (.55+.54*hit)*s.hero_light*(.47+.53*min(1.,max(0.,s.togo/8)))
    add(rgb,i,c["paint"],plate*ink*bright*1.18)
    add(rgb,i,c["spark"],plate*(centre<width*.36)*bright*.87)
