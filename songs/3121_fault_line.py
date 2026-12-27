"""A cracked cobalt bell. The bass bends the two sides out of tune. Each
clear tone opens another fork in a green fracture running up from the lip.
At the first drop the enamel breaks into slabs and the pieces ring on their
own. Next they fly back together. On the last toll the cracks run all the
way through and the fire shines through every joint.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Hells Bells", "artist":"Nu:Logic", "bpm":174.0, "seconds":354}
SWATCHES = {"enamel":"#3530ff", "cobalt":"#1e09b9", "fire":"#91ff05", "strike":"#edffbe"}
KNOBS = {"swing":Knob(1,.18,1.5), "splinters":Knob(1,.45,1.6)}
PADS = {"toll":Pad("fire","strike"), "split":Pad("hold","fire")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Paths starting at the centre of the mouth. Negative and positive
    # halves climb to the crown on independent rods of the truss.
    horizontal = cube.rails & (abs(x)<abs(z))
    side = np.flatnonzero(cube.rails & ~horizontal)
    g = np.where(cube.posts,2+y,np.where(y<0,abs(x),4-abs(x)))
    g[cube.corners] = np.where(y[cube.corners]<0,1,3)
    face = np.flatnonzero((cube.posts|cube.corners|horizontal)&(z>0))
    back = np.flatnonzero((cube.posts|horizontal)&(z<0))
    u = g[face]
    rod = np.where(cube.posts[face],abs(x[face]),abs(y[face]))
    # Broken glaze crosses between outer and inner rods, then branches.
    jag = np.floor(4*u+np.sign(x[face])*.23).astype(int)
    rail = (rod>.9) == ((jag%3)==0)
    crack = (rail & ((z[face]>.9) == (jag%2==0))) | cube.diagonals[face]
    return dict(score=Score(), hero=Hero("lead",323,730),
                face=face, u=u, sign=np.sign(x[face]), crack=crack, rail=rail,
                back=back, r=g[back], other=np.sign(x[back]), side=side,
                depth=1-z[side], wall=np.sign(x[side]), upper=y[side]>0,
                phase=0., clock=0., kick=9., slap=9., hit=9., pitch=.35, hand=1,
                low=0., extent=.38, notes=[], start=0, reel=0, swing=0., impulse=0.)


def glaze(rgb,i,tone,val):
    a = np.flatnonzero(val>.01)
    rgb[i[a]] += val[a,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",323,730),kick=9.,slap=9.,hit=9.,notes=[],
                 extent=.38,start=0,reel=0,low=0.,impulse=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, reel=s.drops,extent=.38,notes=[],phase=0.)
        if f.track and f.track.phrase:
            v["reel"] = max(1,sum(a.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,a in enumerate(f.track.phrases) if a.time<=(f.track.elapsed or 0)))
    reel = v["reel"]
    n = e.beats-v["start"]
    flip, fold = 1-2*(n//8%2), n//16%2
    act = (s.scene+reel)%4
    v["clock"] += b
    v["hit"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    t, k, clap, low = v["clock"],v["kick"],v["slap"],v["low"]
    now = s.since
    impact = min(1.,max(0.,(12-now)/3))
    go = max(s.drive,impact)
    active = min(1.,.17+f.energy*3.5)
    wait = min(1.,max(0.,s.togo/8))
    level = active*s.light*(.21+.79*wait)
    split = max(impact,float(f.pad["split"].held),
                min(1.,s.storm*1.18)*go if reel and s.togo>8 else 0.)
    # The strike and the ringing are independent. For a pitched change
    # without a gap the clapper still crosses to the opposite side.
    if h.note or s.drop or f.pad["toll"].pressed or (h.on and v["hit"]>.32 and abs(h.pitch-v["pitch"])>.17):
        v.update(hit=0.,pitch=h.pitch,hand=-v["hand"],impulse=1.)
        v["notes"] = v["notes"][-3:]+[[0.,v["hand"],.78+.61*h.pitch]]
        v["extent"] = min(3.9,v["extent"]+.23+.42*h.pitch)
    v["impulse"] *= np.exp(-b/.83)
    v["extent"] = max(.46,v["extent"]-.044*b)
    v["phase"] += b*(.35+.35*go+.17*low+.39*v["impulse"])
    v["swing"] += ((.43+.28*go)*np.sin(v["phase"])-v["swing"])*(1-np.exp(-b/.19))
    swing = v["swing"]*f.knob["swing"]
    voice = max(v["impulse"],h.level)
    i,u,side = v["face"],v["u"],v["sign"]
    # Start with a bare mouth and one chipped side. The crown emerges
    # as the yoke starts to rock. In the break the bell goes hollow again.
    reveal = min(1.,t/48) if not reel else max(impact,1-min(1.,s.calm/16))
    # The far end stays in shadow until it starts swinging.
    lit = np.where(side==v["hand"],1.,min(1., .18+.82*go+.25*voice))
    # Suspended enamel. Two unequal bands wobble apart around a dry joint.
    tilt = side*swing
    lip = .76+.45*tilt+.18*low
    waist = 2.17-.36*tilt+.27*np.sin(t*.41+side)
    crown = 3.78-.23*abs(swing)
    d = np.minimum(abs(u-lip),abs(u-waist))
    solid = (d<.225+.074*low)|(abs(u-crown)<.155)
    if reveal<1:
        solid &= (u<1.28) | (side==v["hand"]) | (u<3.99*reveal)
    edge = (abs(d-.24)<.041)&v["rail"]
    glaze(rgb,i,c["enamel"],solid*lit*level*(.49+.35*go)*(1-split))
    glaze(rgb,i,c["strike"],edge*level*(.32+.22*low)*(1-split))
    # The clapper is thrown across the whole mouth by the kick.
    head = abs(side*u-(swing+.54*flip*np.exp(-k/.41)))
    glaze(rgb,i,c["fire"],(head<.176+.125*low)*level*(.46+.54*go))
    glaze(rgb,i,c["strike"],(head<.098)*level*(.46+.54*np.exp(-k/.52)))
    # The backbeat kicks the yoke sideways, tearing off two blue chips.
    yoke = abs(u-3.89+min(2.9,1.98*clap))
    glaze(rgb,i,c["enamel"],(yoke<.284)*level*max(0.,1.25-clap*.89))
    glaze(rgb,i,c["fire"],(yoke<.09)*level*max(0.,1.-clap*.85))

    # A rotating stack of broken slabs. The second impact plays the
    # break backwards. At the third, the opposite sides shear past.
    if split>.015:
        arc = min(1.,now/4)
        if reel==2:
            arc = 1-arc
        theta = (1-np.cos(np.pi*arc))*.76
        if now>4 or not reel:
            theta += .53*np.sin(t*.69)
        drift = theta*side if act in (0,3) else theta
        if act==1:
            drift += .35*np.sin(1.06*t+side)*low
        if act==2:
            drift += .42*side*flip
        vpos = u if not fold else abs(u-2)
        seam = vpos*(.92+.22*(act==3)) + drift + .18*low
        gap = abs(seam-np.rint(seam))
        thick = (.13+.048*impact+.027*low)*f.knob["splinters"]
        # Ring the two broad halves apart before they splinter. The
        # last toll leaves a green wedge with a hard blue cutting edge.
        whole = max(0.,1-now/3.2)
        if whole:
            centre = 1.97+side*(.32+1.36*arc)
            section = abs(u-centre)
            glaze(rgb,i,c["fire" if reel>=3 else "enamel"],(section<.85)*level*whole)
            glaze(rgb,i,c["strike"],(section<.23)*level*whole*.82)
        tint = c["fire"] if reel>=3 and not fold else c["enamel"]
        rim = c["enamel"] if reel>=3 and not fold else c["fire"]
        glaze(rgb,i,tint,(gap<thick)*level*split*(.8+.16*impact)*(1-whole))
        glaze(rgb,i,rim,(abs(gap-thick)<.048)*level*split*.85*(1-whole))

    # Depth carries the full weight of the drums. Kick strikes the lower
    # pair of rails, snare answers overhead. The bass drives the overtones
    # out of tune on the two back walls.
    j,depth = v["side"],v["depth"]
    strike = np.where(v["upper"],clap,k)
    ring = abs(depth-1.87*strike)
    weight = level*(.28+.72*go)*(.21+.79*reveal)
    glaze(rgb,j,c["enamel"],(ring<.216)*weight)
    glaze(rgb,j,c["strike"],(ring<.061)*weight*.63)
    tune = depth*(1.5+.29*low)+v["wall"]*swing+.2*fold
    glaze(rgb,j,c["cobalt"],(abs(tune-np.rint(tune))<.057)*weight*(.48+.6*low))
    if impact:
        glaze(rgb,j,c["fire"],(abs((depth-.44*now)%1-.5)<.092)*level*impact*.83)
    r = v["r"]
    hum = abs(r-1.7-.51*v["other"]*swing-.47*np.sin(.58*t))
    glaze(rgb,v["back"],c["enamel"],(hum<.125+.202*low)*weight*(.24+.29*split))

    # One fissure per side. The newest note exposes a brilliant chip at
    # its pitch, older notes still travelling up the crack behind it.
    reach = max(v["extent"],3.91*e.lift,3.91*split)
    energy = active*s.hero_light*(.52+.48*wait)
    glaze(rgb,i,c["fire"],v["crack"]*(u<reach)*energy*(.34+.65*voice)*np.where(side==v["hand"],1.,.29+.52*split))
    for note in v["notes"]:
        age,hand,speed = note
        ahead = .37+(speed-.78)*3.9+age*1.37
        if reel==2 and split>.5:
            ahead = 4-ahead
        chip = (abs(u-ahead)<.18+.066*split)&(side==hand)
        glaze(rgb,i,c["strike"],chip*energy*np.exp(-age/.84))
        note[0] += b
    v["notes"] = [a for a in v["notes"] if a[0]<2.55]
