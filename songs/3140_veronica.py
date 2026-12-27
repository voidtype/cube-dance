"""A matador's verónica. She gathers a heavy pink cape in one hand, sweeps
it past her feet and shows its yellow lining with a flick on the backbeat.
The brass sends two ivory horns charging through the empty space she leaves.
In the break she holds it high, almost motionless. The first drop lets the
hem go into a full spinning pass. The last one splits it into two fans and
the bull tumbles backwards between them.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Livin' La Vida Loca", "artist": "Ricky Martin", "bpm": 178.01, "seconds": 240}
SWATCHES = {"silk":"#ff006a","lining":"#ffc000","horn":"#fff3b5","wine":"#9c003d"}
KNOBS = {"flounce":Knob(1,.45,1.42),"twirl":Knob(1,.4,1.7)}
PADS = {"toro":Pad("fire","horn"),"inside out":Pad("toggle","lining")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unroll the four sides of the proscenium into a continuous hem.
    # Separate the folds at the inside and outside chords of each truss.
    scale = np.maximum(abs(x),abs(y))
    face = np.arctan2(x,-y)*(2/np.pi)
    sideways = cube.rails & (abs(x)>abs(z))
    rim = np.flatnonzero(~sideways)
    return dict(hero=Hero("stab",305,1450),score=Score(),x=x,y=y,z=z,
                rim=rim,side=np.flatnonzero(sideways),angle=face[rim],
                fold=(scale[rim]-.88)*1.6,back=z[rim]<0,
                clock=0.,start=0,step=0,hit=9.,swing=0.,kick=9.,
                snare=9.,from_angle=0.,direction=1,turn=0.,pace=0.,late=False)


def wrap(u):
    return u-4*np.floor(.5+u*.25)


def dab(rgb,i,v,tone):
    j = np.flatnonzero(v>.01)
    if j.size:
        rgb[i[j]] += v[j,None]*tone


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("stab",305,1450),clock=0.,start=0,step=0,
                 hit=9.,swing=0.,kick=9.,snare=9.,turn=0.,pace=0.,late=False)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,turn=0.,late=s.drops>1)
        if f.track and getattr(f.track,"phrases",None):
            a["late"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-24*s.span
                            for p in f.track.phrases)
    n = e.beats-a["start"]
    block = n//8
    style = (s.scene+int(a["late"]))%4
    sign = 1-2*(block//2%2)
    open_wide = max(0.,min(1.,(12-s.since)/3))
    go = max(open_wide,s.drive)
    a["clock"] += dt
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["snare"] = 0. if e.snap else a["snare"]+dt
    k,clap = a["kick"],a["snare"]
    a["swing"] += (go-a["swing"])*(1-np.exp(-dt/.82))
    dance = a["swing"]
    a["pace"] += dt*f.knob["twirl"]*(.11+.63*dance+.24*e.rumble)
    phase = a["pace"]
    a["turn"] += dt*f.knob["twirl"]*sign*(.52+.36*e.rumble+.20*e.thump)
    # Four passes, from a low drag to the overhead, a feint and a pirouette.
    spin = s.storm>.61 and s.drops
    if spin:
        wrist = a["turn"]
    else:
        arc = (.94,1.5,1.18,1.78)[style]*np.sin(phase*(.72 if style==1 else 1))
        if style==2:
            arc += .35*np.sin(phase*3)
        wrist = (1-dance)*(1.7+.33*np.sin(phase))+dance*(arc*sign+.5*(block%2)+.32*e.thump)
    a["hit"] += dt
    if h.note or f.pad["toro"].pressed or s.drop:
        a["step"] += 1
        direction = (-1 if a["step"]%2 else 1)*sign
        a.update(hit=0.,from_angle=wrist-direction*(.83+.45*h.pitch),direction=direction)
    age = a["hit"]
    i = a["rim"]
    u,back,fold = a["angle"],a["back"],a["fold"]
    doubled = spin and (a["late"] or style==2)
    # The heavy skirt trails a moving wrist. The far layer is pleated
    # and lags half a turn. The snare peels the yellow side up from the edge.
    lag = .17*np.sin(phase*1.8-4*u)+fold*(1+.4*np.sin(phase))+.22*e.crack
    behind = wrap(sign*(wrist-u)+lag-back*.86)
    if doubled:
        behind -= 2*np.floor(.5+.5*behind)
    length = (.69+.33*dance+.34*e.rumble+.57*open_wide)*f.knob["flounce"]
    if doubled:
        length *= .58
    elif s.since<2:
        # Both hands spread the cloth across three edges before releasing it.
        length = (2.98-.48*s.since)*f.knob["flounce"]
        behind = wrap(sign*(wrist-u)+lag*.28-.65-back*.86)+.65
    r = (behind+.24*length)/length
    cloth = np.clip((.5-abs(r-.5))*35,0,1)
    pleat = np.cos(20*r+1.3*phase+fold*5)
    depth = np.where(back,(.32+.23*go)*(pleat>.36)*(fold>0)*dance,1.)
    face = (r>.84-.54*e.crack-.19*np.sin(phase)) ^ f.pad["inside out"].active
    if s.since<2 and not doubled:
        face = (fold<0) ^ f.pad["inside out"].active
    elif spin:
        face ^= bool(int(abs(a["turn"])*.5)%2)
    hem = (r>.90)|(r<.066)
    silk = cloth*depth*(.7+.24*pleat+.18*e.thump+.23*open_wide)
    dab(rgb,i,silk*(~face),c["silk"])
    dab(rgb,i,silk*face,c["lining"])
    dab(rgb,i,hem*cloth*depth*.54,c["lining"])
    # The two heels strike in succession, throwing a fan of sand outwards.
    toe = abs(u-.18*sign)
    heel = abs(toe-.94*k)
    dab(rgb,i,(heel<.22)*go*(~back)*max(0.,1-k)*1.23,c["lining"])
    dab(rgb,i,(toe<.19+.49*e.rumble)*(~back)*(fold<0)*go*.75,c["wine"])
    # Backbeat unrolls a detached yellow ribbon on the opposite side.
    snap = abs(wrap(u-wrist-2+sign*1.52*clap))
    dab(rgb,i,(snap<.29)*max(0.,1-clap)*(.38+.62*go)*(~back),c["lining"])
    # Side seams bow in and out on the bass. Top and bottom exchange
    # partners every other pass, then both hems come free at the drop.
    j = a["side"]
    side = (a["x"][j]>0) ^ (a["y"][j]>0) ^ bool(block%2)
    dist = a["z"][j]-.56*np.sin(phase+side*2.4)
    bow = (abs(dist)<.15+.31*e.rumble)*(side|bool(open_wide))
    dab(rgb,j,bow*(.19+.61*go),c["silk"])
    dab(rgb,j,(abs(dist+.37)<.083)*go*(.24+.7*e.air),c["lining"])
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))*(1-.18*h.shine)

    # Each brass attack sends a pair of horns together. A black wedge
    # between the tips eats the cloth, then falls backwards on the last pass.
    progress = min(1.,age/.95)
    charge = 1.37*progress*(2-progress)
    if doubled:
        charge -= 1.95*max(0.,age-.55)**2
    where = a["from_angle"]+a["direction"]*charge
    gap = abs(wrap(u-where))
    power = max(0.,min(1.,(1.55-age)*1.55))*s.hero_light
    if power>0:
        tips = abs(gap-.19-.22*fold)
        black = i[(gap<.36)&(~back)]
        rgb[black] *= 1-.96*power
        dab(rgb,i,(tips<.086)*(~back)*power*1.28,c["horn"])
    rgb *= (.18+.82*min(1.,3*f.energy))*(1+.23*open_wide)
