"""Stanton Warriors' break on two mechanical fingers. The blue kick and orange
snare punch opposite pads, then spring back on coils. A strip of memory above
them keeps the last bar of hits and a white cursor skips to each sample.
The first drop punches back from below. Next the machine tips onto its side,
then the two players trade hands, then one plays from the roof against the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "MPC - Original Mix", "artist": "Stanton Warriors", "bpm": 130.0, "seconds": 287}
SWATCHES = {"kick": "#0471ff", "snare": "#ff5605", "led": "#93eeff",
            "rubber": "#2331d8", "cap": "#ffdcaa"}
KNOBS = {"bounce": Knob(1,.4,1.32), "coils": Knob(4,2,7)}
PADS = {"punch": Pad("fire","snare"), "tip": Pad("toggle","kick")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    banks = []
    for u,v in ((x,y),(-y,x)):
        upright = abs(u)>abs(v)
        def bank(mask, axis, other):
            i = np.flatnonzero(mask)
            return i, np.clip(.5+axis[i]*.625,0,1), other[i]>0, np.where(z[i]>0,1.,.085).astype(np.float32)
        rods = bank(cube.edges & upright & (abs(v)<abs(z)), v, u)
        keys = bank(cube.edges & ~upright & (abs(u)<abs(z)), u, v)
        pads = bank(cube.corners,v,u)
        banks.append((rods,keys,pads))
    side = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(hero=Hero("stab",330,1090),score=Score(),banks=banks, side=side,
                d=z[side]*.64, sign=np.sign(x[side]), up=y[side]>0,
                diag=cube.diagonals, ages=np.full(2,10.), memory=np.zeros((2,16),np.float32),
                tick=0., born=0, bass=0., mark=0, note=8., sample=.5, count=0, phase=0.)


def ink(rgb, i, tone, light):
    j = np.flatnonzero(light>.01)
    rgb[i[j]] += tone*light[j,None]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a["memory"].fill(0)
        a["ages"].fill(10)
        a.update(hero=Hero("stab",330,1090),tick=0.,born=0,bass=0.,mark=0,note=8.,count=0,phase=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a["mark"] = 0
        a["born"] = e.beats
        a["tick"] = 0.
    n = e.beats-a["born"]
    a["tick"] += b
    a["phase"] = 0. if e.beat else a["phase"]+b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.11))
    a["note"] += b
    if h.note:
        a["count"] += 1
        a["sample"] = (.12+.76*h.pitch) if a["count"]%2 else (.88-.76*h.pitch)
        a["note"] = 0.
    bass,t = a["bass"],a["tick"]
    landing = min(1.,max(0.,(10-s.since)/2))
    live = max(s.drive,landing)
    play = .26+.74*live
    chorus = s.storm>.62 or landing>0
    # Rotate around the audience's line of sight. Swap hands every two bars,
    # then invert the kit. In the middle of the long intro try it on its side.
    act = (s.scene+max(0,s.drops-1))%4
    tilt = (act in (1,3)) ^ f.pad["tip"].active
    swap = bool(n//8%2)
    invert = bool(n//16%2)
    if chorus and act==3:
        invert = not invert
    rods,keys,pads = a["banks"][int(tilt)]
    # The last four beats scroll through a sixteen-cell memory on the rail
    # behind the springs. Simultaneous hits get separate lines of LEDs.
    tick = int(t*4)
    if tick!=a["mark"]:
        jump = min(16,max(1,tick-a["mark"]))
        a["memory"][:,jump:] = a["memory"][:,:16-jump].copy()
        a["memory"][:,:jump] = 0.
        a["mark"] = tick
    a["ages"] += b
    for j,hit in enumerate((e.kick,e.snap)):
        if hit or s.drop or f.pad["punch"].pressed:
            a["ages"][j] = 0.
            a["memory"][j,0] = 1.
    # On the side rails the sub opens the bellows, hat cuts move between them.
    i,d = a["side"],a["d"]
    gap = abs(d-.18*a["sign"]*np.sin(t*1.57))
    reach = .10+.46*bass
    ribs = (abs(gap-reach)<.113) | ((gap<reach)&(np.cos(22*gap)>.68))
    ink(rgb,i,c["rubber"],ribs*play*(.55+.47*bass))
    hat = max(0.,1-abs(a["phase"]%1-.51)*5)*min(1.,3*e.air)
    ink(rgb,i,c["led"], (abs(gap-.84)<.105)*hat*(a["up"]==swap)*play)
    # Orange and blue events in the two rows. The moving sample window
    # cuts a black gap in the register and carries its own pale leader.
    i,q,high,depth = keys
    u = q if not swap else 1-q
    top = high != invert
    cell = np.minimum(15,(u*16).astype(int))
    groove = abs(u*16-cell-.5)<.29
    read = abs(u-a["sample"])
    voice = max(h.level*.76,np.exp(-a["note"]/.4))
    for j,tone in enumerate(("kick","snare")):
        data = a["memory"][j,cell]*groove
        rail = top if j==0 else ~top
        ink(rgb,i,c[tone],data*rail*depth*(.36+.61*play)*(read>.095))
        k = a["ages"][j]
        # Pressure spreads out from the struck pad. Reflected when inverted.
        dist = 1-q if j^swap else q
        if k<1.12:
            wave = abs(dist-.99*k)
            ink(rgb,i,c[tone],(wave<.145)*depth*(1-k*.76)*play*(~top | chorus))
    if chorus:
        ink(rgb,i,c["rubber"],(abs(q-.5)<.10+.15*bass)*(~groove)*depth*play)
    rgb *= (1-.24*voice)
    ink(rgb,i,c["led"],(read<.085)*top*depth*(.38+.62*voice))
    ink(rgb,i,c["cap"],(read<.047)*~top*depth*voice)
    # The fingers bottom out immediately. The kick is heavier and recoils
    # more slowly. Halfway back, a second little bounce following the spring.
    i,y,right,depth = rods
    side = (right ^ swap).astype(int)
    v = 1-y if invert else y
    if chorus:
        if act==2:
            # A single big press on each side, in opposite directions.
            v = np.where(right,1-v,v)
        elif act==3:
            # The last two pairs play back to back from the centre.
            v = np.abs(2*v-1)
        else:
            v = 2*np.minimum(v,1-v)
    k = a["ages"][side]
    speed = np.where(side==0,1.65,2.32)
    rise = np.minimum(1.,k*speed)
    arc = rise*(2-rise)+.13*np.sin(9*rise)*(1-rise)
    idle = .44+.14*np.sin(t*1.9+side*2)+.17*bass
    at = np.minimum(.84,arc*idle*f.knob["bounce"])
    gap = v-at
    coil = (v-at-.12)/np.maximum(.14,1-at-.12)*f.knob["coils"]
    spring = (gap>.12)&(abs(coil-np.rint(coil))<.144)
    head = (gap>=-.135)&(gap<.085)
    lip = (gap>=-.135)&(gap<-.062)
    for j,(tone,light) in enumerate((("kick","led"),("snare","cap"))):
        level = depth*(side==j)*(.55+.45*play)
        ink(rgb,i,c[tone],level*(head*1.1+spring*(.52+.48*bass)))
        ink(rgb,i,c[light],level*lip*(.76+.26*landing))
    # Corner pads deform on contact. At the drop the far bank strikes back.
    i,y,right,depth = pads
    side = (right ^ swap).astype(int)
    floor = (y<.5) ^ invert
    if chorus and act==2:
        floor ^= right
    age = a["ages"][side]
    pressure = np.exp(-age/.43)
    for j,tone in enumerate(("kick","snare")):
        light = depth*(side==j)*(floor | (chorus and act!=2))*(.15+.75*pressure+.16*landing)*play
        ink(rgb,i,c[tone],light*(~a["diag"][i] | (pressure>.3)))
        ink(rgb,i,c["led" if not j else "cap"],light*a["diag"][i]*.47)
    rgb *= s.light*min(1.,.2+.8*s.togo/8)*min(1.,.22+3*f.energy)*(1+.21*landing)
