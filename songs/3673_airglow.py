"""Airglow from orbit. A thin apple-green horizon hangs over scattered fires.
Every kick stirs a fire and only later does its shock ring lift the atmosphere.
The keys light knots in that skin, pitching them over the roof. A clap strips
off the outer layer. All four fires erupt at the drop, throwing the horizon
into folds. On the return a second sea pours down to meet the first."""
from math import exp, sin
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Airglow Fires", "artist": "Lone", "bpm": 120.0, "seconds": 361}
SWATCHES = {"sky": "#45ff79", "deep": "#009567", "rim": "#dbffab",
            "fire": "#ff4905", "coal": "#ee2301"}
KNOBS = {"swell": Knob(1, .2, 1.6), "embers": Knob(1, .25, 1.8)}
PADS = {"eruption": Pad("fire", "fire"), "twin sea": Pad("toggle", "sky")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Continue a vertical wave over the roof and underneath the floor.
    u = np.where(abs(x) > abs(z), z, x)
    arc = np.where(cube.rails, np.sign(y)*(2-abs(u)), y)
    side = np.sign(x)
    front = np.where(z > .74, 1., np.where(z < -.45, .21, .46)).astype(np.float32)
    land = np.flatnonzero(y < -.69)
    phase = (g.around[land]*np.pi*2).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead", 320, 1140), arc=arc, side=side, z=z,
                front=front, angle=(g.around*2*np.pi).astype(np.float32), grain=g.grain,
                d=(g.gaps[:, [1,5,4,0]]*2).T.copy().astype(np.float32),
                sky=np.flatnonzero((z>.78) & (arc>-.85)), land=land, phase=phase,
                fuel=(.52+.48*g.grain[land]), diag=cube.diagonals, clock=0., tide=0.,
                bass=0., slap=9., turn=1, rings=[], glints=[], blast=99., start=0, second=False)


def band(d, w):
    return np.clip((w-abs(d))*24+.5, 0, 1)


def add(rgb, colour, light, idx=None):
    if idx is None:
        for k in range(3):
            rgb[:,k] += light*colour[k]
        return
    j = np.flatnonzero(light > .008)
    if j.size:
        rgb[idx[j]] += light[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(rings=[], glints=[], blast=99., slap=9., bass=0., start=0,
                 second=False, hero=Hero("lead",320,1140))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["blast"] += b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-exp(-b/.21))
    low = float(v["bass"])
    if s.drop or f.pad["eruption"].pressed:
        v.update(blast=0., start=e.beats, rings=[[k, .22] for k in range(4)])
        if s.drop:
            v["second"] = s.drops%2 == 0
            if f.track and f.track.phrase:
                v["second"] = any(p.kind=="chorus" and p.time<f.track.phrase.time
                                  for p in f.track.phrases)
    n = e.beats-v["start"]
    mirror, act = n//8%2, n//32%4
    twin = v["second"] ^ f.pad["twin sea"].active
    launch = v["blast"]
    crest = min(1., max(0., (10-launch)*.5))
    intro = f.track and f.track.phrase and f.track.phrase.kind == 'intro'
    drive = max(crest,s.drive*(.18 if intro else 1.))
    t, a, y = v["clock"], v["angle"], v["arc"]
    front, side = v["front"], v["side"]
    v["tide"] += b*(.22+.48*drive+.38*low)*(-1 if n//16%2 else 1)
    tide = v["tide"]
    if e.kick and launch>.38 and drive>.26:
        v["turn"] *= -1
        source = int(v["turn"]>0)
        v["rings"].append([source,0.])
        if n//16%2 or crest:
            v["rings"].append([3-source,-.23])
    # Ground lights. Islands grow together under the sub and burst from
    # their centres on the kick. The high hats pick out individual coals.
    i, u = v["land"], v["phase"]
    heat = np.cos(7*u + .6*sin(t*.8)) + .53*np.sin(13*u-tide)
    island = np.clip((heat-.97+.63*low+.25*e.thump)*4,0,1)
    fire = island*v["fuel"]*(.36+.42*drive+.37*low)*front[i]
    add(rgb,c["coal"],fire*f.knob["embers"],i)
    add(rgb,c["fire"],(heat>.87)*(v["fuel"]>.88-.25*e.air)*(.42+.65*drive),i)

    # Intersections of successive shock spheres with the truss. The
    # delayed pressure at the old horizon displaces the green line.
    push = np.zeros_like(y)
    shock = np.zeros_like(y)
    for r in v["rings"]:
        k, age = r
        r[1] += b
        if age<0:
            continue
        d = v["d"][k]
        radius = .18+1.24*age
        if age<.67:
            add(rgb,c["fire"],band(d-radius,.21)*(.46+.73*drive)*(1-age/.85))
        late = radius-.36
        ripple = band(d-late,.086+.055*low)*min(1.,max(0.,(2.4-age)*.7))
        shock = np.maximum(shock,ripple)
        push += np.maximum(0.,1-abs(d-y*.56-late)*1.8)**2*(.72 if k<2 else -.43)
    v["rings"] = [r for r in v["rings"][-7:] if r[1]<2.45]
    swell = f.knob["swell"]
    if mirror:
        fold = np.cos(tide+side*.7)*np.sin(a*3)
    else:
        fold = np.sin((1+act%2)*a-tide)+.41*np.sin(3*a+1.4*tide)
    height = .08+.15*sin(.41*t)+swell*(.47*push+(.06+.76*drive)*fold)
    if launch < 2:
        height = (-1+2.6*sin(launch*1.57))*(1-launch/2)+height*(launch/2)
    diff = y-height
    width = .055+.10*drive+.08*low+.075*crest
    wave = band(diff,width)
    if twin or act==2:
        wave = np.maximum(wave, band(y+height-.35*side,width*.8)*(.11+.72*drive))
    edge = band(diff-width,.047+.025*drive)
    add(rgb,c["deep"],shock*front*(.14+.68*drive)*((v['z']>0) | (crest>.5)))
    add(rgb,c["sky"],wave*front*(.47+.44*drive+.28*crest))
    add(rgb,c["rim"],edge*front*(.52+.44*low))
    # A skin tears loose from the wave and shears across the top.
    peel = v["slap"]
    if peel < 1.05 and drive>.25:
        gap = y-(.38*height+1.64*peel+.11)
        add(rgb,c["sky"],band(gap,.16)*front*min(1.,1.05-peel)*(.44+.66*drive))
    if crest:
        # Crossed truss ties at the breaking wave.
        add(rgb,c["sky"],v["diag"]*front*crest*(.53+.46*np.cos(3*a-tide)))
        add(rgb,c["fire"],band(abs(y)-1.4,.17)*front*crest*(.56+.42*e.thump))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.19*h.shine)

    # A new chord tears a bright knot off the line at its actual height.
    i = v["sky"]
    if h.note and (not intro or not v['glints']):
        hand = 1 if h.pitch>.43 else -1
        origin = float(np.mean(height[i][side[i]==hand]))
        v["glints"].append([0.,hand,origin,h.pitch])
    for g in v["glints"]:
        age,hand,origin,pitch = g
        g[0] += b
        path = np.where(side[i]==hand,y[i],4-y[i])
        tip = origin+(.62+pitch*1.32)*age
        gap = path-tip
        add(rgb,c["sky"],band(gap+.19,.26)*max(0.,1-age/1.35)*s.hero_light,i)
        add(rgb,c["rim"],band(gap,.12)*max(0.,1.15-age)*s.hero_light,i)
    v["glints"] = [g for g in v["glints"][-5:] if g[0]<1.35]
    rgb *= min(1.,.16+3*f.energy)
