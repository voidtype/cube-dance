"""A clay brick rocks on one edge, falls flat and knocks cement out of the road.
The bass bows the paving into inverted catenaries. A square wheel can roll on
those, so at the drop it flies round the front of the truss. Each toot flips
it onto a fresh face. A second wheel takes the other lane on the return."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Bricks Don't Roll", "artist": "DJ Hazard", "bpm": 173, "seconds": 253}
SWATCHES = {"clay": "#ff1708", "edge": "#ff6237", "paver": "#4a65ad",
            "shadow": "#2e38da", "chalk": "#d7ff91", "dust": "#ccd7ef"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # One unit per side, starting at the bottom left, rising on the right.
    front = np.flatnonzero(z>.76)
    a,b = x[front],y[front]
    road = np.where(abs(a)>abs(b),np.where(a>0,1.5+b*.5,3.5-b*.5),
                    np.where(b>0,2.5-a*.5,.5+a*.5)).astype(np.float32)
    # The four depth beams carry the backs of the paving stones.
    behind = np.flatnonzero((z<=.76)&(np.abs(y)>.77)&(np.abs(x)>.78))
    dent = np.minimum(g.gaps[:,1],g.gaps[:,5])
    foot = np.flatnonzero(dent<.64)
    # A snare breaks the crust along the nearest edge of the contact patch.
    spray = []
    for i in (1,5,7,3):
        d = g.gaps[:,i]
        ids = np.flatnonzero(d<1.08)
        spray.append((ids,d[ids],g.grain[ids],g.lane[ids].astype(np.float32)))
    return dict(score=Score(), horn=Hero("lead",305,428), road=road, front=front,
                behind=behind, depth=g.z[behind], parity=(x[behind]*y[behind]>0),
                foot=foot,dent=dent[foot], left=x[foot]<0, spray=spray,
                t=0., skid=.45, kick=8., dust=8., source=0,  face=0.,
                tap=9.,  comp=0., step=0)


def fill(rgb,ids,tone,amount):
    for k in range(3):
        rgb[ids,k] += tone[k]*amount


def render(f,rgb):
    p,c = f.state,f.colour
    h = p["horn"]
    s = p["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        p.update(t=0.,skid=.45,kick=8.,dust=8.,face=0.,tap=9.,comp=0.,step=0)
    if s.drop:
        p.update(t=0.,skid=.015,face=0.)
    p["t"] += dt
    p["tap"] += dt
    p["dust"] += dt
    p["kick"] += dt
    if e.kick or s.drop:
        p["kick"] = 0.
        p["step"] += 1
    t = p["t"]
    beat = int(s.since) if s.drops else e.beats
    eight = beat//8
    act = s.scene%4
    surge = max(0.,1.-s.since/10.)
    go = max(s.drive,surge)
    second = s.drops>1
    rolling = s.drops and (s.storm>.65 or s.since<16) and s.togo>12
    way = -1 if (eight%4>=2)^second else 1
    alive = min(1.,3.2*f.energy)
    build = min(1.,max(0.,(32-s.togo)/16.))
    p["comp"] += (e.rumble-p["comp"])*(1.-np.exp(-dt/.13))
    bass = p["comp"]
    if rolling:
        speed = (.48,.78,.42,.64)[act]+.26*bass+.34*surge
        p["skid"] = (p["skid"]+way*speed*dt)%4
    else:
        # On flat ground, the centre of mass only rocks between the two feet.
        hop = min(1.,p["kick"]*1.6)
        p["skid"] = .5+(.38 if p["step"]%2 else -.38)*np.cos(hop*np.pi)
    if h.note or s.drop:
        p["tap"] = 0.
        p["face"] = .52 if h.pitch>.48 else -.52
        if rolling and not s.drop:
            p["skid"] = (p["skid"]+way*(.63+.33*h.pitch))%4
    if e.snap or s.drop:
        p["source"] = int(p["skid"]+.5)%4
        p["dust"] = 0.
    # Footings sink on the kick, hurling a broken lip out along all three edges.
    k = p["kick"]
    foot,r = p["foot"],p["dent"]
    stomp = max(0.,1.-k/1.18)
    sinks = r < (.095+.21*bass+.09*surge)
    one = p["left"]==(p["step"]%2==0)
    fill(rgb,foot,c["clay"],sinks*np.where(one,1.,.46)*(.24+.59*go))
    if stomp:
        ridge = np.abs(r-(.12+.48*k))
        fill(rgb,foot,c["edge"],(ridge<.15)*stomp*(.28+.7*go))
        fill(rgb,foot,c["shadow"],(r<.48)*stomp*go*(ridge>.18))
    # Equal lengths of paving. A square rolling on an inverted catenary
    # keeps its axle level. The moving gaps are the ends of the stones.
    ids,u = p["front"],p["road"]
    width = .5 if eight%2==0 else 2/3
    offset = (.09*t*way if rolling else 0.)+.11*bass
    arch = (u-offset)/width
    phase = np.abs(arch-np.floor(arch)-.5)
    lift = 1.-(np.cosh(1.763*phase)-1.)/.415
    spread = max(build,go,.84 if rolling else .0)
    road = (lift>.81-.26*bass)&((u<1.55)|(u>3.45)|rolling|(build>.38))
    fill(rgb,ids,c["paver"],road*(.16+.22*spread+.10*surge))
    fill(rgb,ids,c["shadow"],(lift>.89)*road*(.38+.44*go))
    if go>.15 or build>.3:
        # The far ends stagger, showing the teeth in perspective.
        z = p["depth"]
        slot = (z+.5*p["parity"]-.54*offset)%1
        base = (slot<.17+.19*bass+.17*surge)&(z>-.38-.54*spread)
        fill(rgb,p["behind"],c["shadow"],base*(.23+.6*spread))
        fill(rgb,p["behind"],c["paver"],base*(slot<.095)*e.air)
    # A spray breaks into coarse grains as it outruns the solid chip.
    age = p["dust"]
    if age<1.4:
        j,d,grain,lane = p["spray"][p["source"]]
        radius = .15+.78*age-.14*age*age
        delta = radius-d-.32*age*lane
        spray = (delta>-.08)&(delta<.37)&(grain>.30+.34*age)
        fill(rgb,j,c["dust"],spray*(1.-age*.67)*(.36+.65*go))
        fill(rgb,j,c["chalk"],(np.abs(delta)<.066)*go*(1.-age*.59))
    # An entire set of wheel rims meshes on entry. After eight beats
    # only the rolling brick and its opponent are left.
    if surge:
        tooth = (u-way*t*.64)%1
        fill(rgb,ids,c["clay"],(tooth<.37)*surge)
        fill(rgb,ids,c["chalk"],(tooth<.08)*surge)
    rgb *= s.light*alive*min(1.,.13+.1*max(0.,s.togo))*(1.+.26*surge)
    # A face has a dark frog in the centre and a hard bright leading edge.
    tap = max(0.,1-p["tap"]/.63)
    reach = .28+.095*go+.11*tap
    centres = [p["skid"]]
    if rolling and (second or act==1 or eight%4==3):
        centres.append((2.-p["skid"] if second else p["skid"]+2)%4)
    for n,centre in enumerate(centres):
        v = (u-centre+2)%4-2
        rim = np.abs(v)
        mask = (rim<reach)&(np.abs(v-.09*p["face"])>.034)
        load = (.82+.40*go+.28*tap)*alive*s.hero_light
        rgb[ids[rim<reach+.103]] *= .055
        fill(rgb,ids,c["clay"],mask*load)
        bevel = np.abs(v-way*(1-2*n)*(reach-.073))<.074
        fill(rgb,ids,c["edge"],bevel*load*(.52+.39*h.level))
        fill(rgb,ids,c["chalk"],(rim<.078)*tap*1.2*alive*s.hero_light)
