"""The view from a nail in a rolling tyre. Two spotted masks take turns
rolling it across the front, each pluck hammering the tangerine nail.
It stops dead against the floor, leaving the arch in slate-blue chalk.
The kick stamps a tread, the snare peels it loose and the bass flexes the rubber.
At the drop the nail slips outside the rim and hooks backwards on landing.
The two players roll against each other until only the tyre prints are left."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Fabienk (deadmau5 Remake)", "artist": "deadmau5", "bpm": 128.0, "seconds": 330}
SWATCHES = {"nail": "#ff6309", "iron": "#ffdf99", "slate": "#426fcb", "rubber": "#263778", "nose": "#fc230c"}
KNOBS = {"overhang": Knob(1.,.45,1.65), "chalk": Knob(1.,.35,1.7)}
PADS = {"skid": Pad("hold","nail"), "stud": Pad("fire","iron")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero(z>.79)
    rails = np.flatnonzero(cube.rails)
    u = np.where(abs(x)<abs(z),x,z)
    pegs = np.flatnonzero(cube.corners & (z>0))
    # Project the arch onto the frame along sight lines from the hub.
    angle = np.arctan2(y[face],x[face])
    return dict(hero=Hero("lead",410,1240), score=Score(), front=face, angle=angle, outer=(z[face]>.934),
                chalk=np.zeros_like(angle), x=x, y=y, z=z, pegs=pegs, crossed=cube.diagonals,
                rails=rails, u=u[rails], posts=np.flatnonzero(cube.posts), hand=0, start=0,
                turn=0., pedal=0., roll=0., tread=0., kick=9., clap=9., hit=9.,
                manual=9., pitch=.5, low=0., side=1, hooked=False)


def add(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",410,1240), turn=0., pedal=0., roll=0., tread=0.,
                 kick=9., clap=9., hit=9., manual=9., start=0, low=0., hooked=False)
        v["chalk"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(turn=0., pedal=0., start=e.beats, hit=0., hooked=True)
        v["chalk"][:] = 0.
    n = e.beats-v["start"]
    act, swap, double = s.scene%4,n//8%2,n//16%2
    burst = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,burst)
    weight = .28+.72*go
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    k, sn, bass = v["kick"], v["clap"], v["low"]
    if e.snap:
        v["side"] *= -1
    v["hit"] += dt
    v["manual"] = 0. if f.pad["stud"].pressed else v["manual"]+dt
    pluck = h.note or (h.on and v["hit"]>.22 and abs(h.pitch-v["pitch"])>.132)
    if pluck:
        v.update(hit=0., pitch=h.pitch, hand=1-v["hand"], pedal=v["pedal"]+.05+.042*h.pitch)
    punch = max(np.exp(-v["hit"]/.38),.71*h.level)
    # A moving contact patch. The arches widen as the speed picks up.
    spin = v["pedal"]*(1-np.exp(-dt/.095))
    v["pedal"] -= spin
    pace = (.3,.4,.25,.5)[act]
    if v["hooked"]:
        pace = (.51,.33,.48,.63)[act]
    v["turn"] += (dt*pace*(.32+.68*go)+spin)*(-1 if f.pad["skid"].held else 1)
    v["roll"] += dt*(.39+.75*go+.5*bass)*(1-2*swap)
    if e.kick or s.drop:
        v["tread"] += .36 if not double else -.48
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0.,1.-5*abs(phase-.5))*min(1.,3*e.air)
    i,u = v["rails"],v["u"]
    z,x,y = v["z"][i],v["x"][i],v["y"][i]
    floor = y<0
    power = np.where(z>.78,1.,np.where(z>-.45,.45,.09))*weight
    # Bass bends the print into chevrons on the floor rails. Impact
    # spreads out from the point of contact, leaving two black cuts.
    shear = np.where(abs(y)>.933,1.,-1.)*(.058+.145*bass)
    groove = u*(2.26+.56*double)+shear+v["tread"]+.35*v["roll"]
    tread = abs(groove-np.rint(groove))<.071+.084*bass
    d = abs(u-.56*(1-2*(int(v["turn"])%2)))
    patch = abs(d-1.6*k)
    add(rgb,i,c["slate"],floor*tread*power*(.54+.51*bass))
    add(rgb,i,c["nail"],floor*(patch<.193)*power*max(0.,1.1-k))
    add(rgb,i,c["iron"],floor*(patch<.064)*power*max(0.,.83-k))
    # Snare peels orange rubber off the top edge. The hat picks out
    # the individual studs on the depth rails between the two players.
    peel = abs((abs(u)*2-.8 if double else u*v["side"])-.82+2.2*sn)
    add(rgb,i,c["nose"],(~floor)*(peel<.22)*power*max(0.,1.1-sn))
    add(rgb,i,c["iron"],(~floor)*tread*hat*power)
    if burst:
        add(rgb,i,c["nail"],(~floor)*(~tread)*(abs(u)>.4)*burst*power*.78)
    i = v["posts"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    # The tyre flattens and rebounds under the weight of the bass.
    rise = -.74+.78*bass+.27*np.sin(v["roll"]+x*2.3)
    tooth = abs(y-rise) if not swap else abs(abs(y)-.25-.36*bass)
    road = np.where(z>0,1.,.13)*weight
    add(rgb,i,c["rubber"],(tooth<.115+.09*bass)*road)
    add(rgb,i,c["slate"],(tooth<.05+.072*bass)*road*(.48+.62*bass))
    skid = abs(y-.85+2.65*sn)
    add(rgb,i,c["nail"],(skid<.22)*road*(x*v["side"]>0)*max(0.,1.-sn))
    # The original two spotted masks now trade the wheel at ground level.
    i = v["pegs"]
    face = v["y"][i]<0
    player = (v["x"][i]>0)==bool(v["hand"])
    eye = (~v["crossed"][i]) & (v["z"][i]>.936)
    add(rgb,i,c["iron"],face*eye*(.24+.36*player)*weight)
    add(rgb,i,c["nose"],face*player*v["crossed"][i]*(.48+.65*punch))
    add(rgb,i,c["slate"],(~face)*eye*(player!=bool(swap))*weight*(.33+.53*e.crack))
    add(rgb,i,c["nail"],(~face)*v["crossed"][i]*max(burst,hat*.68))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1.-.23*punch)

    # Cycloid, then prolate trochoid. The horizontal velocity changes sign
    # on contact once the nail is longer than the wheel radius.
    i, angle = v["front"],v["angle"]
    extension = max(float(v["hooked"]),float(f.pad["skid"].held))
    r = 1.+extension*1.23*f.knob["overhang"]
    v["chalk"] *= np.exp(-dt/(.31*f.knob["chalk"]))
    def nail(turn, intensity):
        p = turn%1.
        x = (1-2*(int(np.floor(turn))%2))*(1.14*(p-.5-r*np.sin(TAU*p)/TAU))
        y = -.95+.94*(1-np.cos(TAU*p))+.19*(1-r)*np.cos(TAU*p)
        q = angle-np.arctan2(y,x)
        dist = abs(q-TAU*np.rint(q/TAU))
        width = .125+.077*punch+.046*burst
        np.maximum(v["chalk"],np.clip((width+.186-dist)*7,0,1)*intensity,out=v["chalk"])
        return dist,width
    heads = [(*nail(v["turn"],1.),1.)]
    if burst or (v["hooked"] and double and go>.5) or v["manual"]<3.:
        copies = max(burst, min(1.,3.-v["manual"]), .71 if double else 0.)
        heads.append((*nail(v["turn"]+1.+.22*swap,copies),copies))
    gain = s.hero_light*(.28+.72*min(1.,max(0.,s.togo/6)))
    add(rgb,i,c["slate"],v["chalk"]*gain*(.49+.22*go+.22*burst)*v["outer"])
    for d,w,level in heads:
        rgb[i[d<w+.113]] *= .12
        add(rgb,i,c["nail"],(d<w)*level*gain*1.23)
        add(rgb,i,c["iron"],(d<w*.42)*level*gain*punch)
    rgb *= min(1.,.46+3*f.energy)
