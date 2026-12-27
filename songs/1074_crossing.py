"""Long Distance, seen through a windscreen. Sodium lamps crowd together
at the vanishing point. The tune pulls two headlights up from the waterline,
leaving blue reflections on the road. Each kick passes an expansion joint,
each snare brings the next bridge tower overhead. A green harbour gate
rises at the first shore, doubles at the next, then folds down from the sky."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Long Distance", "artist": "Fred V & Grafix", "bpm": 174, "seconds": 335}
SWATCHES = {"sodium": "#ff9421", "beam": "#fff2ae", "sea": "#1448fa",
            "pier": "#00ff95", "mist": "#199bff"}


def setup(cube):
    p = Place(cube)
    x, y, z = cube.xyz01.T
    horizontal = cube.rails & (np.abs(p.z) > np.abs(p.x))
    side = cube.rails & ~horizontal
    # Distance along each half of the arch, starting in the road centre.
    arch = np.where(cube.posts, y+.5, np.where(cube.top, 2.-abs(x-.5), abs(x-.5)))
    arch = np.where(cube.corners, np.where(cube.top, 1.5,.5), arch)
    face = ~side & (p.z>0)
    road = side & cube.bottom & (p.lane>.22)
    roof = side & cube.top & (p.lane>.45)
    pillar = (cube.posts | cube.corners) & ((p.z>0) | ((p.lane>.57) & ~cube.corners))
    def section(mask, *fields):
        return (np.flatnonzero(mask),) + tuple(v[mask] for v in fields)
    return dict(score=Score(), tune=Hero("lead",370,1400),
                front=section(face,arch,p.x,cube.diagonals,cube.corners),
                road=section(road,z,1/(1.25-z),p.x),
                roof=section(roof,z,p.x),
                water=section(pillar, y, p.z, p.x, cube.corners, cube.diagonals),
                tower=section(horizontal & cube.top & (p.z>0), abs(p.x), p.z),
                floor=section(horizontal & cube.bottom & (p.z>0), abs(p.x), p.z),
                time=0., miles=0., peak=0., pitch=.35, beam=.32,
                low=0., kick=9., snare=9., echo=[], hand=1.)


def paint(rgb, ids, colour, values):
    i = np.flatnonzero(values > .005)
    if i.size:
        rgb[ids[i]] += colour * values[i,None].astype(np.float32)


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["tune"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(time=0., miles=0., peak=0., beam=.32, low=0., kick=9., snare=9., echo=[])
    a["time"] += dt
    t = a["time"]
    a["kick"] = 0. if e.kick else a["kick"]+dt
    if e.snap:
        a["hand"] *= -1
        a["snare"] = 0.
    else:
        a["snare"] += dt
    a["low"] += (e.rumble-a["low"])*(1.-np.exp(-dt/.32))
    bass, k, sn = a["low"], a["kick"], a["snare"]
    surge = min(1., max(0.,(13-s.since)/4))
    motor = max(s.drive*min(1.,.28+t/42), surge)
    sea = min(1.,3.5*f.energy)
    part = (s.scene+s.drops)%4
    reply = e.beats//8%2
    reverse = e.beats//16%2
    a["miles"] += dt*(.11 + .34*motor + .26*bass + .46*e.thump)
    miles = a["miles"]

    # Pass the road lamps in perspective. A kick makes a pair of white
    # expansion joints race into view and split on the front crossbeam.
    j,z,dist,x = a["road"]
    d = (dist*3.6 + miles + .24*x*reply) % 1.
    lamp = np.clip((.14+.125*motor-d)*32,0,1)
    paint(rgb,j,c["sodium"],lamp*(.22+.81*z)*(.55+.45*motor))
    if k < 1.1:
        line = np.clip(1.3-abs(z-k*1.5)*4,0,1)
        paint(rgb,j,c["beam"],line*(.48+.47*motor))
    j,x,z = a["floor"]
    far = np.where(z>0,1.,.35)
    joint = np.clip(1.3-abs(x-(1.1-1.22*k if reverse else 1.22*k))*3.3,0,1)
    paint(rgb,j,c["sodium"],joint*(.6+.42*motor)*far)
    # The far shore is a broken line that advances as the bass comes in.
    stripe = abs((x*3+.3*np.sin(miles))%1-.5)
    paint(rgb,j,c["pier"],(stripe<.115+.10*surge)*far*(.2+.54*s.storm+.21*bass))

    # A dark swell lifts the waterline on each pylon. Reflection of the
    # opposing tower slides in counterpoint when the bass line opens up.
    j,y,z,x,corner,lace = a["water"]
    swell = .13+.38*bass+.065*np.sin(t*.83+2.4*z+1.6*x)
    if part == 2:
        swell += .12*x*np.sin(t*1.45)
    width = .072+.048*motor
    wake = np.clip((width-abs(y-swell))*34,0,1)
    paint(rgb,j,c["sea"],wake*(.48+.43*bass)*np.where(z>0,1.,.63)*(~corner|lace))
    if motor > .38:
        high = (1.-swell if part in (0,3) else .81-.19*x*a["hand"])
        paint(rgb,j,c["mist"],(abs(y-high)<.047)*(.42+.32*e.air)*(~corner))
    # Each snare carries a tower up the pillars, across the lintel and away.
    if sn < 1.75:
        climb = np.clip(1.25-abs(y-1.27*sn+.14*(z<0))*5.8,0,1)
        paint(rgb,j,c["mist"],climb*(~corner|lace)*(.37+.55*motor))
        j,x,z = a["tower"]
        lintel = np.clip(1.25-abs(x-(2.-1.55*sn))*3,0,1)
        paint(rgb,j,c["mist"],lintel*np.where(z>0,1.,.45)*(.55+.4*motor))
        j,z,x = a["roof"]
        recede = np.clip(1.3-abs(z-(1.85-1.28*sn))*3,0,1)
        paint(rgb,j,c["sea"],recede*(.42+.5*motor))
    j,z,x = a["roof"]
    if motor > .38:
        cable = abs((z*2.+miles*.32+x*.15*reply)%1-.5)
        paint(rgb,j,c["pier"],(cable<.105+.04*bass)*(.31+.32*e.air))

    # One continuous green doorway on the downbeat. It opens into paired
    # moving arches, then the reflected gate hangs upside down over the sea.
    j,u,x,lace,corner = a["front"]
    view = 2.-u if s.drops >= 3 else u
    if s.drops and (s.storm>.28 or surge):
        crest = .78+min(1.22, s.since*1.05)
        entrance = (view<crest) & (~corner|lace) & (view>.36)
        gate = (abs(view-(.96+.68*np.sin(.68*t)))<.20)
        if s.drops >= 2:
            gate |= abs(2.-view-(.96+.68*np.sin(.68*t)))<.14
        amount = np.maximum(entrance*surge*.83,gate*(~corner|lace)*(.35+.39*bass)*s.storm)
        paint(rgb,j,c["pier"],amount)
    rgb *= sea*s.light*(.20+.80*min(1.,max(0.,s.togo/10)))*(1-.23*h.shine)

    # Two headlights travel the front arch together. The attack jumps to
    # its pitch, then coasts, drawing a tapering echo where the beams were.
    if h.note:
        a["echo"] = a["echo"][-2:]+[[a["beam"],0.]]
        a["pitch"] = .14+1.69*h.pitch
        a["peak"] = 1.
    a["peak"] *= np.exp(-dt/.55)
    aim = a["pitch"] if h.on or a["peak"]>.13 else .89+.56*np.sin(t*.38)
    a["beam"] += (aim-a["beam"])*(1-np.exp(-dt/(.095 if h.on else .96)))
    pos = a["beam"] + (.08*x*a["hand"] if part == 1 else 0.)
    beam = abs(u-pos)
    power = sea*s.hero_light
    lens = (~corner|lace)
    # Cut a dark shoulder around the lamps so they read even inside the gate.
    rgb[j[beam < .245]] *= .06
    for trail in a["echo"]:
        trail[1] += dt
        if trail[1]<.94:
            reflection = np.clip(1.-abs(u-trail[0]+.25*trail[1])*5.,0,1)
            paint(rgb,j,c["mist"],reflection*lens*(beam>.245)*power*.66*np.exp(-trail[1]/.52))
    paint(rgb,j,c["mist"],np.clip(1.1-beam*5.7,0,1)*power*lens*.55)
    paint(rgb,j,c["beam"],(beam<.076+.072*h.level)*power*(~corner | ~lace)*(.53+.43*h.level+.39*a["peak"]))
