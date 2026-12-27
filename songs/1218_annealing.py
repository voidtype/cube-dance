"""You Make It Better. Crossed filters reveal the strain in four corners of a block of glass.
Purple fringes crowd around acid gold knots, pulled taut by the snare and compressed by the sub.
As the glass heats the fringes stretch out. At the break one knot springs into three clear rays.
The next two breaks split opposite knots together and send the rays back to their source."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "You Make It Better", "artist": "Sub Focus/Culture Shock/TC", "bpm": 174.0, "seconds": 358}
SWATCHES = {"stress": "#8007ff", "gold": "#e2fa02", "glass": "#bafffa",
            "uv": "#3300f5", "heat": "#db24fb"}


def setup(cube):
    g = Place(cube)
    face = np.flatnonzero(g.z > -.05)
    # The fringes curve across each strip. Close to the joint even a small
    # change of the angle of the analyser changes the fringe order.
    x, y, z = (a[face].astype(np.float32) for a in (g.x,g.y,g.z))
    radial = np.sqrt((1-abs(x))**2+(1-abs(y))**2+(1-z)**2)
    order = np.sqrt(radial+.018)
    rays = []
    for corner in (3, 5, 7, 1):
        d = g.gaps[:,corner]
        group = np.flatnonzero(d < 1.02)
        axes = np.abs(cube.xyz[group]-cube.corner_xyz[corner]).argmax(1)
        rays.append((group,d[group].astype(np.float32),axes))
    return dict(score=Score(), lead=Hero("lead", 296, 680), rays=rays,
                face=face, x=x, y=y, z=z, order=order, r=radial, diag=x*y > 0,
                lace=cube.diagonals[face], kick=8., snap=8., twist=0., heat=0.,
                notes=[], index=0, anchor=0, hand=1, act=0, time=0.)


def add(rgb, idx, col, scale):
    v = np.asarray(scale,np.float32)
    lit = np.flatnonzero(v > .004)
    ii, values = idx[lit], v[lit]
    for j in range(3):
        rgb[ii,j] += col[j]*values


def render(f,rgb):
    st, c = f.state, f.colour
    h = st["lead"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=8., snap=8., twist=0., heat=0., notes=[], index=0, act=0, anchor=0, time=0.)
    st["time"] += dt
    if s.drop:
        st["anchor"] = e.beats
        st["act"] = s.drops
        # If cued into a later chorus, keep its own direction of travel.
        if f.track and f.track.phrase:
            prior = ""
            count = 0
            for p in f.track.phrases:
                if p.time > f.track.phrase.time:
                    break
                count += int(p.kind == "chorus" and prior != "chorus")
                prior = p.kind
            st["act"] = max(count,s.drops)
    n = e.beats-st["anchor"]
    reverse = (n//8)%2
    axis = (n//16)%2
    act = st["act"]
    mode = (n//32 + max(0,act-1))%4
    age = s.since
    wide = min(1., max(0.,(14-age)/4))
    drive = max(s.drive, .62*e.drive, wide)
    power = min(1.,f.energy*3.6)
    st["heat"] += (min(1.,.22+s.storm*.8+e.lift*.58+.18*axis)-st["heat"])*(1-np.exp(-dt/6))
    st["twist"] += dt*(.024+.075*drive+.075*e.rumble)
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["hand"] *= -1

    # Rings relax from the corners into broad curves. A black cross turns between the filters.
    i,x,y,z,r = (st[k] for k in ("face","x","y","z","r"))
    angle = st["time"]*np.pi/32 + .53*mode
    u,v = np.cos(angle),np.sin(angle)
    cross = np.minimum(np.abs(u*x+v*y), np.abs(u*y-v*x))
    mask = (cross > .41-.20*drive) & (z > .44)
    if s.storm < .52:
        mask &= (st["diag"] == reverse) | (r > .69-.36*drive)
    load = np.float32(e.rumble*(.55+.45*drive))
    turns = 6.8 - 4.45*st["heat"]
    curl = st["order"]*turns + .41*load*(1-r)
    if mode == 1:
        curl += .54*x*y
    elif mode == 2:
        curl -= .73*np.abs(y+.4*x)
    elif mode == 3:
        curl += .44*(z+x-y)
    sign = np.where(st["diag"] == bool(axis),1.,-1.).astype(np.float32)
    fringe = np.cos((curl - sign*np.float32(st["twist"]%1))*np.float32(2*np.pi))
    strength = np.where(st["diag"] == reverse, 1., .36+.41*drive).astype(np.float32)
    purple = mask * (fringe < -.68+.22*drive) * strength
    yellow = mask * (fringe > .925-.10*load) * strength
    add(rgb,i,c["stress"],purple*(.53+.37*drive))
    add(rgb,i,c["gold"],yellow*(.285+.125*load))
    # Sub pressure packs the glass towards two diagonal joints, leaving the lacing exposed.
    knot = (r < .12+.23*load) & (st["diag"] == reverse) & ~st["lace"]
    add(rgb,i,c["uv"],knot*(.32+.56*load))

    # Kick pushes inward from the middle of the beams, snare pulls one side sharply out of true.
    kick, snap = st["kick"],st["snap"]
    if kick < 1.1:
        wave = np.abs(r-1.02+kick*1.08)
        add(rgb,i,c["heat"],(wave < .165)*drive*(.76-.46*kick))
    if snap < 1.2:
        hit = (y if axis else x)*st["hand"]
        crack = (hit > .76) & (np.abs(r-1.12*snap)<.22)
        add(rgb,i,c["gold"],(crack | (st["lace"] & (hit > .65)))*drive*(.47-.39*snap))
    if wide:
        # A damped twang leaves a clear hole in the stress field.
        dist = .65+.25*np.sin(7*age)*np.exp(-age*.45)
        clear = (np.abs(r-dist)<.142) & ((st["diag"] == reverse) | (act > 1))
        add(rgb,i,c["glass"],clear*wide*.39)
        add(rgb,i,c["gold"],st["lace"]*wide*.43)

    squeeze = min(1., .22+.095*max(0.,s.togo)) if age > 16 else 1.
    rgb *= power*s.light*squeeze*(1.-.25*h.level)

    # One fork per attack. Pitch selects the source and the fastest of three refracted paths.
    if h.note or s.drop:
        st["index"] += 1
        source = (2*int(h.pitch>.45) + (st["index"]+reverse)%2) % 4
        if s.drop:
            source = (0,2,1)[(act-1)%3]
        st["notes"] = st["notes"][-1:]+[[source,0.,h.pitch]]
        if (act >= 2 and s.storm > .65 and st["index"]%2 == 0) or s.drop:
            st["notes"].append([source^1,0.,1.-h.pitch])
    for ray in st["notes"]:
        source, t, note = ray
        group,d,axes = st["rays"][source]
        speed = (.45+.45*drive) * (1.+.22*note)
        shift = np.array([1.,.78,.57],np.float32)
        distance = t*speed*np.roll(shift,int(note*3))[axes]
        if act >= 3 and s.storm > .6:
            distance = 1.-distance
        gap = np.abs(d-distance)
        gain = max(0.,1-t/1.7)
        beam = np.clip((.09+.023*wide-gap)*28,0,1)
        add(rgb,group,c["glass"],beam*gain*power*s.hero_light*squeeze*(.68 if act < 3 else .56))
        ray[1] += dt
    st["notes"] = [ray for ray in st["notes"] if ray[1] < 1.7]
    # Where the rays overlap, limit glare without changing the hue of the glass.
    gain = np.float32(.64)/np.maximum(.64, rgb[:,1]+.21*rgb[:,0])
    for k in range(3):
        rgb[:,k] *= gain
