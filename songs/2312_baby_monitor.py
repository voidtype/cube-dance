"""A nursery monitor on the sill. One green pilot for breath, then the vocal
advances a ladder of lamps into amber. At overload the call turns the corner
in red and three sleepy lights stumble after it. Later alarms split into
two receivers and then hang from the ceiling. In the break only the dial listens."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Baby again..", "artist": "Fred again../Skrillex/Four Tet", "bpm": 127.0, "seconds": 319}
SWATCHES = {"pilot": "#3bff27", "warn": "#ffb000", "alarm": "#ff1003",
            "sleep": "#ff6823", "bulb": "#fff6ab", "case": "#cb2a01"}


def setup(cube):
    x, y, z = cube.xyz.T/1.3
    # Four orientations of the receiver. The dial bends onto a second rail.
    layouts = {}
    for sy in (1,-1):
        for sx in (1,-1):
            u,v = x*sx, y*sy
            face = z>.79
            dial = face & (v<0) & ~cube.posts
            spill = cube.posts & face & (u>0)
            order = np.flatnonzero(dial|spill)
            p = np.where(dial, .5*(u+1), 1.5+.5*v)[order]
            cell = np.minimum(17, (np.maximum(p,0)*9).astype(int))
            cut = np.abs(p*9-cell-.5)<.342
            meter = np.flatnonzero(cube.posts & ~spill)
            height = (v[meter]+1)*.5
            lid = np.flatnonzero((v>0) & ~cube.posts)
            base = np.flatnonzero((v<0) & ~cube.posts & ~dial)
            rails = []
            for idx in (lid,base):
                cross = np.abs(z[idx])>np.abs(u[idx])
                along = np.where(cross,u[idx],z[idx])
                rails.append((idx, along, cross, z[idx]>.79))
            layouts[sx,sy] = (order, cell, cut, meter, height, z[meter]>0, u[meter]>0, *rails)
    paths = []
    for corners in ((2,3,1,5),(4,5,7,3),(6,7,3,1)):
        parts = []
        for j,(start,end) in enumerate(zip(corners,corners[1:])):
            idx,frac = cube.route(start,end)
            parts.append((idx,j+frac))
        paths.append(parts)
    return dict(hero=Hero("voice", 310, 670), score=Score(), layouts=layouts,
                paths=paths, peak=0., syllable=0., kick=9., clap=9., origin=0,
                time=0., pop=0., bass=0., blink=0, words=0)


def add(rgb, idx, level, tone):
    k = np.flatnonzero(level>.005)
    rgb[idx[k]] += level[k,None]*tone


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=9., clap=9., peak=0., origin=0, time=0., words=0, pop=0., blink=0)
    if s.drop:
        st.update(origin=e.beats, peak=17., words=0)
    b = e.beats-st["origin"]
    reply, duplex, part = b//8%2, b//16%2, b//32%4
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["blink"] ^= 1
    if h.note:
        st["words"] += 1
        st["pop"] = 1.
        st["syllable"] = h.pitch
    st["pop"] *= np.exp(-dt/.33)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.13))
    bass = min(1., 1.22*st["bass"])
    awake = min(1., max(0., (13-s.since)*.25))
    go = max(awake, s.drive, .52*e.drive)
    alive = min(1., 4*f.energy)
    build = min(1., max(0., s.togo/9)) if s.since>14 else 1.
    intro = not s.drops and s.opened<12
    wake = min(1., .18+s.opened/14) if intro else 1.
    flip = -1 if s.drops and (part%2 == 1) ^ (s.drops%2 == 0) else 1
    ceiling = -1 if s.drops>=3 or s.drops and part==2 else 1
    order, cell, cut, meter, high, near, side, lid, base = st["layouts"][flip,ceiling]
    # The kick closes a pair of shutters on the underside, with a short rebound.
    idx,q,cross,front = base
    k = st["kick"]
    reach = .12+.85*np.exp(-k*2.9)+.24*np.exp(-((k-.54)*9)**2)
    trap = np.where(cross,np.abs(q),.5-.5*q)
    if reply:
        trap = 1-trap
    teeth = (np.abs(trap*5%1-.5)<.40)
    shutter = (trap<reach)*teeth*(.38+.55*e.thump)*((~cross) | (q>0) | (reply==1))
    add(rgb, idx, shutter*go*wake, c["alarm"])
    add(rgb, idx, (np.abs(trap-reach)<.072)*go*wake*.58, c["warn"])

    # A second contact clicks shut at the high end of the dial on a kick.
    contact = (cell>=14) & (cell>=18-5*reach) & cut
    add(rgb,order,contact*wake*go*.75,c["alarm"])

    # Low frequencies ratchet the other meters, one running backwards.
    steps = np.clip(np.floor(high*7),0,6)
    lit = 1+int(5.9*bass)
    units = np.where(side ^ bool(duplex),6-steps,steps)
    if part == 3:
        units = np.abs(steps-3)*1.6
    lamps = (np.abs(high*7-steps-.5)<.302)
    banks = (.36+.50*near)*wake*(.17+.83*go)
    banks *= near | (side == bool(reply))
    if intro:
        banks *= near
    add(rgb, meter, (units<lit)*lamps*banks, c["case"])
    add(rgb, meter, (units==lit-1)*lamps*banks, c["warn"])
    if duplex or awake:
        add(rgb, meter, (np.abs(high-min(1.,1.8*k))<.116)*go*wake*near, c["alarm"])

    # Two groups of three alert lamps answer the clap. Hats tick in the spaces.
    idx,q,cross,front = lid
    r = np.where(cross,np.abs(q),.5-.5*q)
    if reply:
        r = 1-r
    bank = np.minimum(2,(3*r).astype(int))
    pair = (np.abs(3*r-bank-.5)<.38)
    d = st["clap"]-.135*bank
    call = np.clip(1-d*2.6,0,1)*(d>=0)*pair
    gain = (.38+.54*front)*wake*go*(front | (~cross))
    add(rgb, idx, call*gain, c["bulb"] if st["blink"] else c["sleep"])
    tick = max(0.,1-abs(f.audio.beat-.51)*6)*e.air
    add(rgb, idx, (~pair)*gain*(.21+1.45*tick), c["warn"])
    if s.drops and (duplex or awake):
        add(rgb, idx, pair*(bank==(b+reply)%3)*gain*.78,c["alarm"])

    # The three late risers take different routes, stopping to blink at each joint.
    if s.drops and go>.22:
        for j,path in enumerate(st["paths"]):
            phase = (s.since - .36*j) % 8
            if s.since < .36*j or (not awake and j != b//4%3):
                continue
            w = 3-abs(3-.75*phase)
            pos = w-.12*np.sin(6.283*w)
            for ix, along in path:
                dist = np.abs(along-pos)
                if dist.min() < .28:
                    add(rgb,ix,np.clip((.216-dist)*12,0,1)*go*.72,c["sleep"])
                    add(rgb,ix,(dist<.078)*go*.84,c["bulb"])
    rgb *= alive*wake*s.light*(.21+.79*build)*(1-.16*h.level)

    # Vocal loop: each syllable kicks the pointer. Its peak hangs one lamp above.
    scale = min(1., .15 + (e.beats//8)*.12) if not s.drops else 1.
    sound = min(1., .72*h.level+.43*st["pop"]+.16*st["syllable"])
    target = 1+int(scale*(1+7*sound) + go*wake*(1+7*sound) * bool(s.drops))
    target = min(18,max(target, int(awake*(18-7*min(1.,s.since)))))
    st["peak"] = max(target,st["peak"]-dt*2.6)
    row = np.zeros((18,3),np.float32)
    row[:5] = c["pilot"]*.71
    row[5:9] = c["warn"]*.89
    row[9:] = c["alarm"]*1.08
    row[target:] = 0
    row[target-1] = c["bulb"]*(.65+.58*st["pop"]) if target>1 else c["pilot"]
    if int(st["peak"])>target:
        row[int(st["peak"])-1] = c["sleep"]*.83
    row[0] = c["pilot"]*(.75+.18*np.sin(st["time"]*1.57))
    bright = alive*s.hero_light*(.47+.53*build)*(.70+.28*h.level+.22*awake)
    rgb[order] += row[cell]*(cut*bright)[:,None]
    if s.drops>=2 and (awake or reply) and go>.5:
        # Second receiver at the opposite front corner repeats the held peak.
        ix,num,mask = st["layouts"][-flip,ceiling][:3]
        add(rgb,ix,mask*(num>=9)*(num<st["peak"])*(num>11)*bright*.78,c["alarm"])
