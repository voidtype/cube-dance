"""Three steel hoops only stay up by leaning on each other. Their planes cut the truss at
different angles, with a dark seam where one passes over another. A growl ratchets one hoop
round, a kick hammers the bottom joints and a snare sends filings out of the cut.
First the bone link shears and gravity takes the other two. In the quiet they float back
into alignment. The next fracture hurls the pieces sideways through the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ringshifter (Culprate Remix)", "artist": "Mefjus", "bpm": 172.02, "seconds": 218}
SWATCHES = {"cobalt": "#1543ff", "bone": "#ffe7bf", "rust": "#fa360c", "edge": "#bce1ff"}


def setup(cube):
    g = Place(cube)
    # Project the chords onto the centre lines so both sides of each beam catch the same cut.
    x, y, z = [np.clip(q/.78, -1., 1.).astype(np.float32) for q in (g.x,g.y,g.z)]
    return dict(score=Score(), growl=Hero("bass", 73, 254), g=g, x=x, y=y, z=z,
                front=(z>.95), grain=g.grain, ring=0, chorus=False, start=0,
                k=8., hit=8., blade=1, angle=np.zeros(3), target=np.zeros(3),
                stress=np.zeros(3), pace=0., torn=99., level=0.)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(k=8., hit=8., torn=99., growl=Hero("bass",73,254), start=0, ring=0)
        for key in ("angle","target","stress"):
            w[key].fill(0)
    h, g = w["growl"], w["g"]
    s = w["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    x,y,z = w["x"],w["y"],w["z"]
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    landing = chorus and not w["chorus"] and f.energy>.12
    w["chorus"] = chorus
    if (landing or s.drop) and w["torn"]>18:
        w["sideways"] = (s.drops + int(not s.drop))%2 == 0
        w.update(torn=0., start=e.beats, ring=1)
        w["target"][:] = [.54,-.48,.33] if not w['sideways'] else [-.45,.54,-.57]
    age = w["torn"]
    w["torn"] += dt
    burst = min(1.,max(0.,(13-age)/4))
    go = max(s.drive, burst)
    w["level"] += (go-w["level"])*(1-np.exp(-dt/.8))
    power = max(w["level"],burst)
    n = e.beats-w["start"]
    reverse = -1 if n//8%2 else 1
    doubled = n//16%2
    act = (n//32+s.drops*2)%5
    w["pace"] += dt*(.21+.38*power+.18*h.pitch)
    t = w["pace"]
    w["k"] = 0 if e.kick else w["k"]+dt
    w["hit"] = 0 if e.snap else w["hit"]+dt
    if e.snap:
        w["blade"] *= -1
    w["stress"] *= np.exp(-dt/.74)
    if h.note:
        j = (w["ring"]+reverse)%3
        w["ring"] = j
        # A complete throw of one bearing, then spring back part of the way.
        w["target"][j] = (-1 if w["angle"][j]>0 else 1)*(.31+.58*h.pitch)
        w["stress"][j] = 1.
    w["angle"] += (w["target"]-w["angle"])*(1-np.exp(-dt/(.34-.22*power)))
    w["target"] *= np.exp(-dt/5)
    a,b,d = w["angle"]
    bow = .17*np.sin(t*.62)
    # Three rounded square sections of the cage. Each returns signed distance across its band.
    u = y - (.22*np.cos(t)+a)*x + (.12+.21*np.sin(t*.7))*(z-1) - bow
    v = x + (b+.30*np.sin(t*.86))*y + .24*(z-1) + .26*np.sin(t*.61)
    r = .74*(x+reverse*y) + (d+.3*np.cos(t*.52))*(z-1) - .42*np.cos(t)
    if act == 1:
        u += .49*np.sin(t)*z
        v += .38*np.cos(t)*z
    elif act == 3:
        v = np.abs(v)-.54
    elif act == 4:
        u = np.abs(u)-.55
        r += .36*np.sin(t*1.3)
    if age < 4:
        # A split across the bone, then the other links accelerate out of their bearings.
        fall = 2.8*(age/4)**2
        if not w['sideways']:
            u += fall
            r += reverse*.74*fall
            v = np.abs(x)-min(1.,.16+age*.42)
        else:
            v += fall*w["blade"]
            r -= .74*fall
            u = np.abs(y)-min(1.,.12+age*.45)
    alive = min(1.,.22+3*f.energy)
    hold = .43+.57*min(1.,max(0.,s.togo/8))
    strength = alive*hold*(.56+.28*power+.16*burst)
    front = w["front"]
    def paint(mask, colour, amount):
        light = (mask*amount).astype(np.float32)
        for k in range(3):
            rgb[:,k] += light*colour[k]

    # The order of the lap joints changes with the last bearing hit.
    cuts = (u,v,r)
    metals = (c["cobalt"], c["rust"], c["bone"])
    for step in (2,1,0):
        j = (w["ring"]+step)%3
        hot = w["stress"][j]
        width = (.086+.036*power+.033*e.rumble+.074*hot+.034*burst)
        if j == 2:
            width *= .59
        if act == 3 and j == 1 or act == 4 and j == 0:
            width *= .68
        dist = cuts[j]
        gap = np.abs(dist)
        body = (gap < width) & (~g.corner | (front & ~f.cube.diagonals) | (j==w['ring']))
        # A receding edge and a narrow polished bevel. Leave the gap between the two lips black.
        rgb[gap < width+.04] *= .08
        shine = (.61+.27*hot+.22*(j==w["ring"])*h.level) * np.where(front,1.32,.78)
        paint(body & (dist<.53*width),metals[j],shine*strength)
        paint((dist>.69*width)&body, c["edge"] if j==0 else metals[j],
              strength*(.59+.25*hot))
        if hot>.12:
            paint((gap<.052)&front,c["edge"],hot*.79)
    # A kick hammers a pair of opposing anvils. The dents run towards one another.
    k = w["k"]
    if k<1.22:
        depth = (1-np.abs(x))+(y+1)+(1-z)*.74
        if doubled:
            depth = np.minimum(depth, (1-np.abs(x))+(1-y)+(1-z)*.74)
        paint(np.abs(depth-1.45*k)<.31, c["rust"], (1-.67*k)*(.38+.68*go))
    # Snare shears open a diagonal, the short edge splintering into blue filings.
    snap = w["hit"]
    if snap<1.4:
        split = np.abs(x-w["blade"]*y)+.32*(1-z)-1.49*snap
        paint((np.abs(split)<.21)&(w["grain"]>.33)&(z>-.5), c["edge"],
              (.25+.4*go)*(1-snap/1.4))
    if burst:
        # Wedges replace the falling links one tooth at a time.
        tooth = np.abs(g.arm-(.44+.27*np.cos(age*np.pi*.7)))
        paint((tooth<.088) & ~g.corner & (z>-.5), c["cobalt"], .91*burst)
        paint(g.corner & f.cube.diagonals & front, c["bone"], .62*burst)
    if e.air>.1:
        paint(g.corner & f.cube.diagonals & (y>0) & (x*reverse>0), c["rust"], e.air*.67)
    rgb *= alive*max(s.light,burst)*hold
