"""A nightingale floor in an empty palace. Cedar boards dip under invisible
steps. Veela's notes make pairs of sharp lime chirps spring out of the wood.
A silhouette passes across a persimmon paper screen and the snare catches its blade.
At the drop every board sings. A black diagonal cuts the screen, the halves slide
past one another and fall, and long strips of paper flutter down in their wake.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ghost Assassin - Original Mix", "artist": "Maduk, Veela", "bpm": 176, "seconds": 221}
SWATCHES = {"cedar": "#a43622", "paper": "#ff3840", "shadow": "#8b1042",
            "edge": "#ff9982", "song": "#aaff04", "steel": "#eeeaff"}


def setup(cube):
    p = Place(cube)
    x,y,z = p.x,p.y,p.z
    # Three parallel sets of boards. The two ends carry the sound round to the posts.
    ground = (y<0) & ~p.post
    floor = np.flatnonzero(ground)
    screen = np.flatnonzero(~ground)
    fx, fz = x[floor], z[floor]
    plank = fx + .24*fz
    # A U-shaped path from the left eave to the right along the front threshold.
    u = np.where(ground, x, np.sign(x)*(2+y))
    lip = np.flatnonzero((z>.77) & (ground | p.post))
    return dict(score=Score(), h=Hero("voice",370,1160), floor=floor, screen=screen,
                x=x[screen], y=y[screen], z=z[screen], post=p.post[screen],
                fx=fx, fz=fz, seam=abs((plank+.16) % .32-.16), grain=p.grain[floor],
                lip=lip, u=u[lip], note=8., kick=8., snap=8., step=0, chirps=[],
                foot=-.72, side=1, b=0., breeze=0., pace=0., weight=0., blade=1.)


def render(f, rgb):
    v,c = f.state,f.colour
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        v.update(chirps=[], b=0., kick=8., snap=8., step=0, note=8., foot=-.72, side=1)
    v["b"] += dt
    b = v["b"]
    pane, act = int(b/8)%4, int(b/32)%4
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["note"] = 0. if h.note else v["note"]+dt
    # A heavy verse earns the same footfalls as the chorus.
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-dt/1.75))
    live = .18+.82*min(1.,f.energy*3.4)
    drive = max(s.drive, min(1.,v["weight"]*1.22), .9*s.storm)
    tear = s.since < 9
    direction = -1 if (pane<2) ^ (act==2) else 1
    v["pace"] += dt*(.14+.39*drive)
    v["breeze"] += dt*(.77+.85*e.air)
    if e.kick:
        v["step"] += 1
        # Pad, hesitate, take two quick steps, and double back.
        v["foot"] = direction*(-.8,-.48,-.48,-.16,.16,.48,.8,.16)[v["step"]%8]
    if e.snap:
        v["blade"] *= -1
    if h.note:
        v["side"] = -v["side"]
        launch = v["foot"] if drive>.46 else v["side"]*(.17+.52*h.pitch)
        v["chirps"] = v["chirps"][-2:] + [[launch, .0, h.pitch, v["side"]]]
    # Dip under the foot. On either side of the shadow the cedar flexes up.
    fx, fz = v["fx"], v["fz"]
    depth = (1-fz)*.5
    knuckle = abs(fx - v["foot"] + .36*depth)
    impact = np.hypot(knuckle, depth*1.4)
    ring = abs(impact - 1.66*v["kick"])
    board = (v["seam"] < .144) & (knuckle > .11+.14*e.thump)
    pool = (knuckle < .36+.58*e.rumble) & (depth < .17+.54*drive)
    flex = (ring < .265) & board
    floor = c["cedar"]*((board & pool)*(.65 + .3*v["grain"]+.43*drive))[:,None]
    floor += c["edge"]*(flex*(.38+.49*drive))[:,None]
    # Sub pressure shows as a spreading band underneath the side screens.
    side = (abs(fx)>.82) & (abs(depth-.59) < .055+.19*e.rumble)
    floor += c["shadow"]*(side*(.48+.67*drive))[:,None]
    if tear:
        song = (v["seam"]<.129) & (abs(fz)>.78 if b>3 else True)
        answer = .58+.26*np.cos(fx*8-4*b+fz)
        floor += c["song"]*(song*answer*min(1.,(9-b)/4))[:,None]
    rgb[v["floor"]] += floor
    # The front screen has a sharp shadow and a lit folded edge. The second
    # screen shows through the moving opening, further into the room.
    x,y,z = v["x"], v["y"], v["z"]
    back = z<-.77
    face = z>.77
    tilt = .46*np.sin(.64*v["pace"]) + .19*direction
    centre = .95*np.sin(v["pace"]) + direction*.32*e.thump
    cross = x + tilt*y - centre
    span = .54+.35*e.rumble+.20*drive
    line = y - .54*x*direction
    slit = .22+.16*e.rumble
    light = (abs(cross)<span) & (abs(cross) > slit)
    # Keep one long strip of paper within sight between the moving shutters.
    post = v["post"]
    edge = np.where(centre>0,x,-x)
    pole = post & (edge>0) & (abs(line+.23) < .54+.36*drive)
    light = (light | pole) & face
    veil = back & (abs(x-.44*y+.55*centre)<.32) & (y>.05-.24*drive)
    linen = c["shadow"]*(veil*(.52+.35*drive))[:,None]
    seam = abs(abs(cross)-slit)<.066
    # Once cut, the two pieces slip sideways and fall at different speeds.
    if tear:
        slash = y - (.56 if s.drops%2 else -.56)*x
        cut = .24 + .23*min(1.,b/3)
        fall = max(0., b-.72)
        first = (slash < -cut) & (y > -1.18-.27*fall) & (slash < -cut-.16*fall**2)
        second = (slash > cut-.066*fall**2) & (y < 1.1-.066*fall**2)
        light = face & (first | second)
        seam = (abs(slash+cut+.16*fall**2+.04)<.055) | (abs(slash-cut+.066*fall**2-.04)<.055)
        if b>3.5:
            torn = (y + .88*b + .31*x + .23*np.sin(4*b+x*2)) % 1.55
            light |= (torn < .55) & (post | (face & (x>0)))
            seam |= (torn < .115) & post
    elif s.drops and act%2==1:
        # Loose strips in the draught, displaced in opposite directions.
        sheet = (line + .63*v["breeze"] + .32*np.sin(2*x+v["breeze"])) % 1.62
        light = (light & ~post) | (post & face & (sheet<.80))
        seam = (sheet<.12) & post
    linen += c["paper"]*(light*(.64+.29*drive+.15*h.shine))[:,None]
    linen += c["edge"]*((seam & face)*(.52+.27*h.level))[:,None]
    # The clap draws a fast diagonal glint. Its cut takes a bite out of the paper.
    slash = y + .76*v["blade"]*x + .52*(1-z) - 1.21 + 2.4*v["snap"]
    cut = (abs(slash)<.32) & ~back
    linen[cut] = 0.
    linen += c["steel"]*(((abs(slash-.20)<.10) & ~back)*(.38+.49*drive))[:,None]
    if tear and b < 2:
        # Keep the cut black even as a blade catches the light.
        linen[face & (abs(y-(.56 if s.drops%2 else -.56)*x)<cut-.025)] = 0.
    # The bass moves a bar of deep plum through the roof beams.
    beams = (~post & ~face & ~back) & (abs(z-.55+.96*e.rumble)<.28)
    linen += c["shadow"]*(beams*(.24+.62*drive))[:,None]
    rgb[v["screen"]] += linen
    dim = min(1., .17+max(0.,s.togo)/10)
    rgb *= live*s.light*(1.08 if tear else dim*(.61+.31*drive))
    # The voice is the only lime light until the floor gives the intruder away.
    # Each syllable opens a pair of arcs. The higher note climbs further.
    u = v["u"]
    sound = np.zeros_like(u)
    for hit in v["chirps"]:
        start, age, pitch, hand = hit
        front = (1.1+pitch*1.55)*(1-np.exp(-age*1.52))
        lag = abs(u-start) - front
        bias = np.where((u-start)*hand>0,1.,.63)
        pulse = np.clip((.21+.11*pitch-abs(lag))*13,0,1)
        after = (abs(lag+.38)<.064)*.55
        np.maximum(sound,(pulse+after)*bias*min(1.,max(0.,1.48-age)),out=sound)
        hit[1] += dt
    v["chirps"] = [hit for hit in v["chirps"] if hit[1]<1.48]
    song = sound*live*s.hero_light*(.65+.35*dim)
    lip = v["lip"]
    if tear and b < 2:
        song[abs(u)>1] = 0.
    rgb[lip] = rgb[lip]*(1-song[:,None]) + c["song"]*song[:,None]
