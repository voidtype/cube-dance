"""Strictly Social admits members only. A stab stamps a pink X into the
doorframe and a coded band slides down that wrist. The queue shuffles on
kicks, the snare draws a bolt and bass stretches the ropes. At the drop
the black light comes on and every hand shows its secret lime print.
The two queues trade wrists, then the scanner runs back up from the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strictly Social (Nu:Tone remix)", "artist": "Roni Size", "bpm": 180.6, "seconds": 244}
SWATCHES = {"velvet":"#c0044b", "ink":"#ff0068", "uv":"#3722ff",
            "secret":"#a1ff0b", "lamp":"#ebffc1"}
KNOBS = {"cuff": Knob(1.,.55,1.55), "queue": Knob(1.,.4,2.)}
PADS = {"admit": Pad("fire","ink"), "UV": Pad("hold","secret")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A single U from the left back rail through the two doorposts.
    across = np.abs(x)<np.abs(z)
    u = np.where(across,x,np.sign(x)*(2-z))
    def rail(top):
        j = np.flatnonzero(cube.rails & ((y>0)==top) & (~across | (z>0)))
        return j, u[j], np.abs(u[j])
    j = np.flatnonzero(cube.posts)
    p = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",355,1475), floor=rail(False), bolt=rail(True),
                wrists=(j, y[j], x[j]>0, z[j]>0), marks=(p,x[p]>0,y[p]>0,z[p]>0,cube.diagonals[p]),
                roll=0., goal=0., kick=9., snap=9., note=9., number=0, clock=0.,
                start=0, right=True, latch=False, tickets=[], bass=0.)


def ink(rgb,j,w,col):
    use = np.flatnonzero(w>.005)
    rgb[j[use]] += w[use,None]*col


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",355,1475), tickets=[], note=9., kick=9., snap=9.,
                 start=0, clock=0., roll=0., goal=0., number=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, roll=0., goal=0., tickets=[])
    n = e.beats-v["start"]
    block = n//8
    turn = (block//2)%2
    scene = (s.scene+s.drops)%4
    show = max(0.,min(1.,(11-s.since)/3))
    uv = max(show, float(f.pad["UV"].held), .9*s.storm if s.drops and s.calm<3 else 0.)
    go = max(show, s.drive)
    v["clock"] += b
    v["note"] += b
    v["snap"] += b
    v["kick"] += b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.17))
    low = v["bass"]
    if e.kick or s.drop:
        v["goal"] += (.5 if block%2 else 1.)*f.knob["queue"]
        v["kick"] = 0.
    if e.snap:
        v["latch"] = not v["latch"]
        v["snap"] = 0.
    v["roll"] += (v["goal"]-v["roll"])*(1-np.exp(-b/.17))
    if h.note or f.pad["admit"].pressed or s.drop:
        v["number"] += 1
        v["note"] = 0.
        v["right"] = not v["right"]
        v["tickets"] = v["tickets"][-3:] + [[0.,v["right"],h.pitch,v["number"]%3]]
    flip = (scene==2) ^ bool(turn)
    t, k, snap = v["clock"], v["kick"], v["snap"]
    fresh = max(np.exp(-v["note"]/.6), h.level*.70)

    # The queue closes by one place on a kick. At the entrance it forks.
    j, u, d = v["floor"]
    spacing = (1.55,2.25,1.9,1.33)[scene]
    q = d if not turn else u
    feet = (q*spacing+v["roll"]+.11*np.sin(t*.4))%1
    lane = .28+.72*go
    ink(rgb,j,(feet<.22+.08*low)*lane*(.52+.41*e.thump),c["ink"])
    if k<1.1:
        push = np.abs(d-(.18+2.25*k if turn else 2.36-2.2*k))
        ink(rgb,j,(push<.33)*lane*min(1.,(1.1-k)*3),c["secret"] if uv>.65 else c["uv"])
    # Solid velvet ropes bow out from the door. The two halves of the
    # deadbolt pull apart on each crack, then slide back into the lock.
    j, u, d = v["bolt"]
    pull = min(1.,snap*4)*np.exp(-max(0.,snap-.26)*2.7)
    shifted = u*(1 if v["latch"] else -1)
    rope = np.abs(d-(1.22+.81*low)) < .12+.24*low
    ink(rgb,j,rope*(.31+.65*go),c["velvet"])
    lock = np.abs((d if block%2 else shifted)-(.22+pull*1.12))
    ink(rgb,j,(lock<.24+.13*pull)*(.38+.48*go),c["uv"])
    ink(rgb,j,(lock<.10)*(.32+.65*pull),c["lamp"])
    if uv>.05:
        ink(rgb,j,(np.cos(u*13+t*2)>.4)*uv*(.44+.36*low),c["secret"])

    # One colour per wrist until a moving strip of UV exposes the latent
    # code. At opening time every band in the queue develops at once.
    j, y, right, front = v["wrists"]
    down = y if flip else -y
    scan = .63*np.sin(1.35*t)*np.where(right & (block%2==1),-1.,1.)
    line = np.abs(y-scan)
    code = (down*1.86 + right*.38 + v["roll"]*.22)%1
    veil = (line<.22+.21*low) | (show>.45)
    stamp = (code<.18+.11*low)
    back = np.where(front,1.,.07+.49*uv)
    ink(rgb,j,stamp*back*(.24+.41*go)*(1-uv*veil),c["velvet"])
    ink(rgb,j,(line<.115+.125*low)*back*(.27+.51*go),c["uv"])
    ink(rgb,j,stamp*veil*back*uv*.83,c["secret"])
    # The brackets around each punch mark. No lit X until stamped.
    p, east, top, near, cross = v["marks"]
    match = east==v["right"]
    door = top!=flip
    ink(rgb,p,near*(~cross)*(door | ((east==v["latch"]) & (snap<.7)))*(.3+.43*go+.2*e.crack),c["uv"])
    ink(rgb,p,(~door)*near*cross*(.045+.66*e.thump)*go,c["ink"])
    ink(rgb,p,cross*(near | (east==top))*uv*(.47+.4*show),c["secret"])
    build = .19+.81*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build

    # A freshly printed band has a solid face and one, two or three bars
    # torn out of its trailing edge. It travels with the note's pitch.
    power = s.hero_light*(.52+.48*build)
    for ticket in v["tickets"]:
        age, hand, pitch, serial = ticket
        ticket[0] += b
        pos = -.82+age*(.78+.49*pitch)
        delta = (down-pos)/f.knob["cuff"]
        mask = front & ((right==hand) | (show>.6))
        print_ = (delta<.26) & (delta>-.08)
        bars = (delta<-.14) & (delta>-.14-.105*(serial+1)) & ((delta+.14)%.105<.058)
        value = power*min(1.,max(0.,1.9-age*.78))
        # Cut the existing print away around a new stamp, including
        # the spaces between bars. Keep the leading edge white.
        rim = mask & (delta>-.22-.105*(serial+1)) & (delta<.33)
        rgb[j[rim]] *= 1-.97*value
        ink(rgb,j,(print_|bars)*mask*value,c["secret"] if uv>.68 else c["ink"])
        ink(rgb,j,(delta>.16)*print_*mask*value,c["lamp"])
    v["tickets"] = [a for a in v["tickets"] if a[0]<2.55]
    ink(rgb,p,match*near*door*cross*power*(.4+.85*fresh),c["lamp"] if uv>.5 else c["ink"])
    rgb *= min(1.,.15+f.energy*3.6)
