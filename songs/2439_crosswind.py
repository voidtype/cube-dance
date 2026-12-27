"""The Way You Move. A peach and burgundy windsock slouches off one front
post. Its mouth sways on the beat, its middle a little later, its tail last.
Horn hits turn the rim and send a pleat out to the tip. In the chorus the
wind walks off with the whole thing. On its return a second sock dances
opposite, and their tails trade places over the runway."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Way You Move (feat. Sleepy Brown) - Radio Mix",
        "artist": "Outkast, Sleepy Brown", "bpm": 126.0, "seconds": 233}
SWATCHES = {"peach":"#ff8954", "wine":"#bc0036", "silk":"#ffe2bd", "strip":"#6349fa"}
KNOBS = {"sway": Knob(1.,.1,1.75), "length": Knob(1.,.66,1.35)}
PADS = {"gust": Pad("fire","silk"), "duet": Pad("toggle","wine")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(z>.76)
    # Distance round the front in edge lengths. North-west is zero,
    # the first unit goes along the top. Keep all three seams separate.
    scale = np.maximum(abs(x[front]),abs(y[front]))
    a, b = x[front]/scale, y[front]/scale
    edge = np.where(abs(a)>abs(b),np.where(a>0,3-b,7+b),np.where(b>0,1+a,5-a))*.5
    seam = (scale-.915)*6
    runs = np.flatnonzero(cube.rails & (abs(z)<.76))
    return dict(hero=Hero("stab",330,1130),score=Score(),front=front, edge=edge,
                seam=seam, lace=cube.diagonals[front], runs=runs, line=z[runs],
                top=y[runs]>0, left=x[runs]<0, t=0., kick=9.,snap=9., horn=9.,
                puff=99., low=0., start=0, breeze=0., travel=0., pull=0.,
                lag=0., gusts=[], pitch=.5, step=0, hinge=0.)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",330,1130), t=0., kick=9., snap=9., horn=9.,
                 puff=99., low=0.,start=0,breeze=0.,travel=0.,pull=0.,
                 lag=0.,gusts=[],pitch=.5,step=0,hinge=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,t=0.,travel=0.,gusts=[],pull=0.)
    v["puff"] = 0. if s.drop or f.pad["gust"].pressed else v["puff"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["horn"] += b
    v["t"] += b
    t,k,snap = v["t"],v["kick"],v["snap"]
    n = e.beats-v["start"]
    takeoff = min(1.,max(0.,(10-v["puff"])*.5))
    dancing = max(takeoff, min(1.,max(0.,(s.storm-.55)*2.3)) if s.drops else 0.)
    go = max(takeoff,s.drive)
    launch = max(0.,1-v["puff"]/1.6)
    direction = -1 if s.drops%2==0 else 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    if h.note or v["puff"]==0:
        v.update(horn=0.,pitch=h.pitch,step=v["step"]+1)
        v["pull"] += .19+.25*h.pitch
        v["gusts"] = v["gusts"][-2:]+[0.]
    burst = max(.7*h.level,np.exp(-v["horn"]/.38))
    # A rim steps forward, then the belated hip and the even later tail
    # catch up with it. An empty sleeve hangs towards the floor.
    shift = v["pull"]*(1-np.exp(-b/.19))
    v["pull"] -= shift
    v["travel"] += (shift+b*(.18+.16*low+.22*takeoff))*dancing
    v["breeze"] += b*(.49+.47*go+.27*dancing)
    v["lag"] += (burst-v["lag"])*(1-np.exp(-b/.42))
    angle = np.pi*(v["breeze"]-.17)
    sway = (.14+.13*go)*f.knob["sway"]
    target = [0.,1.,.5,-.42][s.scene%4] if dancing<.55 else 0.
    v["hinge"] += (target-v["hinge"])*(1-np.exp(-b/1.2))
    mouth = v["hinge"]+direction*v["travel"]+sway*np.sin(angle)
    mouth += (.08+.16*go)*np.sin(angle*.5)+.15*(burst-v["lag"])
    hem = min(2.72,(.84+.37*go+.46*low+.24*v["lag"]+.54*takeoff)*f.knob["length"])
    duet = f.pad["duet"].active or (s.drops>=2 and dancing>.56 and n//16%2==0)
    if duet:
        hem *= .7
    # Strip lights pick out the tiny airfield. Kick sends a pair of landing
    # lights down the runway, clap throws a crosswind up the far end.
    z, high = v["line"], v["top"]
    runner = abs(z+.76-min(1.7,k*2.72))
    lane = np.cos(13*z+.8*(n%2)+.86*v["left"])>.46
    wind = np.cos(8*z-3*angle+3*v["left"])>.46
    lamps = (~high)*lane*(.28+.55*low+.16*go)
    lamps += high*wind*(.15+.66*max(0.,1-snap)+.18*e.air)
    field = c["strip"]*lamps[:,None]
    field += c["peach"]*(lane*launch)[:,None]
    field += c["silk"]*((~high)*(runner<.23)*go*max(0.,1-k))[:,None]
    field += c["peach"]*(high*(abs(z-.66+snap*2.76)<.31)*go*max(0.,1-snap))[:,None]
    build = .2+.8*min(1.,max(0.,s.togo/8))
    rgb[v["runs"]] = field*(.4+.6*go)*s.light*build
    u, seam = v["edge"],v["seam"]
    # Two feet walking just ahead of the wind. A clap swaps the raised
    # heel, a kick plants the other and stretches its violet shadow.
    mark = mouth+direction*(.46+.18*np.sin(angle))
    shoe = abs((u-mark+2)%4-2)
    heel = abs((u-mark-direction*(.41+.19*np.sin(angle))+2)%4-2)
    step = np.exp(-k/.39)
    lift = np.exp(-snap/.32)
    track = c["strip"]*((shoe<.09+.19*step)*(.5+.44*step)+(heel<.064+.15*lift)*(.36+.52*lift))[:,None]
    track *= s.light*build*(.39+.61*go)
    for j in range(1+int(duet)):
        origin = mouth if not j else mouth+2+.24*np.sin(.5*angle)
        along = ((origin-u)*direction+.16)%4-.16
        # A travelling bend across the three cords skews the bands like
        # bias-cut fabric. Pull the end into two thin flapping ribbons.
        p = along/hem
        wag = np.sin(angle-3*p)+.38*np.sin(2*angle-5*p)
        bend = p*(.16*wag*f.knob["sway"]+.105*seam)
        dist = p+bend
        panel = (dist>0)&(dist<1)
        tail = (dist>=1)&(dist<1.14+.066*wag)&(seam*wag>-.09)
        stripe = dist*(5 if n//8%2 else 4)+.18*v["lag"]
        stitch = (stripe%1)<(.87-.14*np.clip(dist,0,1))
        warm = (stripe.astype(int)%2==j)
        flutter = np.clip(.76+.18*wag+.19*low-.19*dist,.31,1.)
        shade = (.81+.21*go+.35*takeoff+.22*launch)*flutter*build*max(s.light,.94*launch)
        body = panel*stitch*shade
        cloth = c["wine"]*(body*(~warm)*1.14)[:,None]+c["peach"]*(body*warm)[:,None]
        cloth += c["peach"]*(tail*(.42+.49*lift)*build*s.light)[:,None]
        # Horn pleats travel through each stripe from the rim to the tail.
        pleat = np.zeros_like(u)
        for age in v["gusts"]:
            pleat = np.maximum(pleat,np.clip((.065-abs(dist-age*1.15))*53,0,1))
        rim = abs(along)<.071+.073*burst+.13*launch
        glint = np.maximum(rim*(.67+.42*burst), pleat*panel*(.52+.34*dancing))
        cloth += c["silk"]*(glint*(.51+.49*build)*s.hero_light)[:,None]
        # On the downbeat the wind catches the seams in succession,
        # pulling a luminous thread tight from mouth to tail.
        thread = abs(dist-.86*(1-launch)-.12*seam)<.26
        cloth += c["silk"]*(panel*thread*launch*.91)[:,None]
        track = np.maximum(track,cloth)
    # Clap catches the cross-lacing of the corner ahead of the rim.
    catch = v["lace"] & (abs((u-round(mark)+2)%4-2)<.28)
    track += c["peach"]*(catch*lift*go*s.light*build)[:,None]
    rgb[v["front"]] = track
    v["gusts"] = [a+b for a in v["gusts"] if a+b<1.]
    rgb *= min(1.,.17+3*f.energy)
