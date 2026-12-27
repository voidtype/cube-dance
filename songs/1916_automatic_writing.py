"""Automatic writing. A wooden pointer traces cursive on the tabletop.
Each high note doubles back into a loop, leaving a stroke in wet blue ink.
The words join up as the pressure builds. On the drop the pointer leaps off
the table and writes in great overhand strokes up the front and over the roof.
The next writer is left-handed and the last one writes with both hands."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Automatic", "artist": "Wilkinson", "bpm": 174.0, "seconds": 294}
SWATCHES = {"ink": "#0954eb", "wet": "#46caff", "paper": "#cafaff",
            "wood": "#e5590c", "nib": "#ff3503"}
KNOBS = {"slant": Knob(1, -1.4, 1.8), "drying": Knob(1, .55, 2)}
PADS = {"flourish": Pad("fire", "nib"), "mirror": Pad("toggle", "wet")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the arch, in edge lengths. The two edges of the truss
    # are the baseline and the cap height of the script.
    arch = np.flatnonzero((cube.posts | (cube.rails & (np.abs(x)<np.abs(z)) & (y>0))
                           | (cube.corners & (y>0))) & (z>.7))
    a,b = x[arch],y[arch]
    rail = b > np.abs(a)
    u = np.where(rail,1.5+.5*a,np.where(a<0,.5+.5*b,2.5-.5*b))
    lane = np.where(rail,b,np.abs(a))>.89
    table = np.flatnonzero(((cube.rails & (np.abs(x)<np.abs(z))) | cube.corners) & (y<0) & (z>.7))
    sides = np.flatnonzero(cube.rails & (np.abs(z)<np.abs(x)))
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(), lead=Hero("lead",575,1010), arch=arch, u=u,
                lane=lane.astype(np.float32)*2-1, table=table, q=.5+.5*x[table],
                row=(y[table]<-.89).astype(np.float32)*2-1, sides=sides,
                depth=(1-z[sides])*.5, top=y[sides]>0, left=x[sides]<0,
                rear=rear, up=.5+.5*y[rear], right=x[rear]>0,
                cross=cube.diagonals[arch], ink=np.zeros(cube.n,np.float32),
                kick=9., snap=9., curl=9., lean=.5, notes=0, start=0, drop=0,
                pen=0., time=0., y=.15, jump=0., flourish=0., turn=1)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["ink"].fill(0)
        v.update(lead=Hero("lead",575,1010), kick=9., snap=9., curl=9., notes=0,
                 lean=.5, start=0, drop=0, pen=0., time=0., jump=0., y=.15, turn=1)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops, pen=0., jump=0., flourish=0., turn=1)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span)
        v["ink"] *= .08
    n = e.beats-v["start"]
    v["time"] += dt
    t = v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["turn"] *= -1
    k,j = v["kick"],v["snap"]
    v["curl"] += dt
    if h.note or (h.on and abs(h.pitch-v["lean"])>.2 and v["curl"]>.32) or f.pad["flourish"].pressed:
        v.update(curl=0., lean=h.pitch, notes=v["notes"]+1)
        v["jump"] += .23+.28*h.pitch
    fresh = np.exp(-v["curl"]/.42)
    splash = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,splash)
    v["flourish"] = 3. if f.pad["flourish"].pressed else max(0.,v["flourish"]-dt)
    flying = (s.drops and s.calm<4) or v["flourish"]>0
    lift = np.clip(1-s.togo/24,0,1)
    lefty = (v["drop"]==2) ^ bool(n//16%2)
    both = f.pad["mirror"].active or (flying and (v["drop"]>=3 or n//8%4==3))
    v["y"] += (e.rumble-v["y"])*(1-np.exp(-dt/.22))
    low = min(1.,v["y"])
    hop = v["jump"]*(1-np.exp(-dt/.19))
    v["jump"] -= hop
    # One rounded downstroke followed by a shorter upstroke. The sideways
    # motion is a quarter turn out of phase, so each note closes a loop.
    v["pen"] += dt*(.15+.31*go+.29*lift+.48*splash)+hop
    phase = v["pen"]
    phi = 6.283*(phase+.35*v["lean"])
    curl = .13+.11*v["lean"]+.14*fresh
    back = curl*np.sin(phi)
    slant = f.knob["slant"]
    ink = v["ink"]
    ink *= np.exp(-dt*f.knob["drying"]/(.49+.53*lift+.13*splash))
    u,i = v["u"],v["arch"]
    q,b = v["q"],v["table"]
    tips = []

    def write(ids,along,row,at,r,weight):
        # Store ink on the actual rods the tip has touched. A thin upstroke
        # swaps rods at the turn, the downstroke presses on both.
        gap = np.abs(along-at+.083*slant*row)
        width = r*(1+.69*row*np.cos(phi))
        wet = np.clip((width-gap)*30,0,1)*weight
        ink[ids] = np.maximum(ink[ids],wet)
        tips.append((ids,gap,weight,r))

    pos = .5+.365*np.sin(phase*1.43)+.36*back
    contact = 1 if flying or lift>.4 or v["curl"]<1 else .48
    write(b,q,v["row"],pos,.099+.045*low,(.59 if flying else 1.)*contact)
    if flying:
        # Bound off one foot, over the lintel and back down. In the next
        # phrase the scrawl folds in half and meets at the centre.
        a = 3-abs(phase%6-3)
        if v["drop"]>=3:
            a = 1.5-1.38*np.sin(phase*1.74)
        if s.scene%3==1:
            a = 1.5+1.25*np.sin(phase*1.63)
        a = np.clip(a+back,.12,2.88)
        at = 3-a if lefty else a
        write(i,u,v["lane"],at,.17+.077*low,1.)
        if both or (splash and v["drop"]==2):
            write(i,u,-v["lane"],3-at,.149+.064*low,max(.78,splash))
    else:
        # Little ascending loops in the margin foreshadow the jump.
        a = .19+.21*np.sin(.94*t)+.31*low+.28*fresh
        write(i,u,v["lane"],a if n//8%2 else 3-a,.14+.055*low,.72)
    paint(rgb,np.arange(len(ink)),c["ink"],np.maximum(0.,ink-.14)*(.62+.35*go))
    # Kick underlines the word in one broad, tapering stroke and folds
    # the line up the margins. Bass pools rise to meet the next stroke.
    foot = np.minimum(u,3-u)
    if k < 1.34:
        underline = np.abs((q if v["turn"]>0 else 1-q)-min(1.,1.45*k))<.26
        paint(rgb,b,c["wet"],underline*(.34+.51*go)*max(0.,1-1.01*k))
        flick = np.clip((.17-np.abs(foot-.93*k-.062*v["lane"]))*18,0,1)
        paint(rgb,i,c["wet"],flick*(.14+.68*go)*max(0.,1.25-k))
    level = .065+(.095+.28*go)*low
    pool = np.clip((level-foot+.11*v["lane"]*slant)*18,0,1)
    paint(rgb,i,c["ink"],pool*(.35+.57*low))
    paint(rgb,i,c["wet"],(np.abs(foot-level)<.047)*low*go)
    # Each snare crosses out the last letter, then the stroke overshoots
    # along a roof rail. The hats leave flecks on the opposite rail.
    d,side = v["depth"],v["sides"]
    if j<1.15:
        slash = u-1.5-v["turn"]*(1.75*j-.7)-.11*v["lane"]*slant
        paint(rgb,i,c["wet"],(np.abs(slash)<.193)*(.26+.69*go)*max(0.,1.12-j))
        paint(rgb,i,c["wood"],v["cross"]*e.crack*go)
        paint(rgb,side,c["wet"],(np.abs(d-j)<.14)*v["top"]*(.24+.62*go)*max(0.,1.1-j))
    ribbon = np.abs(d-.62*low-.12*np.sin(t*1.7))<.125
    paint(rgb,side,c["ink"],ribbon*(~v["top"])*(.38+.61*go))
    flecks = np.cos(d*33-2*t)>.82
    paint(rgb,side,c["wet"],flecks*(v["left"]==(v["turn"]>0))*min(.73,e.air)*go)
    if flying:
        # The rear sheet is carbon paper, with a small delay in the copy.
        offset = .48+.39*np.sin(phase*1.52-.63)
        ghost = np.where(v["right"],offset,1-offset)
        paint(rgb,v["rear"],c["ink"],(np.abs(v["up"]-ghost)<.104)*go*.54)
    if splash:
        high = np.clip(s.since*.66,0,1)
        paint(rgb,i,c["wet"],(foot<high+.25)*(foot>high-.28)*(v["lane"]>0)*splash*.69)
        paint(rgb,side,c["ink"],(d<.43)*v["top"]*splash*.87)
    rgb *= s.light*(1-.73*lift**2)*(1-.23*h.shine)
    for ids,gap,weight,r in tips:
        tip = gap<r*.76
        rgb[ids[(gap>=r*.76) & (gap<r*1.12)]] *= .085
        rgb[ids[tip]] = c["nib" if flying else "wood"]*(.77+.29*fresh)*weight*s.hero_light
        paint(rgb,ids,c["paper"],(gap<r*.27)*(.21+.55*fresh+.22*h.level)*weight*s.hero_light)
    rgb *= min(1.,.23+3*f.energy)
