"""A kendama in the last carriage out of Akiruno. A persimmon ball pops
between three cedar cups, missing the spike and swinging under on a thread.
The valley slips past, cut by bridge girders. On the drop a high throw hangs
over the point, lands perfectly and lights the tunnel. The return flips over to the opposite cup."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Akiruno", "artist": "Logistics", "bpm": 174.0, "seconds": 292}
SWATCHES = {"fruit": "#ff3002", "cedar": "#e28229", "string": "#fff2ca",
            "leaf": "#25da49", "river": "#00baa6", "lamp": "#ffcd46"}
KNOBS = {"toss": Knob(1,.55,1.28), "train": Knob(1,.25,2)}
PADS = {"spike": Pad("fire","fruit"), "bridge": Pad("hold","leaf")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    face = (cube.posts | cube.corners | (abs(x)<abs(z))) & (z>0)
    i = np.flatnonzero(face)
    # Unroll the window from the centre of the sill to the centre of the lintel.
    u = np.where(cube.posts | cube.corners, np.sign(x)*(1+.5*y),
                 np.where(y<0,.5*x,np.sign(x)*(2-.5*abs(x))))
    thread = ((z> .98) & ((abs(x)>.98) | (abs(y)>.98))) | cube.diagonals
    side = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    back = np.flatnonzero(~face & (cube.posts | cube.corners | (abs(x)<abs(z))))
    return dict(score=Score(),hero=Hero("lead",330,1540), face=i,u=u[i], thread=thread[i],
                spine=abs(y[i])>.985,side=side,depth=z[side], high=y[side]>0, right=x[side]>0,
                back=back, rim=u[back], diag=cube.diagonals[back],
                clock=0.,miles=0.,hit=8.,kick=8.,snap=8.,trick=99.,drop=0,start=0,
                pos=-.78,src=-.78,dest=-.78,cup=0,flight=2.,height=.48,hand=-1)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,1540),hit=8.,kick=8.,snap=8.,trick=99.,drop=0,
                 start=0,pos=-.78,src=-.78,dest=-.78,cup=0,flight=2.,hand=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["hit"] = 0. if h.note else v["hit"]+b
    v["trick"] += b
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    if s.drop or f.pad["spike"].pressed:
        v.update(trick=0.,hand=1 if v["drop"]%2==0 else -1,flight=2.)
    n = e.beats-v["start"]
    act = n//32%4
    flip = n//8%2
    a,t = v["trick"],v["clock"]
    lamps = min(1.,max(0.,(12-a)/3))
    go = max(s.drive,lamps)
    v["miles"] += b*(.098+.39*go+.32*e.rumble*go)*f.knob["train"]
    m = v["miles"]
    # View out the windows. Near pillars overtake the far bank. The kick
    # drives the bridge into the foreground, the snare opens the carriage roof.
    i,z,high = v["side"],v["depth"],v["high"]
    offset = v["right"]*.4*flip
    bridge = f.pad["bridge"].held or (n//16%2==1)
    near = (z*(1.7 if bridge else 1)-m+offset)%1
    col = "lamp" if lamps or bridge else "leaf"
    paint(rgb,i,c[col],(near<.105+.075*go)*(.32+.33*go+.32*lamps))
    river = (z*.67-.52*m+offset)%1
    paint(rgb,i,c["river"],(~high)*(river<.20+.12*e.rumble)*(.32+.36*go))
    k,r = v["kick"],v["snap"]
    if k<1:
        paint(rgb,i,c["leaf"],(~high)*(abs(z+1.05-2.65*k)<.49)*go*(1-.5*k))
    if r<1:
        paint(rgb,i,c["string"],high*(abs(z-.91+2.3*r)<.34)*go*(1-r))
    # Tunnel lamps are paired in the distance and close up behind the train.
    j,w = v["back"],v["rim"]
    poles = abs(((w*(1.5+.5*(act==2))+m*.41)%1)-.5)
    paint(rgb,j,c["lamp"],(poles<.057+.045*lamps)*(.16+.15*go+.48*lamps))
    paint(rgb,j,c["leaf"],v["diag"]*(w*(1-2*flip)>0)*(.24+.42*e.rumble)*go)
    # The three seats on the handle. Each pitched attack flicks the ball
    # upward. A new throw can start in midair, from the current position.
    i,u = v["face"],v["u"]
    rock = .11*np.sin(t*1.55)+.085*e.thump*(-1 if flip else 1)
    arm = .67+.15*e.rumble
    if a<4:
        hand = v["hand"]
        p = min(1.,a/2.25)
        lift = (1-(2*p-1)**2)**.72
        pos = hand*(.63+1.26*lift)
        if v["drop"]>=2:
            pos = hand*(.63+2.74*p*p*(3-2*p))
            if abs(pos)>2:
                pos -= 4*hand
        v.update(pos=pos,dest=pos,flight=2.)
        rock = 0.
        arm = .63
    else:
        if (h.note and v["flight"]>.28) or (v["flight"]>1.1 and (e.snap or e.kick)):
            v["cup"] += 1
            order = (-1,0,1,0) if act in (0,3) else (-1,1,-1,0,1,0)
            seat = order[v["cup"]%len(order)]*(1-2*flip)
            v.update(src=v["pos"],dest=seat*arm,flight=0.,height=.27+.51*h.pitch)
        v["flight"] += b*(.76+.6*go)
        p = min(1.,v["flight"])
        dest = v["dest"]
        bend = (1 if dest>0 or (dest==0 and v["src"]>0) else -1)
        pos = v["src"]*(1-p)+dest*p+rock*p+bend*4*p*(1-p)*v["height"]*f.knob["toss"]
        v["pos"] = pos
    gap = abs(u-rock)
    wood = (gap<arm)*((gap<.097) | ((gap>.20) & v['spine']))
    cup = (abs(gap-arm)<.045+.038*e.thump) | (gap<.06)
    paint(rgb,i,c["cedar"],wood*(.27+.31*e.rumble+.2*go))
    paint(rgb,i,c["lamp"],cup*(.53+.42*e.thump))
    tension = (u-rock)*(u-pos)<0
    paint(rgb,i,c["string"],v["thread"]*tension*.52)
    # The sharp clack across the top and the low answering knock in the handle.
    if r<.86:
        cut = abs(2-abs(u)-r*.96)
        paint(rgb,i,c["lamp"],(cut<.155)*(.29+.63*go)*(1-r))
    if k<.88:
        paint(rgb,i,c["leaf"],(abs(gap-.12-.93*k)<.145)*go*(1-k))
    if lamps:
        paint(rgb,i,c["lamp"],(abs(gap-1.48)<.116)*(.51+.31*e.thump)*lamps)
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))
    # Gloss, black socket and a glint on each note. Wipe the background
    # under the entire ball so that the socket stays black over the spike.
    hit = max(h.level,np.exp(-v["hit"]/.4))
    dist = (u-pos+2)%4-2
    radius = .147+.046*hit+.065*lamps
    ball = abs(dist)<radius
    rgb[i[abs(dist)<radius+.063]] = 0.
    rel = dist*(1 if pos>=0 else -1)
    socket = (rel<-.055) & (rel>-.145) & (a<3.2)
    paint(rgb,i,c["fruit"],ball*(~socket)*(.86+.33*hit)*s.hero_light)
    paint(rgb,i,c["string"],(abs(rel-radius*.53)<.027+.025*hit)*(.41+.6*hit)*s.hero_light)
    rgb *= min(1.,.22+3*f.energy)
