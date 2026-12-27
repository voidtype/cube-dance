"""A jade left glove keeps trying to fit its rose-grey reflection. Long and
short fingers, a separate cuff, the crooked thumb sticking back into the room.
Notes light the fingertips as the left turns, folds and flattens to a thread.
It comes through the mirror at the drop. All the fingertips touch at the crown,
then move in perfect agreement. The second meeting is under the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mirror Image", "artist": "Technimatic", "bpm": 175.0, "seconds": 342}
SWATCHES = {"left": "#00c88b", "right": "#ef759a", "lining": "#bc2b65",
            "pearl": "#fff0ef", "seam": "#7affdf"}
KNOBS = {"reach": Knob(1., .60, 1.38), "curl": Knob(1., .2, 1.65)}
PADS = {"match": Pad("fire","pearl"), "inside out": Pad("toggle","left")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T.astype(np.float32)
    side = cube.rails & (abs(z)<abs(x))
    # Two U-shaped tracks with common ends at the crown and the foot.
    u = np.where(cube.posts, 1-.5*y, np.where(y>0, abs(x)*.5, 2-abs(x)*.5))
    u = np.where(cube.corners, np.where(y>0,.5,1.5),u).astype(np.float32)
    radial = np.where(cube.posts,abs(x),abs(y))
    lane = ((radial>.92)*2+(abs(z)>.92)).astype(np.int32)
    hands = []
    for mask in (x<0,x>=0):
        i = np.flatnonzero(mask & ~side & (z>0))
        j = np.flatnonzero(mask & side)
        k = np.flatnonzero(mask & ~side & (z<0) & cube.edges)
        hands.append((i,u[i],lane[i],cube.diagonals[i],j,(1-z[j])*.5,y[j]>0,k,u[k]))
    return dict(hero=Hero("lead",396,987), score=Score(), hands=hands, t=0.,
                kick=9., slap=9., hit=9., low=.0, pick=0, pitch=.5, finger=0,
                spin=0., age=99., drop=0, start=0, knuckle=0, lengths=np.array([.17,.052,0.,.098],np.float32))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",396,987), kick=9., slap=9., hit=9., age=99.,
                 drop=0, start=0, low=0., spin=0., t=0., pick=0, knuckle=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(drop=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    if s.drop or f.pad["match"].pressed:
        v.update(age=0.,spin=0.)
    a = v["age"]
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["hit"] += b
    if e.snap:
        v["knuckle"] ^= 1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["hit"]>.32):
        v.update(hit=0., pick=1-v["pick"], pitch=h.pitch, finger=(v["finger"]+1)%4)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    bass = v["low"]
    v["t"] += b
    t = v["t"]
    n = e.beats-v["start"]
    phrase = n//8%4
    act = (n//32+v["drop"])%4
    second = v["drop"]>0 and v["drop"]%2==0
    lock = min(1.,max(0.,(10-a)/2))
    go = max(lock,s.drive)
    # During a break the left glove turns edge-on. Its reflection stays put.
    thin = max(0.,1-s.togo/12)
    if s.calm>5 and v["drop"] and not lock:
        thin = max(thin,.65*(.5-.5*np.cos(.28*s.calm)))
    v["spin"] += b*(.18+.19*go+.08*bass)
    w = v["spin"]
    glow = max(h.level,np.exp(-v["hit"]/.48))
    k,q = v["kick"],v["slap"]
    joined = lock>0 or (s.storm>.64 and phrase in (0,3))
    for hand,(i,u,lane,cross,j,depth,upper,r,echo) in enumerate(v["hands"]):
        colour = c["right"] if hand else c["left"]
        silk = c["lining"] if hand else c["seam"]
        # A turn rolls one glove about its wrist. The hand on the other side
        # is fixed in its own orientation until the pair come through.
        turn = (phrase>=2 if hand else phrase%2==0)
        if joined:
            turn = second if a<10 else phrase>=2
        if f.pad["inside out"].active:
            turn = not turn
        along = 2-u if turn else u
        back = 2-echo if turn else echo
        at = .81+.34*np.sin(w*.65) if hand else .86+.42*np.sin(w+.9)
        if act==2:
            at = .55+.64*(.5+.5*np.cos(1.6*w+hand*np.pi))
        if joined:
            at = .82+.39*np.sin(w*(1 if act!=3 else 1.85))
        if lock:
            # Fingertips touch, pull apart and touch again. The last time
            # the two wrists clear the bends and both hands slide down.
            at = .445+.73*np.sin(a*np.pi/(2 if second else 4))**2
        reach = (.86+.27*(bass-.5)*go)*f.knob["reach"]
        if lock:
            reach = max(reach, .99)
        if not hand:
            reach *= 1-.75*thin
        bend = (.048+.054*np.sin(w*1.4)+.029*e.crack)*f.knob["curl"]
        finger = (3-lane if (hand and not joined) else lane)
        offset = v["lengths"][finger] + bend*(finger==0)
        rel = along-at
        # Kick knocks the cuff back and leaves a second line behind it.
        wrist = .37*reach+.16*e.thump
        cuff = abs(rel-wrist)<.071
        piping = abs(rel-wrist-.12)<.027
        thumb = .07+.09*bass
        palm = (rel<.18*reach) & (rel>-.14*reach) & ~cross
        tip = rel+.49*reach-offset
        digits = (tip>=0) & (rel<=-.17*reach) & ~cross
        if thin>.26 and not hand:
            digits &= lane<3-2.4*thin
            palm &= lane<3-2.4*thin
        light = (.61+.29*go+.13*lock)*(1-thin if not hand else 1-.41*thin)
        rgb[i[palm | digits]] += colour*light
        rgb[i[cuff]] += colour*(.56+.43*e.thump)*light
        rgb[i[piping]] += silk*light
        if k<1.05:
            knock = abs(rel-.7+k*.69)<.11
            rgb[i[knock]] += silk*((.22+.63*go)*(1-.45*k))
        # Each snare flicks a thumb down a side rail. The crease at its
        # root and a paler reflected cuff travel on the same stroke.
        near = upper == ((at<1) != turn)
        on = (depth<thumb+.29*go+.18*lock) & near
        rgb[j[on]] += colour*(.38+.46*go)
        if q<1.08:
            hook = (abs(depth-.84*q)<.19) & (near | joined | (v["knuckle"]==hand))
            rgb[j[hook]] += silk*((.21+.76*go)*(1-.44*q))
            crease = (abs(rel+.45-.78*q)<.085) & ~cross
            rgb[i[crease]] += c["pearl"]*(.19+.46*go)
        mirror = abs(back-at-wrist)<.068+.059*go
        if go>.3:
            rgb[r[mirror]] += colour*(.22+.29*go)
        if lock:
            # Both sides of the glass are visible together for the crossing.
            rgb[r[abs(back-at)<.26]] += colour*.59*lock
            rgb[j[(~near) & (abs(depth-.55+.29*np.cos(a*1.6))<.21)]] += silk*.68*lock
            rgb[i[(abs(tip)<.034) & ~cross]] += c["pearl"]*.56*lock
        # Pitched attacks pick a fingertip, the next one answers across the glass.
        note = (v["pick"]==hand) or joined
        if note:
            shift = .28*(v["pitch"]-.5)
            end = abs(tip-shift)<.062+.097*glow
            select = end & ((finger==v["finger"]) | (abs(tip-shift)<.038))
            rgb[i[select]] = c["pearl"]*(.34+.72*glow)*(.98-thin*.92 if not hand else 1)
    rgb *= min(1.,.21+f.energy*3)*s.light*(1-.45*thin)
