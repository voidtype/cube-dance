"""You & Me, fighting over the duvet in our sleep. The clap rolls one of
us over, the hats steal it back a stitch at a time. Eliza's voice tugs the
piping into the air. Both pull and the quilt flies up, turns rose side out
and falls on one heap with two sets of toes. Then a double flip, then a twist."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "You & Me", "artist": "Disclosure, Eliza Doolittle", "bpm": 130.01, "seconds": 297}
SWATCHES = {"sky": "#049dff", "rose": "#ff2161", "peach": "#ff772b", "plum": "#9b14cb",
            "cold": "#c2faff"}
KNOBS = {"loft": Knob(1., .55, 1.45), "tug": Knob(1., .2, 1.5)}
PADS = {"toss": Pad("fire", "rose"), "cuddle": Pad("hold", "peach")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    side = np.sign(x)
    return dict(hero=Hero("voice", 275, 875), score=Score(), x=x, y=y, z=z, side=side,
                outer=(abs(x)>.91), front=z>.72,
                fabric=np.flatnonzero(cube.posts),
                seams=np.flatnonzero(cube.rails & (y>0) & (z>-.4)),
                bed=np.flatnonzero(cube.rails & (y<0) & (z>0)),
                ends=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                time=0., toss=90., turn=0, kick=9., roll=9., hand=1., pull=0., want=0.,
                voice=9., pitch=.5, singer=-1, low=0., meet=0., start=0, slot=-1)


def put(rgb, i, col, a):
    j = np.flatnonzero(a>.005)
    rgb[i[j]] += col*a[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",275,875), toss=90., turn=0, kick=9., roll=9., voice=9.,
                 pull=0., want=0., low=0., meet=0., time=0., start=0, slot=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["toss"] += dt
    v["voice"] += dt
    if s.drop or f.pad["toss"].pressed:
        v.update(toss=0., turn=v["turn"]+1, start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["turn"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    t, age, n = v["time"], v["toss"], e.beats-v["start"]
    turn = v["turn"]%3
    act = (s.scene+v["turn"])%4
    answer, fold = n//8%2, n//16%2
    flying = max(0., min(1., (10-age)/2))
    go = max(s.drive, flying)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.17))
    low = v["low"]
    # Roll right across the bed, then inch back in little skips on the high notes.
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["roll"] += dt
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    slot = int(phase*4)
    if e.snap:
        v["hand"] *= -1
        v.update(roll=0., want=v["hand"]*(.69+.31*go))
    elif slot != v["slot"] and slot and e.air>.09:
        v["want"] -= v["hand"]*min(.24,.65*e.air)
        v["want"] = max(-1.,min(1.,v["want"]))
    v["slot"] = slot
    v["want"] *= np.exp(-dt/2.2)
    v["pull"] += (v["want"]-v["pull"])*(1-np.exp(-dt/.15))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.20 and v["voice"]>.36):
        v.update(voice=0., pitch=h.pitch, singer=-v["singer"])
    sung = max(h.level,np.exp(-v["voice"]/.52))
    up = age < 4
    arc = np.sin(np.pi*age/4)**.85 if up else 0.
    if turn == 2 and age < 4:
        arc = abs(np.sin(np.pi*age/2))**.72
    together = age < 12 or f.pad["cuddle"].held or (act==3 and fold)
    v["meet"] += (float(together)-v["meet"])*(1-np.exp(-dt/(.44 if together else 1.6)))
    meet = v["meet"]
    pull = v["pull"]*f.knob["tug"]*(1-.84*meet)
    k, roll = v["kick"], v["roll"]
    # Kick throws two pairs of feet out from under the cover. Plump shapes either
    # side close up on the front rail, while the toes move out along the sides.
    i = v["bed"]
    x, z, side = v["x"][i], v["z"][i], v["side"][i]
    foot = .82-z
    middle = np.abs(x)-.39+.22*meet-.17*pull*side
    leg = np.abs(foot-.09-.51*min(1.,k*2.1))
    cold = (side*pull<-.25) & (z<.8)
    toes = (leg<.17)*(np.cos(foot*42) > -.48)*(z<.8)*max(0.,1.-k)
    for direction, name in ((-1,"peach"),(1,"plum")):
        hump = (np.abs(middle)<.20+.13*low+.06*e.thump)*(z>.8)
        a = (side==direction)*(.54+.46*go)
        put(rgb,i,c[name], a*(hump*(.63+.37*low)+toes*1.28))
    put(rgb,i,c["cold"],cold*(foot<.36)*(.3+.63*e.crack))
    # From the crowd the end of each foot sticks out beyond the heap.
    edge = np.abs(x)-(.70-.19*min(1.,k*2.3))
    socks = (z>.8)*(abs(edge)<.15)*(np.cos(edge*49)>.0)
    put(rgb,i,c["cold"], socks*(.32+.63*max(0.,1.-k))*((side*pull<-.19) | (meet>.6)))
    # Four cross-stitched panels. Bass puffs them up, the stolen side hangs low.
    i = v["fabric"]
    y, x, z, side = v["y"][i], v["x"][i], v["z"][i], v["side"][i]
    near = v["front"][i]
    wrinkle = .065*np.sin(1.12*t+3*x+z)+.045*v["outer"][i]
    tilt = -.36*pull*side
    if fold:
        tilt = np.where(near, tilt, -tilt)
    if act == 1:
        tilt += .14*np.sin(1.54*t+side*1.57)*go
    elif act == 2:
        tilt += .18*(1.-2*answer)*np.sign(z)*go
    elif act == 3:
        tilt += .15*np.cos(.78*t+side*z)*go
    who = side==v["singer"]
    lift = sung*(.12+.32*v["pitch"])*who
    toss = arc*(1.03+(.50*side*np.cos(np.pi*age/4) if turn==0 else .12*z))
    line = -.16+tilt+wrinkle+lift+.16*low+toss
    thick = (.30+.16*go+.16*low+.10*flying)*f.knob["loft"]
    d = y-line
    seam = np.cos(19*d+1.7*v["outer"][i]+.7*pull)
    patch = (abs(d)<thick)*(seam>-.77)*(.72+.28*seam)
    pink = age >= 1.6 and age < 16
    if turn==2 and age<4:
        pink = age>=.85 and age<2.85
    if age>=16:
        pink = bool(s.drops and go>.5 and (act==2 or (answer and fold)))
    face, back = (c["rose"],c["sky"]) if pink else (c["sky"],c["rose"])
    shade = np.where(near,1.,.18+.38*go)
    tuck = d < -thick+.14+.12*e.crack*(side==v["hand"])
    put(rgb,i,face,patch*shade*(~tuck)*(.65+.35*go))
    put(rgb,i,back,patch*shade*tuck)
    # Stitched hem curls over the roof during the toss. A clap pulls
    # one end, offbeat hats expose the little white stitches.
    j = v["seams"]
    u = np.where(v["front"][j],v["x"][j],1.66-v["z"][j])
    dist = abs(u*v["hand"]+.68-min(1.6,roll*2.5))
    hem = np.cos(14*u+4*pull+2*answer)
    air = min(1.,e.air*4)*max(0.,1-abs(phase-.53)*5)
    put(rgb,j,face,(dist<.30)*max(0.,1-roll)*(.48+.52*go))
    put(rgb,j,c["cold"],(hem>.55)*air*.72)
    put(rgb,j,back,(hem>-.62)*max(arc,.63*flying))
    j = v["ends"]
    under = v["y"][j]<0
    put(rgb,j,face, v["diag"][j]*np.where(under, max(0.,1-1.6*k)*go,arc))
    put(rgb,j,back,(~v["diag"][j])*(~under)*arc)
    rgb *= s.light*(.24+.76*max(0.,min(1.,s.togo/8)))*(1-.19*sung)
    # The cream piping jumps with each syllable and holds the long vowels.
    bound = np.minimum(.66,line+.78*thick-.09)
    put(rgb,i,c["cold"],near*who*(abs(y-bound)<.095+.095*sung)*(.5+.68*sung)*s.hero_light)
    put(rgb,i,back,near*(~who)*(abs(y-np.maximum(-.74,line-thick))<.075)*(.42+.57*sung)*s.hero_light)
    rgb *= min(1.,.17+3.5*f.energy)
