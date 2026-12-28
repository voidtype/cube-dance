"""A dented zinc bucket full of brick-red crabs. The drums shake them up
the walls in short scrabbling steps. Each squawk of the synth snaps a pale
claw at the highest climber and the heap slides back. Only a pair of pincers
and the loose handle move in the hush. At the drop the bucket tips and the
crabs run sideways. The next spill splits the pack into two opposing lines."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shake The Room", "artist": "Mat Zo", "bpm": 126.0, "seconds": 453}
SWATCHES = {"shell": "#ff2810", "leg": "#bc0917", "claw": "#ffac78",
            "zinc": "#5ac3b6", "glint": "#beffef"}
KNOBS = {"scuttle": Knob(1., .25, 2.), "pincers": Knob(1., .55, 1.6)}
PADS = {"tip": Pad("fire", "shell"), "nip": Pad("hold", "claw")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Distance around the pail from the bottom left, clockwise from the audience.
    face = np.flatnonzero(cube.posts | cube.corners | (abs(z)>.79))
    a, b = x[face], y[face]
    r = np.maximum(abs(a), abs(b))
    path = np.where(abs(a)>abs(b), np.where(a<0,1+b/r,5-b/r),
                    np.where(b>0,3+a/r,7-a/r))
    side = np.flatnonzero(cube.rails & (abs(z)<=.79))
    return dict(score=Score(), hero=Hero("lead", 320, 1180), face=face,
                u=path, front=z[face]>0, outer=abs(z[face])>.89,
                right=a>0, x=a, y=b, cross=cube.diagonals[face],
                side=side, depth=z[side], top=y[side]>0, east=x[side]>0,
                t=0., pull=9., tip=50., kick=9., clap=9., note=9.,
                turn=0, step=0, start=0, act=0, shift=0., run=0., pitch=.5)


def ink(rgb, i, w, colour):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += w[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1180), t=0., pull=9., tip=50., kick=9.,
                 clap=9., note=9., turn=0, step=0, start=0, act=0, shift=0., run=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    for key in ("t","pull","tip","kick","clap","note"):
        v[key] += dt
    if s.drop or f.pad["tip"].pressed:
        v.update(tip=0., start=e.beats, act=v["act"]+1, run=0., shift=0.)
        if s.drop and f.track and f.track.phrase:
            v["act"] = max(1, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
    n, tip = e.beats-v["start"], v["tip"]
    burst = max(0., min(1., (10-tip)/2))
    drive = max(s.drive, .58*e.drive, burst)
    if e.kick or s.drop:
        v["step"] += 1
        v["kick"] = 0.
        if v["step"]%8==0:
            v["pull"] = 0.
        v["shift"] += (.29+.24*e.rumble)*f.knob["scuttle"]
    if e.snap:
        v["clap"] = 0.
        v["shift"] += .13*f.knob["scuttle"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.26):
        v.update(note=0., pitch=h.pitch, turn=v["turn"]+1)
        if v["step"]%8>=6 and v["pull"]>2:
            v["pull"] = 0.
    v["run"] += (v["shift"]-v["run"])*(1-np.exp(-dt/.105))
    k, slap = v["kick"], v["clap"]
    t, run = v["t"], v["run"]
    nip = max(np.exp(-v["note"]/.27), .75*h.level, float(f.pad["nip"].held))
    open_ = (.07+.13*(1-nip))*f.knob["pincers"]
    shake = .19*np.sin(18*slap)*np.exp(-slap/.36)
    i, u, front = v["face"], v["u"], v["front"]
    x,y,right = v["x"],v["y"],v["right"]
    mode = (s.scene+v["act"])%4
    spill = burst>0 or (s.drops and s.storm>.64 and drive>.3 and (n%32<24 or mode==2))
    if spill:
        # One crab per edge. Opposing ranks turn at the corners in pairs.
        direction = np.where(front, 1., -1.).astype(np.float32)
        if v["act"]%2==0 or mode==3:
            direction *= np.where((u>=2)&(u<6), -1., 1.)
        if n//8%2:
            direction *= -1
        stride = run+.16*e.rumble+shake
        if mode==2:
            stride += .36*np.sin(1.7*t)
        centre = u-direction*stride
        spacing = 8/3 if (mode==0 or mode==2) else 2.
        cell = np.floor(centre/spacing)
        delta = centre-spacing*(cell+.5)
        king = (cell%round(8/spacing)==v["turn"]%round(8/spacing)) & front
        weight = np.where(front,1.,.39+.19*burst)
        show = front | (v["outer"] & (right ^ (y>0)))
        weight *= show
        size = .87+.22*burst+.15*e.thump
        # The last kick of each group brings them up on their hind legs.
        delta = delta/size
        if n//16%2:
            delta += np.sign(delta)*.07*np.sin(8*t)
    else:
        # Short lift, long slide, one crab reaches above the lip just before it falls.
        scale = .38+.62*drive
        rise = (v["step"]%8 + min(1.,k*5))*.185*scale
        rise += 1.12*max(0.,1-v["pull"]/.88)**2
        lead = right==bool((v["step"]//8)%2)
        height = -.71+rise+.12*np.sin(t+right*2)+shake+.12*e.thump
        height -= np.where(lead,0.,.46)
        height = np.clip(height,-.79,1.10)
        # A second layer of legs below the climber, staggered at the rear.
        track = np.where(right,5-u,np.where(u>6,u-7, u-1))
        delta = track-height+.23*(~front)
        king = front & (right==bool(v["turn"]%2))
        weight = np.where(front,.85,.35*drive)*((abs(x)>.58) & (u<6.4))
        weight *= front | (v["outer"] & lead)
        pile = (delta<-.55) & (abs(x)>.74) & (y>-.83)
        bars = np.sin(17*delta+v["outer"]*2+4*e.rumble)>.12
        ink(rgb,i,pile*bars*weight*drive,c["leg"])
        # The handle swings from its two rivets. A clap shakes the loose rim.
        rim = (y>.77) & (v["outer"] ^ v["cross"]) & (abs(x-shake)>.19)
        ink(rgb,i,rim*(.28+.37*e.crack)*front,c["zinc"])
        latch = (y>.76) & (abs(x-.57*np.sin(t*.69)-shake)<.144) & front
        ink(rgb,i,latch*(.46+.5*e.crack),c["glint"])

    # Broad shell, four short feet, two separated pincers. The heavy bass
    # pushes the legs apart and the newest note closes one pair on the shell.
    d = abs(delta)
    shell = d<.148+.073*e.rumble
    feet = abs(d-.27-.044*np.sin(14*t+v["outer"]*3))<.052+.022*e.thump
    eyes = (abs(d-.102)<.026) & v["outer"]
    ink(rgb,i,(shell | feet)*weight*(.68+.22*drive),c["shell"])
    ink(rgb,i,eyes*weight*.58,c["claw"])
    pincer = abs(d-.39-np.where(king,open_,.075+.06*e.crack))
    ink(rgb,i,(pincer<.082)*weight*(.57+.21*drive),c["shell"])
    # The pail gets kicked in the base, throwing a dent up each depth rail.
    j, z = v["side"], v["depth"]
    band = abs(z-.63+1.72*k)<.31
    ink(rgb,j,band*(~v["top"])*drive*.78,c["zinc"])
    rattle = abs(z+shake+.8-2.2*slap)<.29
    ink(rgb,j,rattle*v["top"]*drive*.67,c["glint"])
    if spill:
        side = abs(z-.49*np.sin(2*run+v["east"]*3.14))
        ink(rgb,j,((side<.22) | (abs(side-.43)<.078))*drive*.76*(v["east"] ^ v["top"] ^ bool(n//4%2)),c["shell"])
        # The rim tips down the two front uprights and catches a corner.
        if burst:
            bend = abs(y-.94+min(1.,tip/2)*1.81+.14*x)
            ink(rgb,i,(bend<.16)*front*burst,c["zinc"])
            ink(rgb,i,front*v["cross"]*(right^(y>0))*burst*.55,c["claw"])
    else:
        base = (y<-.76) & (abs(x)<.25+.56*e.rumble)
        ink(rgb,i,base*front*(.26+.53*e.thump),c["leg"])
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.15*nip)
    ink(rgb,i,(pincer<.096)*weight*king*(.44+.59*nip)*s.hero_light,c["claw"])
    ink(rgb,i,(pincer<.053)*weight*king*nip*s.hero_light,c["zinc"])
    rgb *= min(1.,.22+3*f.energy)
