"""Violins. The red E string on the left winds tighter with every stab. Its peg
clicks and the pale nodes multiply until nothing but a hair holds the two ends.
They part at the drop and whip across the lintel and sill. The other strings
saw in amber, changing bow on the backbeat. Next the right string goes, then
both break together. When the bass leaves, one thin string is tuned again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Violins", "artist": "Chris Lake, Marco Lys", "bpm": 126.0, "seconds": 457}
SWATCHES = {"rosin": "#ff8505", "wood": "#e51b02", "gut": "#fff1ba", "lacquer": "#9d0801"}
KNOBS = {"tension": Knob(1, .45, 1.65), "bow": Knob(1, .45, 1.6)}
PADS = {"break": Pad("fire", "gut"), "double": Pad("toggle", "rosin")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    post, rail, end = map(np.flatnonzero, (cube.posts, cube.rails, cube.corners))
    # A pair of paths from mid-string to the peg, across, then back to waist height.
    face = np.flatnonzero(z > .78)
    scale = np.maximum(abs(x[face]), abs(y[face]))
    u, v = x[face]/scale, y[face]/scale
    bend = np.where(abs(v) >= abs(u), 2+u, np.where(u < 0, abs(v), 4-abs(v)))
    return dict(score=Score(), hero=Hero("lead", 319, 930), post=post, rail=rail,
                end=end, face=face, bend=bend, x=x, y=y, z=z, diag=cube.diagonals,
                edge=np.where(abs(x)<abs(z),x,z), grain=cube.rng.random(cube.n),
                outer=(abs(x)+abs(z)>1.86), clock=0., peg=0, bow=0., stroke=1.,
                hit=9., kick=9., clap=9., ping=99., pitch=.4, start=0, broken=0, low=0.)


def ink(rgb, i, col, a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += col*a[j,None]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(peg=0, hit=9., kick=9., clap=9., ping=99., start=0, broken=0,
                 hero=Hero("lead",319,930), low=0., bow=0.)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    w["clock"] += db
    w["hit"] += db
    w["kick"] = 0 if e.kick or s.drop else w["kick"]+db
    w["clap"] = 0 if e.snap else w["clap"]+db
    w["ping"] += db
    if s.drop:
        w.update(start=e.beats, peg=0, broken=s.drops)
        if f.track and f.track.phrase:
            w["broken"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if s.drop or f.pad["break"].pressed:
        w["ping"] = 0.
    if e.snap:
        w["stroke"] *= -1
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.16 and w["hit"]>.28):
        w.update(hit=0., pitch=h.pitch, peg=w["peg"]+1)
    t, n = w["clock"], e.beats-w["start"]
    mirror, duet, act = n//8%2, n//16%2, (s.scene+w["broken"])%3
    ping = w["ping"]
    bloom = min(1.,max(0.,(10-ping)/2))
    go = max(s.drive,bloom)
    second = w["broken"]%3==2
    multi = w["broken"]%3==0 and w["broken"]>0 or f.pad["double"].active
    tense = min(1.,max(e.lift, w["peg"]*.011, .08)*f.knob["tension"])
    if s.togo<32:
        tense = max(tense,1-s.togo/32)
    note = max(np.exp(-w["hit"]/.43),.72*h.level)
    w["low"] += (min(1.,max(e.rumble,f.audio.bass))-w["low"])*(1-np.exp(-db/.115))
    low = w["low"]
    w["bow"] += db*(.28+.57*go+.34*low)*f.knob["bow"]*w["stroke"]
    k, clap = w["kick"], w["clap"]
    x,y,z = w["x"],w["y"],w["z"]
    # The bridge spreads a kick out from the middle of the floor rails.
    # Up top, each clap draws the bow in the opposite direction.
    i = w["rail"]
    u = w["edge"][i]
    # One bank of resonators, changing sides every eight beats.
    front = np.where(z[i]>.72,1.,.57*((abs(x[i])>.78)&((x[i]>0)==bool(mirror)) | ((bloom>.2)&(z[i]<0))))
    high = y[i]>0
    d = abs(u) if not mirror else .83-abs(u)
    bridge = abs(d-min(1.15,1.52*k))
    bow = abs((u*w["stroke"] if not duet else 2*abs(u)-.75)+.72-2.2*clap)
    ink(rgb,i,c["rosin"], (~high)*(bridge<.19+.068*go)*max(0,1-k)*front*(.28+.92*go))
    ink(rgb,i,c["gut"], high*(bow<.27)*max(0,1-clap)*front*(.25+.85*go))
    # Bass changes the span of two f-holes with pinched waists.
    waist = abs(abs(u)-(.18+.47*low))
    holes = (waist<.074+.09*low+.076*bloom) & (~high | (abs(x[i])>.78))
    ink(rgb,i,c["wood"],holes*front*(.22+.78*go)*(.44+.55*low))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    fleck = abs(phase-.5)
    teeth = (abs(np.sin((u+.14*mirror)*14))>.8) & high
    ink(rgb,i,c["rosin"], teeth*front*max(0.,1-5*fleck)*min(1.,4*e.air)*(.32+.68*go))
    # Amber gut strings behind the soloist. Bowed crescents travel between
    # fixed nodes. In the second movement they counterbow, then fold in half.
    i = w["post"]
    a, b = y[i], np.sign(x[i])
    lead = (z[i]>0) & ((b>0)==second)
    front = np.where(z[i]>0,1.,.53*((bloom>.1)|((b>0)==bool(mirror))))
    travel = a if act!=2 else abs(a)*1.62
    slip = w["bow"]*(b if act==1 or duet else 1)
    centre = .61*np.sin(slip*2.25+mirror*b*1.4+(z[i]<0)*2.6)
    gap = abs(travel-centre-(.57 if act==2 else 0.))
    sawing = max(bloom, s.storm*go, .68*go)
    band = np.clip((.25+.19*low+.14*bloom-gap)*28,0,1)
    ink(rgb,i,c["rosin"],band*front*sawing*(~lead | (ping>1.6))*(.63+.33*e.thump))
    nodes = abs(np.sin(a*(4+2*act)+.36*b))
    buzz = nodes+.12*np.sin(8*t+12*a)*note
    ink(rgb,i,c["lacquer"],(buzz>.91)*front*go*(~lead)*(.38+.53*low))
    # The black centre of the peg is surrounded by a turning pair of handles.
    j = w["end"]
    peg = (z[j]>0)&(y[j]>0)&(((x[j]>0)==second)|multi)
    handle = w["diag"][j] == bool(w["peg"]%2)
    ink(rgb,j,c["rosin"],peg*handle*(.36+.64*note))
    ink(rgb,j,c["wood"],(z[j]>0)*(~peg)*((x[j]*y[j]>0)==bool(mirror))*w["diag"][j]*go*(.45+.55*low))
    ink(rgb,j,c["gut"],(~peg)*(z[j]>0)*(y[j]<0)*(~handle)*max(0,1-2.6*clap)*go*.65)
    if bloom:
        ink(rgb,j,c["rosin"],(z[j]>0)*(~w["diag"][j])*bloom*.85)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.25*note)
    # The string thins to its outside strand. A note picks a new harmonic
    # and drives the contact point up or down according to pitch.
    i = w["post"]
    line = lead | ((z[i]>0)&(multi or duet and go>.5 and bloom>.1))
    line &= (w["outer"][i] | (tense<.42 and w["peg"]<4) | (bloom>.1))
    mode = 2+int(4*tense)+int(2*w["pitch"])
    hum = abs(np.sin((a+1)*mode*np.pi/2))
    touch = abs(a-(w["pitch"]*1.28-.59)*b)
    if ping<1.55:
        line &= abs(a)>min(1.2,ping*5+.22)
    strength = (.26+.38*hum+.27*note)*(.7+.3*np.sin(t*8+a*9)**2)
    ink(rgb,i,c["wood"]*(1-tense)+c["rosin"]*tense,line*strength*s.hero_light)
    ink(rgb,i,c["gut"],line*((hum<.22) | (touch<.15+.11*note))*(.32+.8*note)*s.hero_light)
    # Broken ends run right round the face, double back, then vanish.
    if ping<2.35:
        i = w["face"]
        path = w["bend"] if not second else 4-w["bend"]
        if multi:
            path = np.minimum(path,4-path)
        head = (2 if multi else 4)*np.sin(min(1,ping/2.42)*np.pi)
        lag = (head-path)*(1 if ping<1.21 else -1)
        tail = np.clip(1-abs(lag-.38)/.95,0,1)*(path>.23)
        ink(rgb,i,c["rosin"], tail*(.68+.32*w["grain"][i]))
        ink(rgb,i,c["gut"], (abs(lag)<.215)*(path>.23)*1.15)
    rgb *= .17+.83*min(1.,3*f.energy)
