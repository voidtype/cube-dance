"""A twist-wrapped sweet. Brass winds the cherry paper tighter with a jerk,
both hands turning opposite ways. The singer makes a mint lozenge jump
under the paper. In the bridge it hangs by one twist. On the chorus both
ties fly to the ends and the sweet rattles around the empty wrapper. Two
sweets bounce off one another next time, then break into sugar chips."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Candyman", "artist": "Christina Aguilera", "bpm": 129.75, "seconds": 194}
SWATCHES = {"cherry": "#ff0731", "cream": "#ffce84", "mint": "#2dffbc", "sugar": "#e1ffec"}
KNOBS = {"twist": Knob(1.,.45,1.65), "bounce": Knob(1.,.5,1.5)}
PADS = {"unwrap": Pad("fire","cream"), "twins": Pad("toggle","mint")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts)
    # The four rods of a post are four sides of the candy cane.
    side = np.arctan2(np.abs(z[p])-.92,np.abs(x[p])-.92)/(2*np.pi)
    i = np.flatnonzero(cube.rails)
    u,w = x[i],z[i]
    rim = np.where(abs(w)>abs(u), np.where(w>0,u,4-u), np.where(u>0,2-w,6+w))
    j = np.flatnonzero((z>.72) & (cube.posts | (cube.rails & (abs(z)>abs(x))) | cube.corners))
    a,b = x[j],y[j]
    path = np.where(abs(b)>abs(a),np.where(b<0,a,4-a),np.where(a>0,2+b,6-b))
    l = np.flatnonzero(cube.corners)
    return dict(score=Score(), voice=Hero("voice",510,1350), brass=Hero("stab",370,1640),
                posts=(p,y[p],side,np.sign(x[p]),z[p]>0), rim=(i,rim,y[i]>0,z[i]>.65),
                path=(j,path), ends=(l,cube.diagonals[l],z[l]>0,x[l]*y[l]>0),
                wrap=0., wind=0., twist=0., loose=99., tick=9., kick=9., slap=9., target=0.,
                at=0., direction=1, note=9., pitch=.5, start=0, pull=0., bass=0., chorus=0)


def band(x, width):
    return np.clip((width-np.abs(x-np.rint(x)))*28+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",510,1350),brass=Hero("stab",370,1640),
                 wrap=0.,wind=0.,twist=0.,loose=99.,tick=9.,kick=9.,slap=9.,
                 target=0.,at=0.,direction=1,note=9.,pitch=.5,start=0,pull=0.,bass=0.,chorus=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    horn = v["brass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v["chorus"] = s.drops
        if f.track and f.track.phrase:
            v["chorus"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span))
    if s.drop or f.pad["unwrap"].pressed:
        v.update(loose=0.,start=e.beats,wind=0.,target=0.,at=0.,direction=1)
    else:
        v["loose"] += b
    n = e.beats-v["start"]
    t = v["loose"]
    double = ((v["chorus"]==2) or (n//16%2 and s.storm>.6)) ^ bool(f.pad["twins"].active)
    opened = max(0.,min(1.,(12-t)/4))
    go = max(s.drive,opened)
    k = v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    clap = v["slap"] = 0. if e.snap else v["slap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.125))
    bass = v["bass"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["note"]>.28):
        v.update(note=0.,pitch=h.pitch)
        if t>1:
            v["target"] += v["direction"]*(.75+1.15*h.pitch)*f.knob["bounce"]
    v["tick"] += b
    if horn.note:
        v["tick"] = 0.
        v["wind"] = min(1.,v["wind"]+.38)
    v["wind"] *= np.exp(-b/3.4)
    v["twist"] += (v["wind"]-v["twist"])*(1-np.exp(-b/.11))
    if e.snap and n%4>=2:
        v["direction"] *= -1
    # Pull the two ties out, overshoot, then settle against the ends.
    pull = min(1.,t*1.35)
    tie = (.13+.64*(1-(1-pull)**3)+.14*np.sin(pull*np.pi*2))*opened
    v["pull"] += ((.1+.24*bass+.21*e.thump)*(1-opened)-v["pull"])*(1-np.exp(-b/.18))
    direction = 1 if n//8%2 else -1
    v["wrap"] += direction*b*(.08+.32*go+.48*horn.level+1.6*opened*np.exp(-t/2))
    turn = v["wrap"]
    i,y,side,sign,front = v["posts"]
    # The twist tightens from the waist out. In alternate verses
    # the two visible helical seams roll away from each other.
    waist = abs(y)-tie-v["pull"]
    spin = sign if s.scene%2 else 1.
    helix = y*(1.07+1.36*v["twist"]*f.knob["twist"])+.46*side+spin*turn
    helix += .43*sign*np.exp(-clap/.33)
    paper = band(helix,.100+.024*bass+.062*opened)
    trim = band(helix-.215,.038+.024*opened)
    belt = np.clip((.078+.07*opened-abs(waist))*29,0,1)
    strength = np.where(front,1.,.42*go)*(.53+.35*go+.15*opened)
    strength *= np.where(waist<-.09,.32 if opened else .31,1.)
    strength *= front | (opened>.05) | ((sign>0)==bool(n//4%2))
    rgb[i] = ((paper*c["cherry"][:,None]+trim*c["cream"][:,None])*strength).T
    rgb[i] += c["cream"]*(belt*np.where(front,1.,.32*go*opened)*(.42+.58*horn.level))[:,None]
    # Serrated ends. The kick snaps the bottom one round, the snare
    # tears across the other, and the hats pick out its foil edge.
    i,r,top,front = v["rim"]
    jerk = np.where(top,np.exp(-clap/.34),np.exp(-k/.39))
    shift = (turn*.56+.37*jerk)*np.where(top,1.,-1.)
    pos = r*(1. if n//16%2 else .75)+shift
    active = np.where(front,1.,.76*go)*((r<3)|(r>5)|(opened>.1))
    size = .070+.065*jerk+.084*opened+.031*bass
    folds = band(pos,size)*active
    foil = band(pos+.24,.041)*active*min(1.,.16+1.75*e.air)
    rgb[i] = c["cherry"]*(folds*(.51+.63*jerk+.29*opened))[:,None] + c["cream"]*foil[:,None]
    i,diag,front,alternate = v["ends"]
    corner = (alternate==bool(n//2%2)) & (diag ^ bool(n//8%2))
    rgb[i] = c["cherry"]*(corner*(.31+.61*bass+.25*opened)*np.where(front,1.,.46*go*opened))[:,None]
    if t<9:
        rgb[i] += c["cream"]*(front*~corner*diag*(.52+.4*e.crack)*opened)[:,None]
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*(1-.24*h.shine)
    # The bare mint block rebounds at the corners of the doorway. A
    # syllable squashes it wide, then it contracts around a sugar centre.
    if go>.2 and e.kick:
        v["target"] += v["direction"]*(.4+1.56*opened)
    v["at"] += (v["target"]-v["at"])*(1-np.exp(-b/(.13+.24*(1-go))))
    i,r = v["path"]
    at = v["at"]+.17*np.sin(4*turn)
    if t<1:
        at = (1-(1-t)**2)*2
        v["at"] = v["target"] = at
    squash = np.exp(-v["note"]/.32)
    dist = abs((r-at+4)%8-4)
    if double:
        dist = np.minimum(dist,abs((r+at+4)%8-4))
    if v["chorus"]>=3 and s.storm>.5:
        dist = abs((r-at+1)%2-1)*1.85
    width = .27+.13*h.level+.21*squash+.38*opened
    block = np.clip((width-dist)*24,0,1)
    core = np.clip((width*.43-dist)*24,0,1)
    lit = np.flatnonzero(block > 0)
    j = i[lit]
    rgb[j] = rgb[j]*(1-block[lit,None])+(block[lit,None]*c["mint"]+core[lit,None]*c["sugar"])*(
        .48+.51*squash+.32*h.level+.29*opened)*s.hero_light
    rgb *= min(1.,.13+3*f.energy)
