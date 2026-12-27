"""Gannets sit one peck apart on the two ledges. White backs, apricot heads,
and a fiercely defended black gap. The low growl shuffles neighbours together,
the hook makes them fence and a snare sends the quarrel down the cliff.
A stranger drops into the gap in front and the whole colony has to make space.
The next lands below, the last one sets both rows arguing in opposite waves."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Keep Your Distance", "artist": "enta", "bpm": 175.0, "seconds": 271}
SWATCHES = {"back": "#fff6e4", "head": "#ff5210", "bill": "#a6b5bb", "sea": "#008477", "wing": "#ffad27"}
KNOBS = {"peck": Knob(1.,.3,1.65), "spacing": Knob(1.,.62,1.42)}
PADS = {"intruder": Pad("fire","head"), "squabble": Pad("hold","bill")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    a = np.maximum(abs(z),abs(x))
    around = np.where(z>=abs(x),x,np.where(x>=abs(z),2*a-z,
                      np.where(z<=-abs(x),4*a-x,6*a+z)))/a
    arc = (around+4)%8-4
    rows = []
    for sign in (1,-1):
        i = np.flatnonzero((cube.rails | cube.corners) & (y*sign>0))
        # Sixteen birds per ledge, four to each side. Index 0 faces
        # index 15 across the gap at the centre of the front.
        seat = (2*arc[i])%16
        num = np.floor(seat).astype(int)%16
        rows.append((i,arc[i],num,(seat-np.floor(seat)-.5).astype(np.float32),
                     (abs(y[i])>.93),cube.diagonals[i],cube.corners[i]))
    i = np.flatnonzero(cube.posts)
    return dict(rows=rows, post=i, y=y[i], right=x[i]>0, front=z[i]>0, score=Score(),
                hero=Hero("lead",305,760), time=0., kick=9., clap=9., low=0., note=9.,
                count=0, call=0, clash=0, start=0, fall=99., act=0, pitch=.5, flyer=0,
                peck=np.zeros((2,16),np.float32), shove=np.zeros((2,16),np.float32),
                seat=np.arange(16), centre=np.minimum(np.arange(16)+.5,15.5-np.arange(16)))


def add(rgb,i,col,level):
    j = np.flatnonzero(level>.014)
    if len(j):
        rgb[i[j]] += level[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,760), time=0., kick=9., clap=9., low=0., note=9.,
                 count=0, call=0, clash=0, start=0, fall=99., act=0, pitch=.5, flyer=0)
        v["peck"][:] = v["shove"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["time"] += b
    v["kick"] += b
    v["clap"] += b
    v["fall"] += b
    v["note"] += b
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not q or f.track.phrases[q-1].kind!="chorus")
                           for q,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1)
    if s.drop or f.pad["intruder"].pressed:
        v.update(fall=0.,start=e.beats,clash=0)
    if e.kick:
        v["kick"] = 0.
        v["count"] += 1
    if e.snap:
        v["clap"] = 0.
        v["clash"] += 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    low, a, t = v["low"], v["fall"],v["time"]
    n = e.beats-v["start"]
    block = n//8
    act = v["act"]
    late = max(0.,min(1.,(10-a)/2))
    go = max(s.drive,late)
    turn = (v["clash"]+block//2)%2
    v["peck"] *= np.exp(-b/.64)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.35):
        v.update(note=0., pitch=h.pitch, call=v["call"]+1)
        # One pair lunges across a gap, high notes above, low ones below.
        row = int(h.pitch<.39)
        v["flyer"] = row
        centre = (0 if (block//2+row)%2==0 else (1 if v["call"]%2 else -1))
        v["peck"][row,[(centre-1)%16,centre]] = 1.
    if f.pad["squabble"].held:
        v["peck"][:,:] = 1.
    if e.snap:
        v["peck"][turn,[14,15,0,1]] = np.maximum(.61,v["peck"][turn,[14,15,0,1]])
    tension = min(1.,max(0.,s.togo/8))
    dim = s.light*(.22+.78*tension)
    distant = min(1.,.10+go*.56+.45*late)
    flying = min(1.,v["note"]*.82)
    flank = bool(v["call"]%2)
    airborne = flying<.96 and s.togo>6
    # Two rows answer in canon. On the first arrival the disturbance
    # reaches the rear after four beats, then ricochets back to the front.
    for row,(i,arc,num,offset,outer,lace,corner) in enumerate(v["rows"]):
        leader = row==int(act==2)
        after = a-(0 if leader else 1.7)
        centre = v["centre"]
        if act>=3 and row==1:
            centre = 8-centre
            after = a
        far = (after*2.08 if after<4 else (8-after)*2.08)-centre
        shove = np.clip(1-abs(far)/2,0,1)*late
        if after<0:
            shove *= 0
        pace = v["kick"] if row else v["clap"]
        hop = np.exp(-pace/.49)
        face = np.where((v["seat"]+block//2+row)%2,1.,-1.)
        aim = np.where(v["seat"]<8,1.,-1.)
        crowd = v["peck"][row]
        # Lunge into the neighbour's space. Each has its own roost to return to.
        rock = .11*np.sin(centre*1.41-t*(.58+go)+row*np.pi)
        want = (rock+face*(.21*low+.16*hop-.19+.16*crowd))*f.knob["spacing"]
        want += aim*(.46*shove+.31*late*(v["centre"]<1))
        v["shove"][row] += (want-v["shove"][row])*(1-np.exp(-b/.12))
        p = (offset-v["shove"][row,num])*face[num]
        broad = .124+.054*low+.033*go+.037*hop+.081*shove[num]
        depth = np.where(abs(arc)<1.1,1.,np.where(abs(arc)<1.98,distant,.045+.85*shove[num]))
        if airborne and row==v["flyer"]:
            depth[num==(1 if flank else 14)] *= .08
        if block%4==2 and row==1 and not late:
            depth *= np.where(num%2==turn,1.,.08)
        if row and s.calm>5:
            depth *= .44
        gain = depth*(.40+.20*go+.18*hop+.21*late)*dim
        # Leave the gaps cut right through the truss, including the corner lacing.
        perch = (~corner | (lace==bool(row)) | (shove[num]>.42))
        body = (p>=-broad) & (p<.24*broad) & perch
        head = (p>=.24*broad) & (p<1.08*broad) & perch
        add(rgb,i,c["back"],body*gain*(.7+.19*outer))
        if row:
            # Green water in the spaces between the birds' reflections.
            crest = np.sin(6*abs(arc)-t*1.71+1.8*low)
            sea = (abs(arc)>1.36) & ~corner & (crest>.18) & ~outer
            add(rgb,i,c["sea"],sea*dim*(.45+.36*low+.18*late))
        add(rgb,i,c["head"],head*gain*1.32)
        # On a note one beak runs over the top strip, the other underneath.
        attack = np.maximum(crowd,shove)[num]
        reach = 1.08*broad+(.045+.27*attack)*f.knob["peck"]
        beak = (p>=1.08*broad) & (p<reach) & (outer==(face[num]>0))
        add(rgb,i,c["bill"],beak*depth*(.38+.6*attack)*dim)
        add(rgb,i,c["wing"],(body | head)*attack*.26*s.hero_light*depth)
        if late and (leader or act>=3):
            wing = abs(arc)
            # The latecomer wedges into the central black slot, wings beating.
            width = .12+.073*np.exp(-a/3)+.042*hop
            rgb[i[wing<width+.102]] *= .05
            mask = wing<width
            rgb[i[mask]] = c["wing"]*late*dim
            add(rgb,i,c["back"],(wing<width*.51)*late*.65*dim)
            add(rgb,i,c["head"],(abs(wing-width-.075)<.049)*late*dim)

    # The left and right cliffs. A snare sends two long steel bills at
    # one another. The bass moves the meeting point up and down the posts.
    i,y,right = v["post"],v["y"],v["right"]
    weight = np.where(v["front"],1.,.075+.54*late)
    # Wash breaks over the cliff at different heights on each side.
    foam = np.sin(8*y+2*low+t*1.5+2*right)
    add(rgb,i,c["sea"],(~v["front"])*(foam>.36)*(y<.52)*dim*(.49+.31*low))
    level = (.48*low+.17*np.sin(.61*t))*np.where(right==turn,1.,-1.)
    q = abs(y-level)
    open_ = .82*min(1.,v["clap"]*2.72)
    if block%2:
        open_ = .82-open_
    edge = abs(q-open_)
    add(rgb,i,c["bill"],(edge<.081+.056*go)*weight*(.26+.39*go)*dim)
    add(rgb,i,c["head"],(edge<.145+.057*go)*(edge>.12)*weight*(.42+.51*go)*dim)
    # The sea kicks a scalloped fringe into the gap below them.
    surf = y+1-min(2.6,v["kick"]*1.67)
    add(rgb,i,c["sea"],(abs(surf)<.25+.29*low)*weight*(.62+.53*go)*dim)
    add(rgb,i,c["back"],(abs(surf)<.064)*weight*.43*go*dim)
    # A falling bird on the build. The hook sends a shorter dive every call.
    dive = (1.08-(1.42+.52*v["pitch"])*np.sin(np.pi*flying))*(1-2*v["flyer"])
    if s.togo<6:
        dive = 1.06-2.17*(1-min(1.,s.togo/6))
    elif not airborne:
        dive = 4.
    gap = abs(y-dive)
    bank = (right==flank) | (late>0) | (s.togo<6)
    rgb[i[bank & v["front"] & (gap<.31)]] *= .07
    add(rgb,i,c["wing"],(gap<.21)*bank*v["front"]*.82*s.hero_light)
    add(rgb,i,c["back"],(gap<.096)*bank*v["front"]*.44*s.hero_light)
    rgb *= min(1.,.34+3*f.energy)
