"""A counter, a steel spike and a growing pile of yesterday's receipts.
Notes feed paper round the lip of the till. The blade shears it off and a
whole square sails down, pivoting on the front right needle. Bass unrolls
the ledger underneath, kicks lift it and the snare dog-ears one side.
At the drop the stack hangs open in lamplight. Next time it fans from
right to left and finally the days file themselves in reverse order."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"All Our Yesterdays", "artist":"Technimatic", "bpm":174.0, "seconds":304}
SWATCHES = {"straw":"#ffcb69", "rose":"#ff5661", "tea":"#ba411b",
            "steel":"#7cccc4", "lamp":"#fff5db", "ink":"#963229"}
KNOBS = {"flutter": Knob(1,.1,1.8), "paper": Knob(1,.55,1.45)}
PADS = {"tear": Pad("fire","rose"), "fan": Pad("hold","lamp")}
PAPER = ("tea","rose","straw","tea","straw","rose","straw","rose")


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    posts = []
    for sx,sz in ((1,1),(-1,1),(-1,-1),(1,-1)):
        j = np.flatnonzero(cube.posts & (sx*x>0) & (sz*z>0))
        outside = x[j]+z[j]
        posts.append((j,y[j],outside>outside.max()-.07))
    sides = np.abs(z)<np.abs(x)
    along = np.where(sides, np.sign(x)*(2-z), np.where(z>0,x,4-x))
    def lip(upper):
        j = np.flatnonzero(cube.rails & ((y>0)==upper))
        return j, along[j], z[j]>.78, sides[j]
    p = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("lead",380,940), posts=posts, top=lip(True), base=lip(False),
                trim=(p, x[p]>0, y[p]>0, cube.diagonals[p]), clock=0., snap=9., kick=9.,
                slips=2, age=9., seq=0, feed=0., head=0., mark=9., turn=1, bass=0.,
                fan=0., index=np.arange(8,dtype=np.float32), start=0, drop=0)


def write(rgb,j,amount,tone):
    on = np.flatnonzero(amount>.005)
    rgb[j[on]] += tone*amount[on,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",380,940), clock=0., snap=9., kick=9., slips=2, age=9.,
                 seq=0, feed=0., head=0., mark=9., turn=1, bass=0., fan=0., start=0, drop=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, slips=8, age=9., drop=s.drops, fan=1., feed=0., head=0.)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["drop"] = sum(q.kind=="chorus" and (i==0 or phrases[i-1].kind!="chorus")
                            for i,q in enumerate(phrases) if q.time<=(f.track.elapsed or 0))
    t = v["clock"] = v["clock"]+b
    n = e.beats-v["start"]
    act = (s.scene+v["drop"])%4
    style = (v["drop"]-1)%3
    blast = max(0.,min(1., (12-s.since)/4))
    go = max(blast,s.drive)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] *= -1
    v["age"] += b
    v["mark"] += b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.21))
    bass = v["bass"]
    if h.note:
        v["mark"] = 0.
        v["feed"] += .28+.49*h.pitch
    # Tear off a finished day. A hand can hurry the next sheet along.
    if f.pad["tear"].pressed or (v["age"]>3 and
            (v["feed"]>1.63 or (e.beat and n%8==0) or (h.note and v["age"]>9))):
        v.update(feed=0.,head=0.,age=0.,seq=v["seq"]+1,slips=min(8,v["slips"]+1))
    v["head"] += (v["feed"]-v["head"])*(1-np.exp(-b/.14))
    age,k,snap = v["age"],v["kick"],v["snap"]
    curl = np.sin(min(1.,snap/1.18)*np.pi)*v["turn"]
    bounce = np.sin(np.pi*min(1.,k))*go
    note = max(np.exp(-v["mark"]/.49),.8*h.level)
    gap = (.53+.24*np.sin(t*.56)) if act in (0,3) else (.41+.34*bass)
    goal = max(float(f.pad["fan"].held), blast, gap*go)
    v["fan"] += (goal-v["fan"])*(1-np.exp(-b/.62))
    fan = v["fan"]
    # The sheets are planes pinned to one post. Rotate their slopes
    # about that pin, so the free corners rise later than the bound one.
    m = v["slips"]
    a = v["index"][:m]
    order = (a+v["seq"]).astype(int)%8
    tones = np.array([c[PAPER[i]] for i in order])
    rank = a/max(1,m-1)
    reverse = style==2 and v["drop"] and (n//16%2==0 or blast>0)
    if reverse:
        tones = tones[::-1]
    lean = .11*np.sin(1.3*t+rank*3.9)*f.knob["flutter"]
    loose = max(0.,1-min(1.,age/2.5)**2)
    height = -.74+a*.105+fan*(.10+.58*rank)+bounce*.15
    height[-1] += (.89-height[-1])*loose
    width = (.029+.022*fan+.012*go)*f.knob["paper"]
    power = (.25+.52*rank+.19*fan)*(.74+.26*go)
    power[-1] = .72+.27*note
    if blast:
        power = np.maximum(power,.93*blast)
    for i,(j,y,needle) in enumerate(v["posts"]):
        weight = 1. if i<2 else .085+.45*blast+.145*go
        fold = (0,1,1.3,.3)[i]
        hgt = height+fold*(lean+.18*curl*rank)+.05*np.sin(i*1.57+t*.61)*fan
        if style==1 and v["drop"]:
            hgt = hgt+fan*(.5-rank)*(.93-.98*fold)
        if act==3:
            hgt += (rank-.5)*.22*fold*np.cos(t*.83)
        if reverse:
            # Re-file from above. The newest slips travel up and the
            # free edge of the pile opens into a V against its reflection.
            hgt = -hgt + .25*fold*fan*np.sin(t*1.38+rank*3.14)
        if i==0:
            write(rgb,j,needle*(.34+.34*note),c["steel"])
        # Pick a single page at each LED. Never bleach the stack by addition.
        dist = np.abs(y[:,None]-hgt)
        ix = np.argmin(dist,axis=1)
        edge = dist[np.arange(len(y)),ix]
        jlit = np.flatnonzero(edge<width)
        rgb[j[jlit]] += tones[ix[jlit]]*(weight*power[ix[jlit],None])
        if i<2:
            dogear = (np.abs(y-(.78-1.54*snap))<.19) & (snap<1.1)
            write(rgb,j,dogear*(.26+.56*go)*(v["turn"]==(1 if i else -1)),c["steel"])
            write(rgb,j,(ix==m-1)*(edge<width*1.45)*loose*.75,c["lamp"])
    # Ledger on the counter, stretching under the weight of the bass.
    j,u,face,side = v["base"]
    reach = .19+.46*bass+.34*bounce
    centre = .35*np.sin(t*.28) if n//8%2 else 0.
    line = np.abs(u-centre)
    write(rgb,j,(line<reach)*(.49+.45*bass)*(not reverse),c["tea"])
    write(rgb,j,(np.abs(line-reach)<.115)*(.48+.44*go),c["straw"])
    if reverse:
        write(rgb,j,face*(np.cos(u*16+t*2)>.02)*(.52+.3*bass),c["steel"])
    stroke = np.abs(np.abs(u)-(.12+1.94*k))
    write(rgb,j,(stroke<.31)*(k<1.24)*(.36+.58*go),c["rose"])
    write(rgb,j,side*(np.cos(14*u+2.1*t)>.54)*(.17+.34*go+.38*blast),c["ink"])
    p,right,top,cross = v["trim"]
    write(rgb,p,(~top)*(~cross)*(.35+.59*bass),c["tea"])
    write(rgb,p,(~top)*cross*e.thump*go,c["straw"])
    write(rgb,p,top*(right | (blast>.2))*(~cross)*(.29+.55*note),c["steel"])
    write(rgb,p,top*cross*blast,c["rose"])
    shade = .2+.8*max(0.,min(1.,s.togo/8))
    rgb *= s.light*shade
    # The feed runs from the needle across the crowd. A bright torn
    # edge jumps forward on every new note, leaving a row of ink cuts.
    j,u,face,side = v["top"]
    length = .24+min(1.72,v["head"])+.24*h.level
    behind = length-(1-u if n//16%2==0 else 1+u)
    holes = (np.cos(u*18)>.35) & (behind>.28)
    glow = s.hero_light*(.56+.44*shade)
    write(rgb,j,face*(behind>0)*(~holes)*glow*(.34+.48*note),c["straw"])
    write(rgb,j,face*(np.abs(behind)<.18)*glow*(.41+.61*note),c["lamp"])
    write(rgb,j,side*(np.abs(np.abs(u)-1-1.53*snap)<.38)*glow*go,c["rose"])
    if style==1 and blast:
        write(rgb,j,(u>.12)*(u<1.78)*blast*glow,c["steel"])
    elif reverse:
        write(rgb,j,face*glow*(.46+.4*blast),c["rose"])
    else:
        write(rgb,j,(np.abs(u)<1.93)*(np.cos(u*9.5+t)>.0)*blast*glow,c["rose"])
    rgb *= min(1.,.32+3.4*f.energy)
