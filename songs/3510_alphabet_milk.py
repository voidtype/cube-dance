"""Six in the morning. A blue spoon turns in a bowl of pale milk. Joe's
syllables hook one toasted letter at a time out of the jumble. When the spoon
hits bottom the milk goes up to the ceiling and the cereal becomes typescript,
one more stamp with every kick. The snare returns the carriage. Second serving
prints two opposed columns while the milk runs back down between them."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "6am (Ready to Write) (feat. Joe Rogan)", "artist": "Beardyman/Joe Rogan", "bpm": 125.0, "seconds": 177}
SWATCHES = {"toast":"#ff8105", "gold":"#ffca23", "milk":"#caf7ff", "spoon":"#028ce4", "paper":"#fff3b5"}
KNOBS = {"stir":Knob(1,.2,2.2), "type size":Knob(1,.55,1.35)}
PADS = {"splash":Pad("fire","milk"), "double space":Pad("toggle","gold")}


def setup(cube):
    x,y,z = cube.xyz.astype('f').T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    cross = abs(x[r])<1.05
    # Each printed line has six cells. Use the different truss chords as
    # ascenders, crossbars and feet of the little hooks and stems.
    along = np.where(cross,x[r],-z[r]*np.sign(x[r]))
    line = np.where(cross & (z[r]>0), 0, np.where(cross, 3, np.where(x[r]>0,1,2)))
    line += 4*(y[r]<0)
    row = np.where(abs(y[r])<1.14, 0, np.where(np.maximum(abs(x[r]),abs(z[r]))>1.15,2,1))
    cell = np.clip((along+.99)*3,0,5.999)
    return dict(score=Score(), hero=Hero("voice",290,940), r=r,p=p,j=j,
                cell=cell, line=line, row=row, floor=y[r]<0, cross=cross,
                front=cross & (z[r]>0), along=along, y=y[p], sign=np.sign(x[p]),
                back=z[p]<0, outer=abs(x[p])>1.15, diag=cube.diagonals[j],
                corner=np.sign(x[j]), high=y[j]>0, face=z[j]>0,
                tick=0., whirl=0., age=90., hit=9., snap=9., note=9., index=0,
                keys=0, count=0, side=1, bass=0., second=False, pitch=.5)


def paint(rgb,i,col,light):
    a = np.flatnonzero(light>.015)
    rgb[i[a]] += col*light[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,940),age=90.,hit=9.,snap=9.,note=9.,keys=0,
                 count=0,second=False,bass=0.,index=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    phrase = f.track.phrase if f.track else None
    if s.drop or f.pad["splash"].pressed:
        v.update(age=0.,keys=0,count=0,whirl=0.,side=1)
        if s.drop:
            v["second"] = s.drops>1
            if phrase:
                v["second"] = any(q.kind=="up" and q.time<phrase.time for q in f.track.phrases)
    v["age"] += b
    a = v["age"]
    slam = max(0.,min(1.,(10-a)*.5))
    writing = (s.storm>.54 and s.drops>0) or slam>0
    go = max(s.drive,slam)
    if phrase and phrase.kind=="intro":
        go *= .34
    if phrase and phrase.name=="Up 3":
        go *= .2
    if e.beat:
        v["count"] += 1
    if e.kick or s.drop:
        v["keys"] += 1
        v["hit"] = 0.
    if e.snap:
        v["side"] *= -1
        v["snap"] = 0.
    v["note"] += b
    if h.note:
        v.update(index=(v["index"]+1+2*int(h.pitch>.52))%6, note=0., pitch=h.pitch)
    v["hit"] += b
    v["snap"] += b
    v["tick"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    t,low,k,snap,n = v["tick"],v["bass"],v["hit"],v["snap"],v["count"]
    v["whirl"] += b*(.42+1.42*low+.62*go)*f.knob["stir"]
    w = v["whirl"]
    second = v["second"]
    mirrored = second ^ bool(n//16%2)
    act = (n//32 + second)%3
    cursor = v["index"]
    call = max(h.level,np.exp(-v["note"]/.45))
    width = f.knob["type size"]
    spread = f.pad["double space"].active
    slide = np.sin(.64*w)
    # Spoon bowl and handle. Each bass note tips a fresh spoonful over
    # the bowl, and the opposite post gets the curved wake.
    i = v["p"]
    y,side,back = v["y"],v["sign"],v["back"]
    depth = np.where(back,.19,1.).astype('f')
    level = -.56+.31*low+.21*side*slide+.10*np.sin(2*w+side+back)
    height = level
    if a<4:
        height = level+(1.25-level)*min(1.,a*1.45,max(0.,1-((max(a-1,0))/3)**2))
    edge = y-height
    milk = (abs(edge)<.16+.16*low+.19*slam)
    paint(rgb,i,c["milk"],milk*depth*(.51+.39*low+.17*slam)*(~back | (slam>.1)))
    spoon_side = (side*slide>0)
    stem = spoon_side & (edge>.23) & (y<.8+.25*slide) & v["outer"]
    paint(rgb,i,c["spoon"],stem*depth*(.67+.3*e.thump))
    # Kick pulls the typeslug up. Snare returns the paper on the opposite margin.
    impact = y+1-2.9*k
    if k<1.05:
        slug = (abs(impact)<.33+.13*go) & (~back | ((side==v["side"]) & (act==0)))
        paint(rgb,i,c["toast"],slug*(.25+.74*go)*depth)
        paint(rgb,i,c["paper"],slug*(abs(impact)<.07)*(~back)*go)
    if writing:
        drip = y+.87*np.sin(side+back)-1.2+(t*.74)%2.6
        if mirrored:
            drip = abs(y)-1.1+(t*.68)%1.55
        paint(rgb,i,c["milk"],(abs(drip)<.115)*depth*(.51+.33*e.air))
        mark = np.abs(y*2.4-np.rint(y*2.4))
        paint(rgb,i,c["gold"],(mark<.135*width)*(y<low*1.55-.35)*depth*(.25+.55*low)*(~back))
    else:
        paint(rgb,i,c["gold"],(abs(edge-.27-.19*np.sin(side+w))<.105)*depth*.88)

    # The manuscript. Loose letters turn at different speeds, lock into
    # register on the splash, then fill successively from the margins.
    i,r,line,row = v["r"],v["cell"],v["line"],v["row"]
    bottom,front = v["floor"],v["front"]
    far = np.where(front,1.,np.where(line%4==3,.08,.46)).astype('f')
    if writing:
        u = 6-r if n//8%2 else r
        if mirrored:
            u = np.where(bottom,6-u,u)
        if act==2:
            u = abs(u-3)*2
        letters = (v["keys"]-1)%8+1
        printed = ((u+(line%4)*1.5)%6 < min(6,letters+1)) | (front & ~bottom)
        printed &= front | ((line%4)==1+n//8%2) | (slam>.1)
        if spread:
            printed &= (u.astype(int)%2==0)
        turn = np.where(bottom,-1,1) if mirrored else 1
        offset = turn*max(0.,.47-snap*1.7)*v["side"]
        u = u+offset
    else:
        u = r + np.sin(line*2.3+w*.43)*.62 + w*np.where(bottom,1.,-.63)
        printed = bottom | (front & (go>.35)) | ((line%4==1) & (go>.7))
    char = (np.floor(u).astype(int)+line+n//8)%3
    q = u-np.floor(u)
    hook = abs(q-.33)<width*.095
    bar = (row==char) & (abs(q-.51)<.32*width)
    foot = (char==2) & (abs(q-.69)<.082*width)
    ink = (hook | bar | foot) & printed
    power = far*(.46+.34*go+.25*slam)
    paint(rgb,i,c["gold"],ink*power)
    paint(rgb,i,c["toast"],(hook | foot)*power*printed*.61)
    pos = v["along"]
    if not writing:
        bowl = abs(pos-.74*slide)
        paint(rgb,i,c["spoon"],front*bottom*(bowl<.27)*(.68+.31*low))
        paint(rgb,i,c["milk"],front*bottom*(abs(bowl-.26)<.049)*.93)
    if snap<.85:
        carriage = pos*v["side"]+1.-snap*3.13
        paint(rgb,i,c["spoon"],(abs(carriage)<.37)*(~bottom | mirrored)*far*(.34+.66*go))
    if a<3:
        splash = np.clip(1.6-abs(pos)*1.7-.55*abs(a-1),0,1)
        paint(rgb,i,c["milk"],(~bottom)*splash*far*.98)
    # Corner type hammers alternate. A second page binds on both sides.
    i = v["j"]
    strike = (v["corner"]==v["side"]) ^ (v["high"] & mirrored)
    live = v["face"] & (strike | (v["high"] & (slam>.01)))
    paint(rgb,i,c["toast"],live*(~v["diag"])*(.2+.72*low)*go)
    paint(rgb,i,c["milk"],v["diag"]*v["face"]*(~strike)*e.crack)
    build = max(.12,min(1.,s.togo/8))
    rgb *= s.light*build*(1-.18*h.shine)
    # Punch the current word out of the page in a light serif.
    i = v["r"]
    letter = abs(r-(cursor+.5))
    key = front & (bottom==bool(v["pitch"]<.37))
    # Clear a margin so that even a full line has one unmistakable cursor.
    gap = np.flatnonzero(key & (letter<.78*width))
    rgb[i[gap]] *= .08
    paint(rgb,i,c["spoon"],key*(letter<.54*width)*(.68+.31*call)*s.hero_light)
    paint(rgb,i,c["paper"],key*(letter<.28*width)*(.58+.61*call)*s.hero_light)
    paint(rgb,i,c["gold"],front*(~key)*(letter<.43)*call*s.hero_light)
    rgb *= min(1.,.17+f.energy*3.7)
