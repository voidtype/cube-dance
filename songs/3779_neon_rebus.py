"""I LOVE IT in three strokes of neon. A dot jumps off the i, a pair of
cherry lobes throb, two blue strokes answer. Each sung attack advances
the signwriter. In the break the tubes cool to pilot lights. On the first
drop the heart spills down both jambs and joins at the sill. The next
printing is upside down. The last one leaves pink doubles of the letters."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"I Love It", "artist":"Sneaky Sound System", "bpm":124.98, "seconds":226}
SWATCHES = {"tube":"#008cff", "glass":"#00edff", "heart":"#ff0044",
            "offset":"#ff178b", "hot":"#fff0f7"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z > 0
    cross = cube.rails & (abs(x)<abs(z))
    i = np.flatnonzero(cube.posts)
    outer = abs(x[i]) > .89
    return dict(score=Score(), hero=Hero("voice",340,1170), post=i,
                outer=outer, y=y[i], left=x[i]<0, face=front[i],
                corn=np.flatnonzero(cube.corners), diag=cube.diagonals,
                upper=np.flatnonzero(cross & (y>0)), lower=np.flatnonzero(cross & (y<0)),
                sides=np.flatnonzero(cube.rails & ~cross), x=x,y0=y,z=z,
                front=front, time=0., word=-1, hit=np.zeros(3), jump=0.,
                smack=8., boom=8., drop=0, start=0, ink=0., bend=0., count=0)


def tube(d,w):
    return np.clip(.5+32*(w-abs(d)),0,1)


def add(rgb,i,c,v):
    j = np.flatnonzero(v>.008)
    if j.size:
        a,b = i[j],v[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[a,k] += c[k]*b


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",340,1170),word=-1,hit=np.zeros(3),jump=0.,
                  smack=8.,boom=8.,drop=0,start=0,ink=0.,bend=0.,count=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["time"] += dt
    st["boom"] = 0. if e.kick or s.drop else st["boom"]+dt
    st["smack"] = 0. if e.snap else st["smack"]+dt
    if s.drop:
        st.update(drop=s.drops,start=e.beats,word=-1)
        if f.track and f.track.phrase:
            st["drop"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    n,edition = e.beats-st["start"],st["drop"]
    flip,tilt,act = n//8%2,n//16%2,n//32%3
    crash = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,crash)
    sing = st["hit"]
    sing *= np.exp(-dt/.58)
    if h.note or s.drop:
        st["word"] = (st["word"]+1)%3
        sing[st["word"]] = 1.
        st["jump"] = .16+.23*h.pitch
    if h.on:
        sing[st["word"]] = max(sing[st["word"]],h.level*.65)
    if e.snap:
        st["count"] += 1
    st["ink"] += (e.rumble-st["ink"])*(1-np.exp(-dt/.11))
    st["bend"] += (st["jump"]*max(sing)-st["bend"])*(1-np.exp(-dt/.09))
    t,k,a,bass = st["time"],st["boom"],st["smack"],float(st["ink"])
    # Two contractions, not a sine wave. A small afterbeat on the right.
    lub = max(0.,1.-k*2.8)
    dub = max(0.,1.-abs(k-.36)*5.)
    reverse = (edition==2) ^ (act==1 and tilt==1)
    live = (.39+.47*go+.29*crash)
    pressure = (.16+.84*min(1.,max(0.,s.togo/8)))
    # Two letters made from the separate tubes of each post. The clap
    # knocks the dot loose and kicks the crossbar the other way.
    i = st["post"]
    left,face,outer = st["left"],st["face"],st["outer"]
    if flip:
        left = ~left
    y = -st["y"] if reverse else st["y"]
    y = y + (~face)*(.17 if tilt else -.17)
    sign = np.where(left,1.,-1.).astype(np.float32)
    if act==2:
        y = y*sign
    hop = (max(0.,1.-a*1.65)*.24+float(st["bend"]))*sign
    # The two words duck in turn and then jump together. Leave black
    # between each dot and its stem, even at maximum compression.
    bounce = (.18*lub-.08*dub)*(sign if flip else 1.)*go
    y = y+bounce+(.12*np.sin(t*1.4)*sign if tilt else 0.)
    if edition>=3:
        # A double impression radiating from the waist on the last chorus.
        y = abs(y)*1.97-.61
    line = y+.17
    dot = tube(y-.27-hop,.103+.07*sing[0])
    stem = tube(line,.215+.115*bass+.085*crash)
    # The smaller i and taller t divide the inner and outer runs.
    serif = tube(y-.24-hop*.51,.076+.07*e.crack)
    small = tube(line-.03,.18+.08*bass)+tube(y-.27-hop,.078)
    tall = tube(line-.18,.35+.10*bass)
    it = np.maximum(serif,np.where(outer,tall,small))
    word = np.where(left,np.maximum(stem,dot),it)
    accent = np.where(left,sing[0],sing[2]).astype(np.float32)
    weight = np.where(face,1.,.38*crash*left).astype(np.float32)
    add(rgb,i,c["tube" if edition!=3 else "heart"],word*weight*live)
    add(rgb,i,c["glass"],np.where(left,dot,serif)*weight*(.36+.65*go))
    # Bass separates the two lobes and puts a sharp V at the bottom.
    for idx,top in ((st["upper"],not reverse),(st["lower"],reverse)):
        x = st["x"][idx]
        front = st["front"][idx]
        b = np.where(x<0,lub,dub).astype(np.float32)
        if top:
            d = abs(x)-(.32+.11*bass+.07*b)
            shape = tube(d,.115+.072*bass+.113*b+.042*crash)
            edge = tube(d+.087,.047)
        else:
            d = abs(x)-.61*max(0.,1.-k*2.1)
            shape = tube(d,.126+.155*bass+.052*crash)
            edge = tube(d,.063)
        w = np.where(front,1.,.37*crash*top).astype(np.float32)
        add(rgb,idx,c["heart" if edition!=3 else "glass"],shape*w*live*(.84+.31*lub+.32*sing[1]))
        add(rgb,idx,c["hot"],edge*w*(.18+.82*sing[1]+.29*crash))
        if not top and a<.78:
            cut = tube(abs(x)-a*1.11,.145)
            add(rgb,idx,c["glass"],cut*w*go*(1.-a))
    # The misprint is dragged out into the side rails on the kick.
    j = st["sides"]
    z = st["z"][j]
    travel = (z*np.sign(st["y0"][j]) if edition==2 or tilt else z)-.74+min(1.,k*1.3)*1.5
    marks = tube(travel,.26+.12*bass)*max(0.,min(1.,(1.-k)*3))
    printing = (st["y0"][j]>0) ^ bool(flip)
    add(rgb,j,c["offset"],marks*go*(printing | (crash>.1)))
    add(rgb,j,c["glass"],tube(travel-.31,.074)*go*(~printing)*max(0.,1.-k))
    if a<.72:
        slap = tube(z+.74-a*2.3,.156)
        add(rgb,j,c["glass"],slap*go*(st["y0"][j]>0)*(1.-a))
    # Fixing screws. A clap turns a cross into a square and back.
    j = st["corn"]
    cross = st["diag"][j] ^ bool(st["count"]%2)
    active = (st["y0"][j]>0) ^ bool(reverse)
    lit = cross & st["front"][j] & (active | (crash>.1) | ((st["x"][j]>0)==bool(flip)))
    add(rgb,j,c["heart"],lit*(.29+.48*go+.23*e.crack))
    if crash or (edition and go>.4):
        # The sign falls off its hooks, folds over both uprights, then
        # snaps back. Last time a displaced pink edge follows every letter.
        ph = (s.since if crash else n+f.audio.beat)%4
        fold = .72*np.cos(ph*np.pi/2)
        if edition==2:
            fold = fold*sign
        gap = (-st["y"] if reverse else st["y"])-fold
        add(rgb,i,c["offset"],tube(gap,.12+.19*crash)*face*go)
        if edition==3:
            add(rgb,i,c["glass"],tube(line+.37,.065)*go*face*outer)
        if crash:
            add(rgb,j,c["glass"],(~cross)*active*st["front"][j]*crash*.9)
    rgb *= pressure*s.light*(1-.23*h.shine)
    add(rgb,i,c["hot"],word*accent*face*s.hero_light*(.35+.72*pressure))
    rgb *= .16+.84*min(1.,3*f.energy)
