"""Dammit, I Changed Again. Three strips of a mix-and-match picture book.
A diver, a ballerina and a king trade heads, middles and feet on the snare.
The singer opens a toothy mouth, the bass stretches the belt and the kick
stamps the mismatched shoes. Flip from the top, then from the waist. Just
before the last chorus the pages agree on a grey suit, then fan apart."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Dammit, I Changed Again", "artist":"The Offspring", "bpm":174.76, "seconds":168}
SWATCHES = {"sea":"#0080ff", "glass":"#22f3ff", "silk":"#ff118c", "lace":"#ff55c2",
            "royal":"#6519e7", "crown":"#ffd215", "paper":"#fff7d7", "suit":"#aaa9b2"}
KNOBS = {"ruffles":Knob(1.,.55,1.6), "page speed":Knob(1.,.55,1.8)}
PADS = {"shuffle":Pad("fire","silk"), "suit":Pad("hold","suit")}


def setup(cube):
    x,y,z = cube.xyz.T
    # The folded pages extend round the corners onto the two short sides.
    sheets = []
    for row,mask in enumerate((y>.43, abs(y)<=.43, y<-.43)):
        i = np.flatnonzero(mask & (z>-.42))
        u = abs(x[i])
        q = (y[i]+(row-1)*.86)/.43
        side = z[i]<.98
        outer = np.where(cube.posts[i],u>1.16,abs(y[i])>1.16)
        rail = (u<.998) & ~side
        # On the top and bottom the fold runs across the page, along the
        # posts it runs down. Different rods cross it at different times.
        fold = np.where(rail, .13+.74*u, .5-.38*q)
        fold = np.where(side,(1-z[i])*.6,fold)
        fold = (fold+.095*outer-.055*(z[i]<1.12)).astype('f')
        depth = np.where(side,.54,np.where(z[i]>1.12,1.,.71)).astype("f")
        seam = (abs(q)<.92) | rail | cube.corners[i] | side
        pattern = np.where(rail,u,np.where(side,z[i],q*.52))
        sheets.append((i,u,q,x[i]>0,side,outer,rail,fold,depth,seam,pattern,cube.diagonals[i]))
    i = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(), hero=Hero("voice",370,942), sheets=sheets, spine=(i,y[i],x[i]>0,abs(x[i])>1.18),
                page=np.array([0,1,2]), old=np.array([0,1,2]), age=np.full(3,2.),
                beat=0, count=0, act=0, stamp=9., foot=False, shout=0., grin=.45, bass=0., t=0., fan=99.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",370,942),beat=0,count=0,act=0,stamp=9.,shout=0.,grin=.45,bass=0.,fan=99.)
        v["age"][:] = 2.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(beat=e.beats,fan=0.,act=s.drops,count=0)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    else:
        v["fan"] += b
    fan = min(1.,max(0.,(10-v["fan"])*.5))
    drive = max(s.drive,fan)
    n = e.beats-v["beat"]
    act = v["act"]
    last = act>=2
    if f.track and f.track.phrase and s.togo<8:
        last = not any(p.kind=="chorus" and p.time>f.track.next_phrase.time and
                       f.track.phrases[j-1].kind!="chorus" for j,p in enumerate(f.track.phrases) if j)
    grey = f.pad["suit"].held or (last and .28<s.togo<2.8)
    if h.note:
        v.update(shout=1.,grin=.26+.65*h.pitch)
    v["shout"] *= np.exp(-b/.49)
    voice = max(v["shout"],h.level)
    if e.kick or s.drop:
        v["stamp"], v["foot"] = 0., not v["foot"]
    else:
        v["stamp"] += b
    k = v["stamp"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.13))
    bass = v["bass"]
    # The turns overlap, each page partly concealing the one beneath.
    v["age"] += b*f.knob["page speed"]
    if s.drop or f.pad["shuffle"].pressed or (e.snap and min(v["age"])>.21):
        order = ((0,1,2),(2,0,1),(1,2,0),(2,1,0),(0,2,1),(1,0,2))
        v["count"] += 1
        v["old"][:] = v["page"]
        choice = (v["count"]+n//8+act)%6
        if tuple(v["old"]) == order[choice]:
            choice = (choice+2)%6
        v["page"][:] = order[choice]
        delay = ((0,.11,.22),(.22,.11,0),(.12,0,.12))[(act+n//16)%3]
        v["age"][:] = -np.array(delay) if not s.drop else .12
    # A three-ring binding at the back buckles as each leaf turns.
    i,y,right,outer = v["spine"]
    curl = np.cos(7.3*y+np.where(right,1.,-1.)*(t*.76+e.crack))
    rgb[i] += c["royal"]*((curl>.42)*(outer | bool(fan))*(.23+.46*drive))[:,None]
    rgb[i] += c["lace"]*((curl>.8)*fan*(right==bool(n%2))*.47)[:,None]
    fabrics = (c["sea"],c["silk"],c["crown"],c["suit"])
    trim = (c["glass"],c["lace"],c["royal"],c["suit"]*.62)
    for row,(i,u,q,right,side,outer,rail,fold,depth,seam,p,diag) in enumerate(v["sheets"]):
        age = v["age"][row]
        if (n//8+row+act)%2:
            fold = 1.-fold
        if act>=3 and fan:
            fold = abs(2*fold-1.)
        front = age*1.76-fold
        page = np.where(front>0,v["page"][row],v["old"][row])
        if grey:
            page[:] = 3
        # Diver's portholes and air hoses, accordion pleats and crossed
        # ribbons, points of a crown and a spotted ermine hem.
        swell = np.sin(t*.79+row*2)
        circles = np.cos(7*p-1.1*swell)
        pleat = np.cos((10.+5*f.knob["ruffles"])*p+np.where(outer,1.,-1.)*(1.+bass*2))
        points = np.cos(13*p+.8*swell)
        show = np.where(page==0, (circles>-.18) | (outer & ~rail),
               np.where(page==1,pleat>-.18,(points>-.32) | (~outer & rail)))
        gold = np.where(page==0, (circles>.64) ^ diag,
               np.where(page==1,(pleat>.58) ^ diag,(points>.4) & ~outer))
        if row == 0:
            # The singer's jaw has two rows of teeth with a black gap.
            mouth = rail & (u<v["grin"]*(.38+.62*voice))
            teeth = mouth & (np.cos(26*u)>.0) & (outer | (voice>.56))
            show &= ~mouth
            show |= diag & (page!=0)
            show |= outer & (page==2) & ~mouth & (points>-.67)
        elif row == 1:
            belt = abs(q-.18*swell)<.24+.53*bass
            show = (show | belt | (outer & (page==1))) & (abs(q)<.78+.14*bass)
            gold = (belt & ~outer) | (gold & outer & ~belt)
        else:
            shoe = (right==v["foot"]) & (k<1.)
            toe = abs(u-min(1.,k*1.48))<.35
            show |= shoe & ((q<.16) | rail)
            gold = (gold & ~shoe) | (toe & shoe) | (shoe & (q<-.35))
        show = np.where(page==3,~diag & (~side | outer),show)
        gold &= page!=3
        # Only the front rod and one return rod of the folded sheet show.
        show &= seam & (~side | ((outer ^ right) & (fold < .42+.44*drive)))
        if row!=1:
            show &= (depth>.8) | (outer & ~diag) | (side & ~rail)
        power = (.44+.38*drive+.20*fan)*depth
        cloth = np.asarray(fabrics)[page]
        cloth[gold] = np.asarray(trim)[page[gold]]
        tile = cloth*(show*power)[:,None]
        if row==0 and not grey:
            tile[teeth & (depth>.8)] = c["paper"]*(.39+.48*voice)
        if not grey:
            # Broad moving black fold with a narrow cream page edge.
            foldline = abs(front)
            if fan and act>=3:
                foldline = np.minimum(foldline,abs(front-.42))
            tile[foldline<.16] *= .08
            tile[foldline<.048] = c["paper"]*(.48+.22*fan)
            if fan:
                edge = diag | (side & (np.cos(11*p-4*t)>.34))
                tile[edge] = fabrics[v["page"][row]]*(.6+.18*fan)
        rgb[i] += tile
    dim = .17+.83*min(1.,max(0.,s.togo/8))
    rgb *= min(1.,.12+3*f.energy)*(.39 if grey else dim*s.light)
