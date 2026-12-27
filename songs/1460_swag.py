"""Swag. A khaki bedroll with two oxblood belts swings down the front,
bounces along the ground and kicks up ochre dust. The lead tugs on the brass
buckles. The first drop pops the belts and sends a mustard and plum blanket
over the floor, up the back and across the roof. The bass folds checks into
pleats and the break flicks the loose corners. Later it tears into two strips
unwinding in opposite directions. In the lull it's rolled up again."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "Swag", "artist": "DC Breaks", "bpm": 174.0, "seconds": 311}
SWATCHES = {"canvas":"#b2b44e", "strap":"#a52a0b", "dust":"#ff7311",
            "brass":"#fff3a2", "check":"#ffb400", "plum":"#ad0c85"}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Unfold the front into a continuous length, zero at the bottom centre.
    u = np.where(cube.posts, 1+.5*y,np.where(y<0, .5*np.abs(x), 2-.5*np.abs(x)))
    front = (z>.78)
    tape = np.where(x>0,u,-u)
    # Side view of the lining. Its leading edge turns three corners.
    side = np.where(cube.posts,np.where(z<0,1.5+.5*y,3.5-.5*y),
                    np.where(y<0,.5-.5*z,2.5+.5*z))
    side = np.where((np.abs(x)<.78),np.rint(side),side)
    return dict(a=a, score=Score(), hero=Hero("lead",320,1070), bass=Hero("bass",55,235),
                tape=tape.astype(np.float32), front=front, side=side.astype(np.float32),
                warp=np.where(np.abs(x)<.78,x,np.where(cube.posts,y,z)).astype(np.float32),
                lane=a.lane.astype(np.float32), t=0., drop=0, base=0, kick=9., snap=9.,
                pluck=9., buckle=1, fold=0., crease=0., swing=0., low=0., twist=1)


def paint(rgb,col,w):
    j=np.flatnonzero(w>.012)
    rgb[j] += col*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1070), bass=Hero("bass",55,235), kick=9.,snap=9.,
                 base=0,drop=0,pluck=9.,fold=0.,crease=0.,swing=0.,low=0.)
    a,h,b = v["a"],v["hero"],v["bass"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    v["t"]+=dt
    if s.drop:
        v.update(base=e.beats,drop=s.drops,swing=0.,fold=0.,crease=0.)
    n=e.beats-v["base"]
    reverse=(n//8)%2
    twin=v["drop"]%2==0 and v["drop"]>0
    pleat=(n//16+int(twin))%2
    act=(s.scene+v["drop"])%3
    slam=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,slam)
    play=min(1.,.26+3*f.energy)
    strong=max(slam, min(1.,s.storm*1.55)) if s.drops else 0.
    opened=strong>.48 and s.calm<5
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    v["pluck"]+=dt
    if h.note:
        v["buckle"]*=-1
        v["pluck"]=0.
    if b.note:
        v["fold"]+=(-1 if reverse else 1)*(.29+.48*b.pitch)
    if e.snap:
        v["twist"]*=-1
    v["crease"]+=(v["fold"]-v["crease"])*(1-np.exp(-dt/.11))
    v["low"]+=(min(1.,b.level*1.32)-v["low"])*(1-np.exp(-dt/.12))
    low,k,snap=v["low"],v["kick"],v["snap"]
    tug=max(h.level*.65,np.exp(-v["pluck"]/.38))
    flick=np.exp(-snap/.47)
    t,front,u=v["t"],v["front"],v["tape"]
    x,y,z=a.x,a.y,a.z
    along=v["side"]
    if opened:
        # The loose hem is thrown across the floor. The second belt catches
        # the other end on the return, peeling the two halves apart.
        speed=1.18 if twin else .83
        rolled=along if not twin else np.where(x>0,along,4-along)
        reach=.29+s.since*speed
        reveal=rolled<reach
        crease=v["crease"]
        wave=.18*np.sin(3.14*(along-.5*t)) if act==2 else 0.
        weft=v["warp"]
        cell=(weft if not pleat else np.abs(weft)-.4)*(2.5 if act!=0 else 3.5)
        cell=cell+crease+wave+.55*flick*np.sign(x)*v["twist"]
        # Two unequal colours woven through the truss runs. Leave the
        # space between checks black, particularly at the fold.
        across=(v["lane"]>.52)
        warp=np.floor(cell).astype(int)
        plum=((warp+across+reverse)%2==1)
        edge=np.abs(cell-warp-.5)
        gap=.225+.076*low+.058*slam
        # One corner is lifted by the snare, the opposite one by the bass.
        bank=np.sin(3.14*(along-.5*weft)+1.57*int(n//2)+crease)
        show=front | ((bank>.49-.32*slam)&(np.abs(x)>.72))
        cloth=show & reveal & (edge<gap)
        weight=np.where(front,.80,.44)*(.62+.33*go+.22*slam)
        paint(rgb,c["check"],cloth*(~plum)*weight)
        paint(rgb,c["plum"],cloth*plum*weight*1.14)
        if reach<4.3:
            lip=np.abs(rolled-reach)
            paint(rgb,c["canvas"],(lip<.32)*(.83-.65*lip))
            paint(rgb,c["brass"],(lip<.072)*.88)
        # A toothed fold opens and closes across the front. Each low note
        # moves its centre. The roll now rides on that moving ridge.
        v["swing"]+=dt*(.25+.32*low)
        centre=1.64*np.sin(v["swing"]+crease*.44)
        if s.since < 1.6:
            # The two brass buckles fly up the posts leaving the first
            # stretch of checked lining exposed between them.
            centre=np.sign(u)*(.66+1.18*min(1.,s.since/.97))
        elif twin:
            centre=np.sign(u)*abs(centre)
        length=.20+.13*low
    else:
        # First a suspended roll. Each eight beats it swings down the other
        # post, compresses on landing, and rocks on its two straps.
        v["swing"]+=dt*(.66+.34*go)
        phase=v["swing"]%8
        down=min(1.,phase/3.4)**2
        hop=max(0.,phase-3.4)
        bounce=abs(np.sin(hop*4))*np.exp(-hop*1.25)
        centre=(1 if int(v["swing"]//8)%2 else -1)*(2*(1-down)+.62*bounce)
        centre+=.18*np.sin(t*1.12)*low
        length=.51+.14*low+.09*e.thump
        # Loose straps still hang from the beam when the pack comes down.
        strap=(np.abs(np.abs(x)-.52)<.125)&(y>.78)&front
        paint(rgb,c["strap"],strap*(.49+.28*tug))
        if hop<1.8 and phase>=3.4:
            dust=(y<-.71+.48*bounce)&(a.grain>.43+hop*.26)
            paint(rgb,c["dust"],dust*np.exp(-hop)*.92)
    d=u-centre
    d-=4*np.rint(d*.25)
    body=(np.abs(d)<length)&front
    band=np.abs(np.abs(d)-length*(.55+.18*tug))
    belt=band<.092
    rgb[body]*=.08
    paint(rgb,c["canvas"],body*(band>.119)*(.58+.29*low+.12*e.thump))
    paint(rgb,c["strap"],body*belt*.92)
    buckle=body & (band<.052) & (np.sign(d)==v["buckle"])
    # Kick lifts two heaps of dust up the posts. Snap pulls the top two
    # corners in opposite directions and flings a loose end across the rail.
    dust=np.abs(along-(.30+1.82*k))
    paint(rgb,c["dust"],(dust<.31)*(a.grain>.46)*go*max(0.,1-k*.79))
    heel=np.abs(np.abs(u)-.92*min(1.,k*1.76))
    paint(rgb,c["dust"],(heel<.19)*front*(.29+.65*go)*max(0.,1-k))
    rip=np.abs(u*v["twist"]-1.08-snap*1.93)
    rip=np.minimum(rip,4-rip) if snap<1.4 else rip
    paint(rgb,c["brass"],(rip<.29)*front*flick*(.37+.75*go))
    paint(rgb,c["plum"] if opened else c["strap"],(y>.76)*(np.abs(x)>.71)*flick*go*.67)
    if not opened:
        # Compressed canvas stacked in folds under the pack.
        hem=(y<-.79)&(np.cos(11*v["warp"]+2.7*v["crease"]+v["lane"]*3)>.12)
        paint(rgb,c["canvas"],hem*(.28+.48*go)*(.62+.38*low))
    rgb*=s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(.86+.29*slam)*(1-.20*tug)
    paint(rgb,c["brass"],buckle*(.52+.78*tug)*s.hero_light)
    rgb*=play
