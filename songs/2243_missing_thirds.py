"""Sweet Nothing. A bruised rose line over the audience loses its middle
third, then the middle of each surviving piece, all the way down to dust.
Each breath of Florence's voice catches on the edges of the cuts. At the
drop all the rose goes out and she sings the absences in pearl. The next
negative develops from the bottom up, the last one from the outside in."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Sweet Nothing (feat. Florence Welch)", "artist": "Calvin Harris, Florence Welch",
        "bpm": 128.0, "seconds": 213}
SWATCHES = {"rose":"#f7116b","bruise":"#821350","pearl":"#fff2ff","ghost":"#b68aff"}
KNOBS = {"cuts": Knob(0.,-2.,2.), "breath": Knob(1.,.35,1.65)}
PADS = {"negative": Pad("toggle","pearl"), "crumble": Pad("fire","rose")}


def cuts(x):
    # Generation in which each point disappears, and its distance from
    # the closer lip of that cut. Later generations never cut a hole twice.
    gone=np.full(x.shape,6,np.int8)
    lip=[]
    for level in range(1,6):
        cell=(x*3**(level-1))%1
        gap=abs(cell-.5)-1/6
        lip.append(np.where(gone==6,gap,3.).astype('f'))
        gone[(gap<0)&(gone==6)]=level
    return gone,lip


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype('f').T
    cross=cube.rails & (abs(x)<abs(z))
    face=np.flatnonzero((cross | cube.posts) & (z>0))
    u=np.clip(.5+.647*np.where(cube.posts[face],y[face],x[face]),0.,.99999)
    side=np.flatnonzero(cube.rails & ~cross)
    depth=np.clip(.5-.647*z[side],0.,.99999)
    corner=np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",300,990),face=face,u=u,
                post=cube.posts[face],left=x[face]<0,top=y[face]>0,
                gone=cuts(u),side=side,depth=depth,recede=cuts(depth)[0],
                ceiling=y[side]>0,positive=x[side]>0,frame=corner,
                diagonal=cube.diagonals[corner],above=y[corner]>0,plus=x[corner]>0,
                time=0.,start=0,drop=0,note=99.,hit=99.,slap=99.,crumble=99.,
                pitch=.4,which=0,weight=0.,voice=0.)


def ink(rgb,i,tone,v):
    j=np.flatnonzero(v>.008)
    rgb[i[j]]+=tone*v[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,990),time=0.,start=0,drop=0,note=99.,hit=99.,
                 slap=99.,crumble=99.,weight=0.,voice=0.,which=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["hit"]=0. if e.kick or s.drop else v["hit"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    v["crumble"]=0. if f.pad["crumble"].pressed else v["crumble"]+b
    v["note"]+=b
    if h.note or (h.on and v["note"]>.35 and abs(v["pitch"]-h.pitch)>.19):
        v.update(note=0.,pitch=h.pitch,which=(v["which"]+1)%4)
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                          for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    v["weight"]+=(e.rumble-v["weight"])*(1-np.exp(-b/.16))
    v["voice"]+=(h.level-v["voice"])*(1-np.exp(-b/.17))
    low,t,k,slap=v["weight"],v["time"],v["hit"],v["slap"]
    n=e.beats-v["start"]
    opening=min(1.,max(0.,(t-4)/3)) if not v["drop"] else 1.
    burst=max(0.,min(1.,10-s.since))
    force=max(s.drive,burst)
    inverse=bool(burst or (v["drop"] and s.storm>.67 and s.calm<3)) ^ f.pad["negative"].active
    # A new page every eight bars. The score's countdown keeps removing
    # thirds right through the build, even when the beat has gone.
    level=1+n//8%4
    if not v["drop"] and t<6:
        level=0
    if s.togo<32:
        level=1+int((32-s.togo)/8)
    if inverse:
        level=(3,2,4,1)[n//8%4]
    if v["crumble"]<4:
        level=1+int(v["crumble"])
    level=max(int(inverse),min(5,level+round(f.knob["cuts"])))
    note=max(v["voice"],np.exp(-v["note"]/.51))
    reach=f.knob["breath"]*(.035+.106*note)
    accent=min(1.,max(0.,1-v["note"]/.46))
    i,u=v["face"],v["u"]
    gone,lips=v["gone"]
    post,top,left=v["post"],v["top"],v["left"]
    bar=~post & top
    foot=~post & ~top
    mirror=n//8%2
    # Each kick closes up the broken floor from its ends. Each clap
    # sends the two loose brackets racing through the vertical lines.
    x=abs(u-.5)*2
    close=abs(x-(1-min(1.,k*1.65)))
    ball=abs(np.where(left^bool(mirror),1-u,u)-min(1.,slap*1.34))
    bracket=(ball<.17)&post&(slap<.78)
    stomp=(close<.28)&foot&(k<.73)
    # Bass drags the vertical scraps outwards from a different fold
    # on alternate phrases. Horizontal strokes remain readable above.
    pivot=.23+.54*low
    stretch=np.where(left ^ bool(n//16%2),u,1-u) if s.scene%2 else x
    openwork=(stretch<pivot) & post
    held=(gone>level)
    active=bar | (opening*(.38+.62*force)>.3)&(foot|openwork)
    if inverse:
        # First all the missing thirds. Then the same negative in strips:
        # one exposed from below and the other developing from both ends.
        holes=~held
        if v["drop"]==2:
            expose=np.where(post,u,np.where(top,1.,0.))
        elif v["drop"]>=3:
            expose=1-x
        else:
            expose=np.where(post,abs(u-.5)*2,0.)
        show=(expose<min(1.,.28+s.since*.89))
        # Cut a travelling slit inside the negative, without spilling
        # onto any rose. The last drop splits all four strokes in two.
        centre=gone==1
        gap=abs(u-.5)
        if v["drop"]>=3:
            seam=abs(gap-.14*min(1.,k*1.6))<.038
        else:
            seam=np.where(post,ball<.095,close<.15)
        blink=seam & centre & np.where(post,slap<.74,k<.76)
        fill=holes & show & ~blink
        breath=.37+.24*note+.21*burst
        ink(rgb,i,c["ghost"],fill*(gone>1)*breath)
        ink(rgb,i,c["pearl"],fill*(gone==1)*(breath+.11*accent))
        ink(rgb,i,c["pearl"],fill*(openwork|stomp|bracket)*force*.48)
    else:
        # The one unbroken line. Small high notes gild the outside of
        # the finer cuts while long low ones hang on the middle pair.
        ink(rgb,i,c["rose"],held*active*(.57+.23*force))
        ink(rgb,i,c["bruise"],held*post*~openwork*opening*(.44+.43*low))
        ink(rgb,i,c["rose"],(stomp|bracket)*force*.92)
    # Discarded pieces lie in pairs down the sides. Bass squeezes them
    # together, a clap skims one bank, and a kick makes the other fall.
    j,a=v["side"],v["depth"]
    upper=v["ceiling"]
    segments=v["recede"]
    offset=(v["positive"]==bool(n//8%2))
    echo=((a<(.26+.56*low)) & (segments>max(1,level-1)) & offset)
    q=np.where(upper,slap,k)
    flakes=(abs(a-1.3*q)<.15)&(q<.85)
    colour=c["ghost"] if inverse else c["rose"]
    ink(rgb,j,colour,echo*force*(.45+.37*low))
    ink(rgb,j,colour,flakes*force*.93)
    if burst:
        ink(rgb,j,c["pearl"],(segments==1)*burst*.75)
    # Corners are the folds. A pulse alternates outline and cross.
    j=v["frame"]
    edge=v["diagonal"] ^ bool(n//8%2)
    reply=v["plus"] ^ v["above"] ^ bool(n//2%2)
    latch=(reply & edge) | (~edge & (v["above"]==bool(v["which"]%2)))
    ink(rgb,j,colour,latch*opening*(.29+.45*force+.15*e.thump))
    ink(rgb,j,c["pearl"],(~latch)*edge*burst*.69)
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # One sharp call per syllable, always on the audience side. At
    # full voice one pair of cuts answers the one along the headline.
    tier=1+min(max(0,level-1),int(v["pitch"]*3))
    outside=lips[tier-1]
    answer=bar | (post & (left==bool(v["which"]%2))) | (foot & (v["which"]==3))
    if inverse:
        response=(outside<0)&(outside>-reach)&answer
    else:
        response=(outside>=0)&(outside<reach)&answer&held
    ink(rgb,i,c["pearl"],response*(.33+.44*note+.39*accent)*s.hero_light)
    if opening<1.:
        # The first breath is a single cut in the dark above the crowd.
        rgb[i[~bar]]*=opening
        rgb[v["side"]]*=opening
        rgb[v["frame"]]*=opening
    rgb*=min(1.,.16+4*f.energy)
