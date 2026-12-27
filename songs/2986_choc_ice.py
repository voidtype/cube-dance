"""One choc ice in electric blue foil, with a little wooden handle.
Snare tears the crimp, kick tugs the stick, and each high pip takes a
bite with a vanilla rim. The first drop splits the shell lengthwise,
exposing the soft centre. It melts down in the break. The second snaps
it across the middle and the halves slide in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Ice Cream - Vanilla Mix","artist":"Cyantific","bpm":173.99,"seconds":220}
SWATCHES = {"foil":"#00d9ff","fold":"#1045d6","berry":"#e10760","cream":"#fff2bb","stick":"#de8944"}
KNOBS = {"bite size":Knob(1,.5,1.5), "melt":Knob(1,.2,2)}
PADS = {"bite":Pad("fire","cream"),"peel":Pad("hold","foil")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Unroll the front into a pair of half outlines. Zero at the crown,
    # one at the shoulder, three at the heel, four at the stick.
    u=np.where(abs(x)<abs(y),np.where(y>0,abs(x),4-abs(x)),2-y)
    face=np.flatnonzero(z>.79)
    back=np.flatnonzero(z<-.79)
    sides=np.flatnonzero(abs(z)<=.79)
    return dict(hero=Hero("lead",275,765),score=Score(),face=face,back=back,
                sides=sides,x=x,y=y,z=z,u=u,sg=np.sign(x),outer=z>.92, liner=(z<.91)|(cube.corners & ~cube.diagonals),
                chip=cube.rng.random(cube.n).astype(np.float32),t=0.,start=0,round=0,
                bite=9.,mark=.45,hand=1,peel=0.,slap=9.,pull=9.,low=0.,pitch=.5,
                snap=0,breaks=[],hits=0,slide=0.)


def put(rgb,i,col,val):
    j=np.flatnonzero(val>.006)
    rgb[i[j]]+=val[j,None]*col


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,765),start=0,round=0,bite=9.,peel=0.,
                 slap=9.,pull=9.,low=0.,snap=0,breaks=[],hits=0,slide=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    if s.drop:
        v.update(start=e.beats,round=s.drops,breaks=[],hits=0,slide=0.)
        if f.track and f.track.phrase:
            v["round"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.35) or s.drops
    n=e.beats-v["start"]
    split=v["round"]>1
    act=(s.scene+int(split))%4
    impact=min(1.,max(0.,(12-s.since)/4))
    go=max(impact,s.drive)
    open_bar=bool(v["round"]) and (s.storm>.48 or go>.53)
    v["slap"]=0. if e.snap else v["slap"]+b
    v["pull"]=0. if e.kick or s.drop else v["pull"]+b
    if e.snap:
        v["snap"]+=1
    if e.kick:
        v["hits"]+=1
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.17))
    low=v["low"]
    slap,pull=v["slap"],v["pull"]
    v["bite"]+=b
    if h.note or f.pad["bite"].pressed or (h.on and abs(h.pitch-v["pitch"])>.20 and v["bite"]>.28):
        v["hand"]*=-1
        v.update(bite=0.,pitch=h.pitch,mark=.32+2.44*(1-h.pitch))
        v["breaks"]=v["breaks"][-2:]+[(v["hand"],v["mark"],t)]
    # Pull the seam back in quick jerks. Rewrap in the break, with one
    # streak of melting vanilla escaping from the lower edge.
    want=3.18 if open_bar else .38+.28*(v["snap"]%8)
    if f.pad["peel"].held:
        want=3.86
    v["peel"]+=(want-v["peel"])*(1-np.exp(-b/(.14 if want>v["peel"] else 1.55)))
    peel=v["peel"]
    shift=(1-2*(n//8%2))*(.47+.28*low) if v["hits"]%2 else -.28
    v["slide"]+=(shift-v["slide"])*(1-np.exp(-b/.21))
    dim=.23+.77*max(0.,min(1.,s.togo/8))
    i=v["face"]
    u,sg,y,x=v["u"][i],v["sg"][i],v["y"][i],v["x"][i]
    stroke=np.exp(-pull/.46)
    edge=peel+sg*(.28*np.sin(t*.89)+.26*e.crack)
    cut=u-edge
    # The foil puckers where it gathers. The white tear travels right
    # around both shoulders to the stick on a snare.
    pleat=np.cos(13*cut+2.6*sg+v["outer"][i]*.8)
    wrapper=(cut>0)&(u<3.66)&(pleat>.18)
    tear=abs(cut)<.15
    exposed=(cut<-.14)
    bite=abs(u-v["mark"])+1.9*(sg!=v["hand"])
    radius=f.knob["bite size"]*(.32+.19*np.exp(-v["bite"]/.45))
    voice=max(h.level,np.exp(-v["bite"]/.54))
    void=bite<radius
    for hand,mark,when in v["breaks"][:-1]:
        void|=(sg==hand)&(abs(u-mark)<max(0.,.24-.085*(t-when)))
    put(rgb,i,c["foil"],wrapper*(~void)*(.48+.36*e.air+.26*e.crack))

    put(rgb,i,c["foil"],tear*(~void)*(.77+.35*e.crack))
    # A split along the length, then across the waist. A fat off-centre
    # stripe squeezes out of each half. The bar turns every eight bars.
    if not split:
        axis=u if act!=2 else 3.1-u
        centre=1.72+.63*np.sin(t*1.57+sg*(n//16%2)*1.57)
        if impact:
            centre=.41+min(1.7,s.since*1.47)+.42*np.sin(t*1.57)
        meat=abs(axis-centre)
    else:
        axis=abs(u-1.88+sg*v["slide"]*(1 if act!=3 else np.sign(y)))
        meat=abs(axis-(.44+.32*low+.17*np.sin(t*3.14)))
        exposed &= axis>.21
    shell=exposed & (~void) & (u<3.52)
    cream=(meat<(.13+.27*low+.16*impact)) & shell
    fissure=abs(meat-.62-.13*stroke)<.083
    put(rgb,i,c["berry"],shell*(~cream)*(~fissure)*(.52+.36*go+.22*stroke))
    put(rgb,i,c["cream"],cream*(.26+.39*go+.13*impact))
    put(rgb,i,c["foil"],fissure*shell*(.34+.41*low))
    if not open_bar:
        drip=(t*.22*f.knob["melt"]+.32*sg)%1
        put(rgb,i,c["cream"],(abs(u-(1+drip*2))<.13)*(1-drip)*.65)
    # Stick and foil tabs fly apart in response to the low drum.
    handle=(u>3.74-.19*stroke)
    put(rgb,i,c["stick"],handle*(.68+.38*stroke))
    put(rgb,i,c["foil"],(abs(u-3.62+min(1.6,2.2*pull))<.26)*max(0.,1-pull)*go)
    put(rgb,i,c["cream"],(abs(u-.12-3.24*slap)<.23)*max(0.,1-slap)*(.18+.41*go))
    # On the inside strips only the filling is visible. Leave the
    # diagonal stitches intact on the outside of the wrapper.
    rgb[i[v["liner"][i] & (~cream) & (~handle)]]*=.055
    rgb[i[(u>3.13)&(u<3.53)&(~tear)]]*=.07
    # Foil streaming behind, alternating torn corners. At the second
    # break keep only the tabs diagonally opposite one another.
    j=v["sides"]
    z=v["z"][j]
    cross=np.sign(v["x"][j]*v["y"][j])
    strip=abs(z-.21*np.sin(t*1.5+cross)-.37*cross)<.11+.13*low
    keep=np.where(cross==(1-2*(n//8%2)),1.,.24+.52*impact)
    put(rgb,j,c["fold"],strip*keep*(.51+.53*go))
    trail=abs(z-.71+1.64*np.where(v["y"][j]>0,slap,pull))
    put(rgb,j,c["foil"],(trail<.22)*keep*(.42+.17*go))
    put(rgb,j,c["cream"],(v["chip"][j]>.89)*(trail<.6)*e.air)
    j=v["back"]
    piece=v["u"][j]+v["sg"][j]*v["slide"]
    put(rgb,j,c["berry"],(abs(piece-1.72)<.13+.16*low)*go*.46)
    put(rgb,j,c["foil"],(abs(piece-2.75)<.14)*impact*.46)
    rgb*=s.light*dim*(1-.23*h.shine)*(.84+.31*impact)
    # Only the newest bite has a cut face of fresh vanilla.
    rim=(abs(bite-radius-.115)<.115)
    put(rgb,i,c["cream"],rim*s.hero_light*(.39+.88*voice))
    # Keep overlapping cream and foil from flaring when a bite and
    # a drum accent land together. Preserve the colour of each layer.
    peak=np.maximum(np.maximum(rgb[:,0],rgb[:,1]),rgb[:,2])
    rgb*=(min(1.,3.7*f.energy)/np.maximum(1.,peak/.78))[:,None]
