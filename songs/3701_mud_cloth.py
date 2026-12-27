"""Yamore. Two reed pens work from opposite sides of a length of yellow
cotton. The low voice paints around little ladders, the high one around teeth.
A kick pulls the fabric, a slap stamps a cross, and each voice leaves a row
of its own marks. On the drop a river strips away the dark paste, revealing
bone-white zigzags. Each rinse folds the cloth in a different direction."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Topic - Yamore", "artist": "MoBlack", "bpm": 120.0, "seconds": 341}
SWATCHES = {"cloth": "#ffb016", "mud": "#a1350b", "bone": "#ffeaca", "reed": "#ff6410"}
KNOBS = {"weave": Knob(1., .52, 1.45), "pull": Knob(1., 0., 2.2)}
PADS = {"rinse": Pad("fire","bone"), "negative": Pad("toggle","cloth")}


def setup(cube):
    x,y,z=(cube.xyz/1.30).T
    side=cube.rails & (abs(x)>abs(z))
    # A band four half-edges long for each singer. Offset the four
    # longitudinal rods to weave small chevrons across the truss.
    path=np.where(abs(y)>abs(x),np.where(y>0,abs(x),4-abs(x)),2-y)
    cross=np.maximum(abs(x),abs(y))
    rod=(cross> .92).astype('f')+(abs(z)>.92).astype('f')
    faces=[]
    for right in (False,True):
        half=(x>0)==right
        m=np.flatnonzero(half & ~side & (z>0))
        a=np.flatnonzero(half & side)
        r=np.flatnonzero(half & ~side & (z<0))
        faces.append((m,path[m],rod[m],cube.corners[m],cube.diagonals[m],
                      a,(1-z[a])*.5,y[a]>0,r,path[r],rod[r]))
    return dict(score=Score(),voices=[Hero("voice",292,445),Hero("voice",480,875)],
                faces=faces,step=[0,6],age=[9.,9.],dye=np.zeros((2,12),'f'),
                wet=9.,stamp=9.,tug=9.,slip=0.,low=0.,t=0.,start=0,turn=0,hand=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voices=[Hero("voice",292,445),Hero("voice",480,875)],age=[9.,9.],
                 wet=9.,stamp=9.,tug=9.,slip=0.,low=0.,start=0,turn=0)
        v["dye"][:]=0.
    low,high=v["voices"]
    s=v["score"].follow(f,low)
    e,b=s.ear,f.dt/s.span
    high.hear(f.audio,e,f.dt,s.span)
    v["t"]+=b
    if s.drop:
        v.update(start=e.beats, turn=s.drops-1)
        if f.track and getattr(f.track,"phrases",None) and f.track.elapsed is not None:
            v["turn"]=max(0,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+s.span*.3)-1)
    rinse=s.drop or f.pad["rinse"].pressed
    if rinse:
        v["dye"][:]=1.
    v["wet"]=0. if rinse else v["wet"]+b
    v["stamp"]=0. if e.snap else v["stamp"]+b
    v["tug"]=0. if e.kick or rinse else v["tug"]+b
    if e.snap:
        v["hand"]^=1
    wet=v["wet"]
    surge=np.clip((12-wet)/4,0,1)
    go=max(s.drive,surge)
    n=e.beats-v["start"]
    flip=n//8%2
    doubled=n//16%2
    pattern=(s.scene+v["turn"])%3
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.17))
    bass=v["low"]
    v["slip"]+=b*(.023+.15*bass*go)
    v["dye"]*=np.exp(-b/9)
    fade=s.light*(.19+.81*np.clip(s.togo/8,0,1))
    for j,(m,d,rod,corner,diag,a,z,roof,r,back,weft) in enumerate(v["faces"]):
        h=v["voices"][j]
        direction=1 if j==flip else -1
        v["age"][j]+=b
        if h.note:
            v["age"][j]=0.
            v["step"][j]=(v["step"][j]+direction*(1+int(h.pitch>.64)))%12
            v["dye"][j,v["step"][j]]=1.
        call=max(np.exp(-v["age"][j]/.46),.86*h.level)
        # The pens travel in opposite directions and stop on the cloth.
        # A kick tugs the entire weave down, springing back under tension.
        k=v["tug"]
        pull=(.32*np.sin(5.8*k)*np.exp(-2.3*k)*go*f.knob["pull"] if k<2 else 0.)
        u=d-pull+.069*np.sin(v["t"]*.64+j*3)
        cell=np.clip((u*3).astype(int),0,11)
        mark=v["dye"][j,cell]
        tip=(v["step"][j]+.5)/3
        pen=abs(u-tip)
        nib=np.clip((.115+.19*call-pen)*24,0,1)
        # Three motifs. The brown negative space follows the pen. An
        # unpainted patch is yellow until the water passes over it.
        kind=(pattern+j+flip)%3
        freq=(1.45,1.87,1.14)[kind]
        warp=(u*freq+direction*v["slip"])
        if kind==0:
            warp+=.22*abs(rod-1)
        elif kind==1:
            warp+=.24*rod
        else:
            warp+=.39*(rod==1)
        edge=abs(warp-np.rint(warp))
        width=(.135+.074*bass+.043*surge)*f.knob["weave"]
        figure=np.clip((width-edge)*30+.5,0,1)
        if f.pad["negative"].active:
            figure=1-figure
        # Crossed laces are stamps, switching diagonals with the clap.
        selected=(d<2)==(v["hand"]==j)
        stamp=max(0,1-v["stamp"]*1.6)
        figure=np.where(corner,diag*(.07+.14*go+.75*stamp*selected+.35*selected+.3*surge),figure)
        # The first flood drops straight down, the next lifts from the hem,
        # then water runs from the centre out or in successive folds.
        course=(d,4-d,abs(d-2)*2,4-abs(d-2)*2,d+.6*j)[v["turn"]%5]
        gap=course-(wet*1.33+.48)+.09*rod
        crest=np.clip((.56-abs(gap))*8,0,1) if wet<4 else 0.
        rinsed=max(.76*s.storm if s.drops else 0.,surge)*(gap<.16)
        # The blank part of the cloth rolls up to the working edge.
        # In a break the second hand has only its pen and a little cloth.
        folded=.94+.61*np.cos(.38*v["t"]+j*2.5)+.44*go
        if not s.drops:
            folded*=.45+.55*min(1,v["t"]/42)
        show=np.clip((u-folded)*7,0,1)
        if doubled:
            show=np.clip((4-u-folded)*7,0,1)
        show=np.maximum(show,max(surge,.83*e.lift))
        figure*=show
        light=figure*(.32+.35*go+.26*surge+.24*mark)
        earth=(edge>.32)&(edge<.46)&(~corner)
        mud=earth*mark*(.46+.37*go)*show
        gold=light*(1-rinsed)
        bone=light*rinsed*.83+crest*.91
        # Clear a black mouth in the pattern for the reed's bright cut.
        shade=np.clip((pen-.24-.18*call)*16,0,1)
        for channel in range(3):
            ink=gold*c["cloth"][channel]+bone*c["bone"][channel]+mud*c["mud"][channel]
            rgb[m,channel]+=(ink*shade+crest*.68*(1-shade)*c["bone"][channel])*fade
            rgb[m,channel]+=nib*s.hero_light*((.38+.82*call)*c["reed"][channel]+.31*call*c["bone"][channel])
        # Stitched selvages. Bass feeds the lower spool, the backbeat sends
        # a shuttle sharply across the roof and the hats pick out its knots.
        pick=abs(z*4+.25*flip-np.rint(z*4+.25*flip))
        fringe=(~roof)&(pick<.14)&(z<.22+.57*bass)
        shuttle=(abs(z-(v["stamp"]*1.38 if j==v["hand"] else 1-v["stamp"]*1.38))<.22)&roof
        hat=max(0,1-abs(f.audio.beat-.5)*5)*min(1,3*e.air)
        rgb[a]+=((shuttle*.72+roof*(pick<.10)*hat)*fade)[:,None]*c["bone"]
        rgb[a]+=((fringe*(.43+.62*bass)+crest_side(z,roof,k,doubled)*go)*fade)[:,None]*c["cloth"]
        # The other end of the roll is visible between the two hands.
        turn=back*.96+.18*weft+v["slip"]+pull
        echo=(abs(turn-np.rint(turn))<.105)&((back>2)==bool(j^doubled))
        rgb[r]+=(echo*(.04+.19*go*bool(s.drops)+.55*surge)*fade)[:,None]*c["mud"]
    # Keep the moving white selvage bright, but soften the repeated
    # high-contrast cuts as the cloth springs back.
    rgb*=min(1.,.16+f.energy*3)*(.85+.15*max(0.,1-wet/3))


def crest_side(z,roof,k,doubled):
    travel=z if not doubled else 1-z
    return (~roof)*np.clip((.23-abs(travel-1.56*k))*15,0,1)
