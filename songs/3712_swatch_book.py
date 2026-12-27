"""Z.B. The carpet salesman keeps tapping examples in his order book.
Moss dots, houndstooth, pinstripe and brick, each turned round the binding
of the left post. Every sub attack drags the pile one notch. In the break
only the binding and a turned back corner remain. At the drop the whole
book falls open, four different carpets unrolling from the floor. Next
time the seams zip together from the far ends instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Z.B.","artist":"Niederflur","bpm":125.0,"seconds":326}
SWATCHES={"moss":"#028241","pile":"#12fe78","chalk":"#d4ffe6"}
KNOBS={"tuft":Knob(1,.55,1.42),"fold":Knob(1,.5,2.)}
PADS={"sample":Pad("fire","pile"),"unroll":Pad("hold","chalk")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    side=abs(x)>abs(z)
    leaves=[]
    # Put the four rods of a truss on alternate picks of the loom.
    for mask,along,selvage in (
            (cube.posts & (z>0)&(x<0),y,x<-.93),
            (cube.rails & ~side & (z>0)&(y>0),x,y>.93),
            (cube.posts & (z>0)&(x>0),-y,x>.93),
            (cube.rails & ~side & (z>0)&(y<0),-x,y<-.93),
            (cube.rails & side & (y<0),z,abs(x)>.93),
            (cube.rails & side & (y>0),z,abs(x)>.93),
            (cube.posts & (z<0),y,abs(x)>.93),
            (cube.rails & ~side & (z<0),x,abs(y)>.93)):
        i=np.flatnonzero(mask)
        u=along[i]
        leaves.append((i,(u-u.min())/(u.max()-u.min()),selvage[i].astype(np.float32),
                       (x[i]>0).astype(np.float32)))
    return dict(score=Score(),hero=Hero("bass",45,186),tap=Hero("lead",300,1090),
                leaves=leaves, corners=np.flatnonzero(cube.corners & (z>0)),
                diag=cube.diagonals, x=x,y=y, clock=0., foot=9., slap=9., last=9.,
                bass=0., pick=0., shift=0., sample=0, page=0, turn=99., start=0,
                spot=.35,knock=9.,pitch=.5,hand=0,slit=0, slot=-1,hat=9., edition=0)


def pattern(u,lane,kind,shift,width):
    # Pattern and contrast yarn. Keep the changes legible at dancefloor distance.
    if kind==0:
        p=6*u+.45*lane+shift
        q=abs(p-np.rint(p))
        return q<.176*width,q<.098*width
    if kind==1:
        p=u*1.5+shift
        a=p-np.floor(p)
        tooth=(a>.34) & (a<.63) & (lane>0)
        return (a<.29*width) | tooth | ((a>.75)&(lane==0)),tooth | (a<.09)
    if kind==2:
        p=u*2.5+shift
        a=abs(p-np.rint(p))
        return (a<.135*width) | (abs(a-.27)<.051*width),abs(a-.27)<.05*width
    p=3*u+.5*lane+shift
    a=p-np.floor(p)
    return a<.51*width,(a<.11*width) | ((lane>0)&(a<.34*width))


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",45,186),tap=Hero("lead",300,1090),clock=0.,foot=9.,
                 slap=9.,last=9.,bass=0.,pick=0.,shift=0.,sample=0,page=0,turn=99.,
                 start=0,knock=9.,slot=-1,hat=9.,edition=0,slit=0,hand=0)
    h,tap=v["hero"],v["tap"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    tap.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,turn=0.,edition=s.drops,shift=0.,pick=0.)
        if f.track and f.track.phrase:
            v["edition"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16*s.span))
    n=e.beats-v["start"]
    mirror=n//8%2
    cross=n//16%2
    if f.pad["sample"].pressed:
        v["sample"]+=1
    page=(n//32+v["sample"]+v["edition"])%4
    if page!=v["page"]:
        v.update(turn=0.,page=page)
    v["turn"]+=b*f.knob["fold"]
    v["clock"]+=b
    v["foot"]=0. if e.kick or s.drop else v["foot"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    if e.snap:
        v["slit"]=1-v["slit"]
    k,slap=v["foot"],v["slap"]
    beat=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    v["hat"]+=b
    slot=int(beat*4)
    if slot!=v["slot"] and slot==2 and e.air>.055:
        v["hat"]=0.
    v["slot"]=slot
    # The low band moves whole tufts, with a short mechanical recoil.
    v["last"]+=b
    if h.note or (h.on and h.level>v["bass"]+.19 and v["last"]>.23):
        v["pick"]+=(-1 if mirror else 1)*(.25 if h.pitch<.38 else .5)
        v["last"]=0.
    v["bass"]+=(h.level-v["bass"])*(1-np.exp(-b/.19))
    v["shift"]+=(v["pick"]-v["shift"])*(1-np.exp(-b/.067))
    knock=max(np.exp(-v["last"]/.38),.66*v["bass"])
    v["knock"]+=b
    if tap.note or (tap.on and abs(tap.pitch-v["pitch"])>.17 and v["knock"]>.25):
        v.update(knock=0.,pitch=tap.pitch,hand=v["hand"]+1)
        v["spot"]=.1+.8*((round(tap.pitch*6)+v["hand"]%2)%7)/6
    wide=max(float(f.pad["unroll"].held),min(1.,max(0.,(12-s.since)/3)))
    drive=max(s.drive,wide)
    second=v["edition"]>=2
    roll=min(1.,s.since/2) if not second else min(1.,s.since/1.5)
    width=f.knob["tuft"]*(.74+.28*knock+.12*wide)
    # The page turns about the left binding. Previous cloth remains on
    # the near side of the crease until the new swatch actually covers it.
    turn=v["turn"]/2
    for j,(i,u,lane,right) in enumerate(v["leaves"]):
        if j>=6 and wide==0 and (j==7 or s.storm<.55):
            continue
        if j>=4 and drive<.23 and not wide:
            continue
        pos=1-u if (cross and j%2) else u
        move=v["shift"]*(-1 if (j%2 and mirror) else 1)
        cloth=(page+(j if wide or j>=4 else 0))%4
        fabric,yarn=pattern(pos,lane,cloth,move,width)
        crease=None
        if turn<1.12 and j<4 and not wide:
            seam=(0.,u,1.,1-u)[j]
            old,edge=pattern(pos,lane,(page-1)%4,move,width)
            fabric=np.where(seam>turn,old,fabric)
            yarn=np.where(seam>turn,edge,yarn)
            if j in (1,3):
                crease=abs(seam-turn)<.105
        if j>=4:
            floor=(j==4)
            show=wide>.01 or (j<7 and (floor or cross or j==6))
            if not show:
                continue
            fabric &= (u>1.-roll if wide and not second else (u<roll if wide else (right==mirror)&(u>.16)))
        elif j==0:
            # Two binding rings and a cloth hinge.
            fabric |= (abs(u-.5)>.34) & (lane>0)
        elif drive<.36:
            fabric &= (u<.38) if j==1 else (u>.7)
        power=(.38+.47*drive+.23*wide) if j<4 else (.31*drive+.57*wide)
        pile=fabric*(.56+.44*knock)
        rgb[i]=c["moss"]*(pile*power*1.3)[:,None]+c["pile"]*((fabric & yarn)*power*.75)[:,None]
        if crease is not None:
            rgb[i[crease]]+=c["chalk"]*.88
        if j==3:
            # The kick thumps the book against the floor. A half-open
            # book lands first on one side, a flat one on both.
            q=abs(u-.5)*2 if cross or wide else (u if mirror else 1-u)
            if k<.73:
                rgb[i[abs(q-1.55*k)<.22]]+=c["pile"]*(1.18-k)
            if wide:
                rgb[i[lane>0]]+=c["pile"]*wide*.61
        if j in (0,2):
            # Clap rips the selvage. A pale tooth goes against the nap.
            q=u if v["slit"] else 1-u
            if slap<.69:
                rgb[i[abs(q-1.6*slap)<.103]]+=c["chalk"]*(.82-slap)
            if wide:
                edge=(1-u if j==0 else u) if not second else abs(u-.5)*2
                travel=(s.since%2)*.5
                rgb[i[abs(edge-travel)<.20]]+=c["pile"]*wide
                rgb[i[abs(edge-travel)<.104]]+=c["chalk"]*wide*.88
        if wide and j==(1 if second else 3):
            # A single pale hem tears across the loose edge as it lands.
            hem=abs(u-.5)*2 if second else u
            rgb[i[abs(hem-(s.since%4)*.25)<.26]]+=c["chalk"]*wide*.95
        if j in (1,5) and v["hat"]<.28:
            thread=np.cos(50*u+3*lane)>.36
            rgb[i[thread]]+=c["chalk"]*min(.85,e.air*3)*max(0.,1-v["hat"]/.28)
    i=v["corners"]
    left=v["x"][i]<0
    low=v["y"][i]<0
    lace=v["diag"][i]
    rgb[i[left & ~lace]]+=c["pile"]*(.36+.52*knock)
    rgb[i[low & lace]]+=c["pile"]*(.14*drive+.76*e.thump)
    rgb[i[lace & (low!=second)]]+=c["chalk"]*wide*.88
    rgb[i[~left & ~lace]]+=c["moss"]*(.82*wide+.57*e.crack)
    rgb*=s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # Salesman's chalk marks the cloth with a dry double tap.
    i,u,_,_=v["leaves"][1 if v["hand"]%3!=2 else 2]
    age=v["knock"]
    point=abs(u-v["spot"])
    amp=max(.18+.71*tap.level,np.exp(-age/.33),.64*np.exp(-abs(age-.36)/.08))
    rgb[i[point<.059+.065*amp]]=c["chalk"]*(amp*s.hero_light)
    rgb*=min(1.,.15+3*f.energy)
