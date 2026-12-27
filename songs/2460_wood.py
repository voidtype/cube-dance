"""There, There. Footsteps with no walker. A low drum leaves a heel and
toe in red litter. The higher tom answers from the other side. Little
pairs of windows slam shut as the sound comes near. The early refrains
catch a foot in the roots, then both legs. When the guitar breaks free
the last footprint sets hard and silver bark runs up to a forked crown."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"There, There","artist":"Radiohead","bpm":126.18,"seconds":322}
SWATCHES = {"litter":"#ed261d","night":"#4734ca","silver":"#babfff",
            "window":"#ffb844","ash":"#6964ad"}
KNOBS = {"boot":Knob(1.,.65,1.65),"gnarl":Knob(1.,.15,1.9)}
PADS = {"knock":Pad("fire","window"),"root":Pad("hold","silver")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    floor=np.flatnonzero(cube.rails & (y<0))
    top=np.flatnonzero(cube.rails & (y>0))
    post=np.flatnonzero(cube.posts)
    joins=np.flatnonzero(cube.corners)
    cross=abs(x)<abs(z)
    floorpos=np.where(cross,x,z)[floor]
    # The three kinds of rod split from one limb at different distances.
    wood=np.where(cross,x,z)[top]
    lane=np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run]=cube.rng.uniform(-1.,1.)
    return dict(score=Score(),voice=Hero("voice",330,795),tom=Hero("bass",100,214),
                guitar=Hero("lead",810,1550),floor=floor,top=top,post=post,joins=joins,
                x=x,y=y,z=z,lane=lane,grain=cube.rng.random(cube.n).astype(np.float32),
                diag=cube.diagonals,ground=floorpos,wood=wood,cross=cross,
                t=0.,prints=[],foot=0,tap=9.,hand=1,shut=9.,snap=9.,sing=9.,
                at=.22,pitch=.5,roots=0.,chapter=0.,knock=9.,rip=9.)


def dab(rgb,i,c,a):
    j=np.flatnonzero(a>.009)
    rgb[i[j]]+=a[j,None]*c


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",330,795),tom=Hero("bass",100,214),
                 guitar=Hero("lead",810,1550),prints=[],t=0.,foot=0,tap=9.,snap=9.,
                 shut=9.,sing=9.,roots=0.,chapter=0,knock=9.,rip=9.)
    h=v["voice"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    tom=v["tom"].hear(f.audio,e,f.dt,s.span)
    g=v["guitar"].hear(f.audio,e,f.dt,s.span)
    v["t"]+=b
    t=v["t"]
    for key in ("tap","shut","snap","sing","knock","rip"):
        v[key]+=b
    if f.pad["knock"].pressed:
        v["knock"]=0.
    if e.snap:
        v["snap"]=0.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["sing"]>.33):
        v.update(sing=0.,pitch=h.pitch,hand=-v["hand"])
    if g.note:
        v["rip"]=0.
    if f.track and f.track.phrase:
        chain=[p.kind for p in f.track.phrases if p.time <= (f.track.elapsed or 0)]
        v["chapter"]=sum(kind=="chorus" and (not j or chain[j-1]!="chorus")
                         for j,kind in enumerate(chain))
    chapter=max(s.drops,v["chapter"])
    final=chapter>=7
    burst=max(0.,min(1.,(10-s.since)/2))
    drive=max(s.drive,burst)
    flip=e.beats//8%2
    act=s.scene%4
    tension=.16+.84*min(1.,max(0.,s.togo/8))
    x,y,z=v["x"],v["y"],v["z"]
    high=tom.note and not e.kick
    trapped=final or f.pad["root"].held
    # The rolling tom is higher than the kick. Keep its intervening hits
    # separate without printing a second foot on the tail of the same thud.
    if (e.kick or high or s.drop) and (v["tap"]>.205 or s.drop):
        v["tap"]=0.
        v["foot"]+=1
        side=-1 if v["foot"]%2 else 1
        if high:
            side=-v["hand"]
        across=(.64,.27,.48,.14)[(v["foot"]//2+act)%4]
        v["prints"]=v["prints"][-3:]+[[0.,side,across,high]]
        if side==v["hand"]:
            v["shut"]=0.
    # Caught by the ankles, then the knees, then swallowed by the wood.
    grow=min(1.,s.since/2.7)
    target=(.24+.09*min(5,chapter))*(.5+.5*grow)*burst
    if trapped:
        target=.28+.72*grow
    if s.drop:
        v["roots"]=.18
    v["roots"]+=(target-v["roots"])*(1-np.exp(-b/(.22 if target else 2.9)))
    root=v["roots"]
    voice=max(.67*h.level,np.exp(-v["sing"]/.5))
    pluck=max(.61*g.level,np.exp(-v["rip"]/.35))

    # Two prints of different weight. A scattering of leaves is pushed
    # sideways on the bass. Only the leading edge of the heel sticks.
    i,u=v["floor"],v["ground"]
    front=z[i]>.8
    trail=np.where(front,1.,np.where(v["cross"][i],0.,.56*(z[i]>-.25)))
    rustle=np.sin(14*u+v["lane"][i]*6+3.1*e.rumble+.87*t)
    debris=(v["grain"][i]<.47)&(rustle>-.12)
    dab(rgb,i,c["litter"],debris*(.41+.57*drive)*trail)
    for footprint in v["prints"]:
        age,side,pos,is_tom=footprint
        footprint[0]+=b
        foot=np.where(front,u*side,np.where(x[i]*side>0,u,-3.))
        middle=pos if not trapped else .54
        roll=min(1.,age*3.)*(.04 if is_tom else .13)
        d=(foot-middle+roll)/f.knob["boot"]
        heel=abs(d-.17)<.072
        toe=abs(d+.065)<.12
        sole=(heel | toe)*min(1.,1.4*np.exp(-age/.68))*trail
        dab(rgb,i,c["window"] if is_tom else c["silver"],sole*(.58+.53*drive))
        if age<.84:
            spray=(abs(abs(d)-age*.91)<.136)*(v["grain"][i]>.32)
            dab(rgb,i,c["litter"],spray*trail*(1-age))
    v["prints"]=[p for p in v["prints"] if p[0]<1.85]
    if burst:
        dab(rgb,i,c["ash"],(abs(u)>.32)*front*burst)

    # Fractures between bark scales. Their pitch differs on each strip.
    i=v["post"]
    lane=v["lane"][i]
    height=(1+y[i])*.5
    near=z[i]>0
    hand=x[i]*v["hand"]>0
    bend=lane*.118*f.knob["gnarl"]
    height1=height+bend*.45+.04*np.sin(19*height+lane*6)
    ridges=(np.sin(24*height1+lane*7+1.9*e.rumble)>-.35)
    shade=np.where(near,1.,.36 if root>.1 else .04)
    trunk=height1<root+.075*e.rumble
    scale=trunk & (ridges | (v["grain"][i]>.82)) & (near | (lane>-.14))
    dab(rgb,i,c["ash"],scale*shade*(.62+.57*drive))
    edge=(abs(height1-root)<.065+.04*pluck)
    dab(rgb,i,c["silver"],edge*shade*min(1.,root*6)*(.81+.48*pluck))
    slit=np.cos(11*height1+lane*4+.32*t)>.21
    dab(rgb,i,c["night"],slit*(~trunk)*shade*(.44+.54*e.rumble))
    # The lash from the snare tears down the bark. In the final passage
    # the guitar answers with an ascending shower of chips.
    if v["snap"]<.92:
        lash=abs(height1-1+1.22*v["snap"])<.14
        dab(rgb,i,c["litter"],lash*shade*(.43+.61*drive)*np.where(hand,1.,.43))
    if trapped:
        chips=(abs(height1-1.65*v["rip"])<.18)&(v["grain"][i]>.24)
        dab(rgb,i,c["silver"],chips*shade*pluck)
    # Canopy. From each knot three separate lengths of branch sprout.
    j,u=v["top"],v["wood"]
    length=.14+.33*e.rumble+.15*pluck+.21*burst+.19*root
    fork=1-abs(u)+v["lane"][j]*.2*f.knob["gnarl"]
    divide=np.sin(17*fork+2*pluck+v["lane"][j]*5)>.01
    front=z[j]>.76
    light=np.where(front,1.,.45*(root+.22*drive)*(z[j]>-.34))
    limb=(fork<length)&divide
    dab(rgb,j,c["night"],limb*light*(.81+.43*drive))
    dab(rgb,j,c["silver"],(abs(fork-length)<.145)*light*(.27+.66*pluck+.28*burst))
    if root>.3:
        dab(rgb,j,c["ash"],limb*light*root)
    j=v["joins"]
    planted=(y[j]<0)&((x[j]>0)==bool(v["foot"]%2))
    tip=(y[j]>0)&(x[j]*v["hand"]>0)
    mask=np.where(z[j]>0,1.,.4*root*v["diag"][j])
    dab(rgb,j,c["litter"],planted*mask*(.27+.72*e.thump)*drive)
    dab(rgb,j,c["silver"],(tip|planted)*v["diag"][j]*mask*(.19+.52*pluck+.41*burst))
    dab(rgb,j,c["ash"],(v["diag"][j] | (y[j]<0))*mask*max(root,burst))
    rgb*=tension*s.light*(1-.18*voice)
    # Windows have two warm panes either side of a black mullion. A knock
    # opens both. One shuts like a shutter when the foot lands underneath.
    v["at"]+=(.23+.52*v["pitch"]-v["at"])*(1-np.exp(-b/.19))
    at=v["at"] if not flip else 1-v["at"]
    dist=abs(height-np.where(hand,at,1-at))
    knock=max(0.,1-v["knock"]/2)
    aperture=max(knock,min(1.,v["shut"]*1.6))*(.082+.074*voice)
    pane=(dist>.019)&(dist<np.where(hand,aperture,.074+.1*knock))
    fade=np.where(hand,1.,.46+.5*knock)*(1-.68*root)
    rgb[i[near & pane]]*=.08
    dab(rgb,i,c["window"],pane*near*fade*(.71+.55*voice)*s.hero_light)
    rgb*=.18+.82*min(1.,f.energy*3.6)
