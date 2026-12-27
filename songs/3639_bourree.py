"""A dancing master's pen. Two strokes come up the floor from the back,
leaving hooked step marks on the page. The dancers slip a step ahead, then
give right hands at the top left corner and turn round each other.
Bourrée II is a single silver flute with a shadow. Da capo puts both feet
exactly on the ruled lines, and the dancers bow at the foot of the page.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Suite for Orchestra No. 2 in B Minor, BWV 1067: Bourrée I & II",
        "artist": "Johann Sebastian Bach, Ton Koopman, Amsterdam Baroque Orchestra",
        "bpm": 118.52, "seconds": 103}
SWATCHES = {"ink": "#bd580d", "gilt": "#ffa12b", "paper": "#ffebbc",
            "silver": "#b8cddd", "wash": "#607c96"}
KNOBS = {"stride": Knob(1.,.5,1.7), "quill": Knob(1.,.6,1.45)}
PADS = {"hands": Pad("fire","paper"), "flute": Pad("hold","silver")}


def setup(cube):
    # The page is folded in two. A path round the front cover and a
    # second round the floor share the binding along the bottom.
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    books=[]
    for v,depth in ((y,z),(z,-y)):
        i=np.flatnonzero(depth>.765)
        a,t=x[i],v[i]
        # 0 at the centre of the binding, 0.5 at the right foot
        angle=np.arctan2(a,-t)*(2/np.pi)
        if len(books):
            angle=2-angle
        books.append((i,angle,(depth[i]>.90),cube.diagonals[i],cube.corners[i]))
    margin=np.flatnonzero((cube.posts & (z<0)) | (cube.rails & (y>0) & (abs(z)<.767)))
    return dict(margin=margin, column=np.where(cube.posts[margin],1.5-y[margin]*.5,.5-z[margin]*.5),
                verso=x[margin]>0, score=Score(fade=False),hero=Hero("lead",390,980),books=books,
                step=0., time=0., last=9., pitch=.5, turn=100., lift=9., heel=9.,
                mark=[], foot=1, flute=0., trail=0., response=0.)


def delta(u):
    return u-4*np.floor((u+2)*.25)


def draw(rgb,i,tone,alpha):
    use=np.flatnonzero(alpha>.008)
    rgb[i[use]]+=tone*alpha[use,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",390,980), mark=[], time=0., step=0., turn=100.,
                 last=9., lift=9., heel=9., flute=0., response=0., trail=0.)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    a["time"]+=dt
    a["turn"]+=dt
    a["heel"]=0. if e.kick else a["heel"]+dt
    a["lift"]=0. if e.snap else a["lift"]+dt
    a["last"]+=dt
    if s.drop or f.pad["hands"].pressed:
        a.update(turn=0.,mark=[],step=0.,foot=1)
    turn=a["turn"]
    grand=min(1.,max(0.,(13-turn)/4))
    if 32<=turn<40 and s.storm>.5:
        grand=max(grand,.82*np.sin(np.pi*(turn-32)/8))
    left=999
    solo=s.calm>9 and s.drops>0
    reprise=False
    if f.track and f.track.remaining is not None:
        left=f.track.remaining/s.span
        reprise=left<56
        if f.track.phrase:
            solo=not reprise and any(p.kind=="bridge" and p.time<=f.track.elapsed for p in f.track.phrases)
    solo=solo or f.pad["flute"].held
    a["flute"]+=(float(solo)-a["flute"])*(1-np.exp(-dt/1.2))
    flute=a["flute"]
    passby=e.beats//8
    # A step has a small pickup and a long glide. The new ornament is
    # engraved where the moving pen really was when the attack arrived.
    new=h.note or (h.on and abs(h.pitch-a["pitch"])>.115 and a["last"]>.21)
    if new:
        a.update(last=0.,pitch=h.pitch,foot=-a["foot"])
        a["response"]+=.064*(1-flute*.5)
    hop=a["response"]*(1-np.exp(-dt/.15))
    a["response"]-=hop
    pace=(.195,.24,.155,.28)[passby%4]
    step=(dt*(pace+.065*e.rumble)*(1-.44*flute)+hop)*f.knob["stride"]
    a["step"]+=step
    a["trail"]+=dt*(.24+.09*e.rumble)+.45*hop
    tempo=a["time"]
    stride=a["step"]
    if reprise and f.track.bar is not None and not solo:
        stride=((f.track.bar-1)*4+(f.track.beat or 1)-1+f.audio.beat)*.25*f.knob["stride"]
    swing=.072*np.sin(np.pi*tempo/2)*(not reprise)
    # At the chorus the axis of reflection moves from the middle of
    # the page to the dancers' joined hands. One circles under the other.
    centre=-1.5 if turn<16 else 0.
    if turn<16:
        stride=turn*.42*f.knob["stride"]
    elif passby%4==2 and not reprise:
        centre=.5*np.sin(tempo*np.pi/4)
    ends=[centre+sign*stride+swing for sign in (1,-1)]
    bow=min(1.,max(0.,(5-left)/1.4))
    if bow:
        for j,sign in enumerate((1,-1)):
            foot=sign*(.49+.3*min(1.,left/3)+.11*np.cos(left*np.pi))
            ends[j]+=bow*delta(foot-ends[j])
    if new:
        a["mark"]=a["mark"][-7:]+[[0.,ends[a["foot"]>0],a["pitch"],a["foot"]]]
    for m in a["mark"]:
        m[0]+=dt
    a["mark"]=[m for m in a["mark"] if m[0]<3.2]
    # Sepia on the inner rods, pale paper just beside it, and a broad
    # hook through all the strips at the head of the stroke.
    ink=c["ink"]*(1-flute)+c["wash"]*flute
    paper=c["paper"]*(1-flute)+c["silver"]*flute
    attack=max(h.level,np.exp(-4*a["last"]))
    weight=.64+.23*s.drive+.23*grand
    for page,(i,u,outer,lace,corner) in enumerate(a["books"]):
        ground=page==1
        alpha=(.69+.24*grand)*(1-.75*bow) if ground else 1.
        for j,sign in enumerate((1,-1)):
            at=sign*(2-a["trail"]) if ground else ends[j]
            d=delta((at-u)*sign*(-1 if ground else 1))
            length=(.76+.39*e.rumble+.30*grand)*f.knob["quill"]*(1-.34*flute)
            power=alpha*weight*(1-.79*flute*j)
            stroke=(d>.045)&(d<length)&~lace
            taper=np.clip(1.14-d/length,0,1)
            draw(rgb,i,ink,stroke*taper*power*(1-.55*outer))
            draw(rgb,i,paper,stroke*outer*taper*power*(.31+.14*grand))
            nib=abs(d)<(.092+.07*attack+.035*grand)*f.knob["quill"]
            draw(rgb,i,paper,nib*power*(.54+.37*attack+.11*grand))
            # The continuo stamps a broad heel into the floor.
            if ground:
                heel=abs(d-.15+.86*a["heel"])<.17
                draw(rgb,i,c["gilt"],heel*max(0.,1-a["heel"])*(.54+.36*s.drive))
            else:
                # A sharp accent flicks out past the pen, then folds back.
                curl=.51*np.sin(np.pi*min(1.,a["lift"]))
                draw(rgb,i,c["gilt"],(abs(d+curl)<.13)*max(0.,1-a["lift"])*power)
        if not ground:
            for age,pos,pitch,foot in a["mark"]:
                dist=delta(u-pos)*foot
                barb=(dist>-.036)&(dist<.065+.09*pitch)&(outer==(foot>0))
                draw(rgb,i,paper if age<.42 else ink,barb*np.exp(-age/1.36)*(.98-.47*flute))
            # A handkerchief left at the meeting place, pleated at each
            # crossing. The alternating lacing keeps the corners distinct.
            if grand:
                knot=abs(delta(u-centre))<.21+.12*e.thump
                draw(rgb,i,c["gilt"],knot*grand*(.36+.45*lace))
                draw(rgb,i,ink,corner*(lace==(u>0))*grand*.72)
    # The previous steps stay in the margin as two columns of notation.
    # On the return, read them up the page in the opposite order.
    j=a["margin"]
    line=a["column"] if not reprise else 2-a["column"]
    tick=(line*4).astype(int).clip(0,7)
    cell=line*4-tick
    lengths=np.zeros(8,np.float32)
    feet=np.zeros(8,bool)
    for n,(age,pos,pitch,foot) in enumerate(reversed(a["mark"])):
        lengths[n]=.24+.41*pitch
        feet[n]=foot>0
    match=feet[tick]==a["verso"]
    written=(cell<lengths[tick]) & (match | (cell<.125))
    rule=(cell>.84)&(cell<.91)
    draw(rgb,j,ink,(written | rule)*(.49+.22*e.rumble+.15*grand)*(1-.54*flute)*(1-bow))
    draw(rgb,j,paper,(cell<.12)*written*(.43+.28*attack)*(1-bow))
    # A calligrapher's downstroke has a warm edge even when two nibs meet.
    np.minimum(rgb, (.98,.76,.60+.24*flute), out=rgb)
    rgb*=s.light*(.45+.55*min(1.,max(0.,s.togo/8)))*min(1.,.18+3*f.energy)
