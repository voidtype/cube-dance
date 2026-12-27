"""Life In a Glasshouse. Newsprint half covers the panes. A dark lens with
a gold catchlight follows each syllable through the tears. Outside, brass
bells sway past on the lintel. The loud chorus tears the paper from its
seams. Pairs of curled green fronds unroll over the glass, the last of
the newspaper caught in their veins. Only a watcher remains at the end."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Life In a Glasshouse","artist":"Radiohead","bpm":120.62,"seconds":276}
SWATCHES = {"paper":"#f3cf82","brass":"#ff9b13","leaf":"#17ff42",
            "glass":"#008843","glint":"#fff7cb"}
KNOBS = {"aperture":Knob(1.,.6,1.65),"curl":Knob(1.,.3,1.65)}
PADS = {"peel":Pad("fire","leaf"),"spy":Pad("hold","glint")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # A continuous strip of paper folded round the four corners of the glass.
    i=np.flatnonzero(z>.79)
    theta=np.arctan2(y[i],x[i])
    u=theta*(4/np.pi)
    # Torn edge, and lines of type staggered across the rods of the truss.
    margin=.064*np.sin(29*u)+.11*np.sin(14*u+7*x[i])+.18*(z[i]-.9)
    printline=(np.sin(u*32+15*z[i])>.13)|(z[i]>.965)
    spine=np.maximum(abs(x[i]),abs(y[i]))>.952
    corners=np.flatnonzero(cube.corners)
    depth=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    return dict(score=Score(fade=False), hero=Hero("voice",265,750),horn=Hero("lead",755,1390),
                i=i,u=u,margin=margin,ink=printline,spine=spine,
                x=x,y=y,z=z,depth=depth,corner=corners,diag=cube.diagonals,
                watch=0.,goal=0.,pitch=.5,time=0.,call=9.,tear=9.,kick=9.,
                bell=9.,peel=99.,side=1,mirror=1,growth=0.,passing=-1.)


def add(rgb,i,tone,a):
    j=np.flatnonzero(a>.011)
    rgb[i[j]]+=a[j,None]*tone


def wrap(d):
    return d-8*np.rint(d/8)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",265,750),horn=Hero("lead",755,1390),
                 watch=0.,goal=0.,time=0.,call=9.,tear=9.,kick=9.,bell=9.,
                 peel=99.,growth=0.,side=1,passing=-1.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    horn=v["horn"].hear(f.audio,e,f.dt,s.span)
    v["time"]+=b
    t=v["time"]
    for key in ("call","tear","kick","bell","peel"):
        v[key]+=b
    if s.drop or f.pad["peel"].pressed:
        v.update(peel=0.,growth=1.)
    if e.snap:
        v.update(tear=0.,mirror=-v["mirror"])
    if e.kick:
        v["kick"]=0.
    if horn.note:
        v.update(bell=0.,passing=-v["passing"])
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["call"]>.45):
        # A glance across the room on a new breath, smaller movements within it.
        if v["call"]>1.28 or f.pad["spy"].held:
            v["side"]*=-1
        v.update(call=0.,pitch=h.pitch)
        v["goal"]=(h.pitch-.5)*1.85 if v["side"]>0 else 4-(h.pitch-.5)*1.85
    v["watch"]+=float(wrap(v["goal"]-v["watch"]))*(1-np.exp(-b/.19))
    gaze=v["watch"]+.14*np.sin(.84*t)
    voice=max(h.level,.86*np.exp(-v["call"]/.43))
    breath=max(horn.level,np.exp(-v["bell"]/.68))
    chorus=bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    outro=bool(f.track and f.track.phrase and f.track.phrase.kind=="outro")
    age=v["peel"]
    burst=max(0.,min(1.,(11-age)/3))
    summer=max(burst,float(chorus or (not f.track and s.drops and s.storm>.7)))
    v["growth"]+=(summer-v["growth"])*(1-np.exp(-b/4))
    green=v["growth"]
    drive=max(s.drive,burst)
    dim=.22+.78*min(1.,max(0.,s.togo/8))
    act=s.scene%4
    x,y,z=v["x"],v["y"],v["z"]
    i,u=v["i"],v["u"]
    wind=.28*np.sin(t*.27)+.16*np.sin(t*.51)
    reverse=1 if e.beats//16%2 else -1
    fold=wind+(.48,-.36,1.,-1.28)[act]+reverse*.14*e.rumble
    # Unequal sheets. The kick buckles the lower one, the bass makes it
    # billow. Thin strips of green show along the receding torn edge.
    distance=abs(wrap(u-fold))
    seam=np.minimum(abs(distance-1.93)-.56,abs(distance-3.68)-.34)
    bow=.32*e.rumble+.32*np.exp(-v["kick"]/.38)
    edge=seam+v["margin"]-bow*(y[i]<0)-.08*e.rumble
    paper=(edge<0)&v["ink"]
    ink=(.25+.33*drive+.19*breath)*(1-green)
    add(rgb,i,c["paper"],paper*ink)
    add(rgb,i,c["glass"],(edge>0)*(edge<.24)*(1-green)*(.55+.43*drive))
    add(rgb,i,c["brass"],(abs(edge)<.067)*(.46+.48*drive)*(1-green))
    # The snare rips a line from the top corner and down the facing pane.
    if v["tear"]<1.45:
        g=abs(wrap(u-(1 if v["mirror"]>0 else 3)))-v["tear"]*2.2
        add(rgb,i,c["glint"],(abs(g)<.16)*(.31+.54*drive)*(1-v["tear"]/1.5))
    # Horn bells, wide at the mouth, trailing a slim gold tube.
    centre=2+v["passing"]*(.23+.63*horn.pitch)+wind
    bell=wrap(u-centre)*v["passing"]
    tube=(bell<-.12)&(bell>-.98)&v["spine"]
    flare=abs(bell)<.105+.26*breath
    add(rgb,i,c["brass"],(tube|flare)*(.21+.79*breath))
    add(rgb,i,c["glint"],(abs(bell-.19*breath)<.05)*breath)
    # People leaning against side panes, visible only through the rips.
    j=v["depth"]
    push=.38+.31*np.sin(.42*t+2*y[j])+e.rumble*.32
    behind=abs(z[j]-push)
    add(rgb,j,c["glass"],(behind<.31)*drive*(.65+.34*e.rumble))
    add(rgb,j,c["brass"],(behind<.083)*drive*breath)
    j=v["corner"]
    flash=(x[j]*v["mirror"]>0)&v["diag"][j]&(z[j]>0)
    add(rgb,j,c["brass"],flash*(.23+.75*e.crack)*drive)
    # In the last verse the watchers are leaving. At the break the brass
    # band is still outside, seen only in the slits between the leaves.
    rgb *= (1-.81*green)*(.38 if outro else 1.)
    if green>.02:
        # Two buds open from opposite mitres, unfurling both ways. As the
        # branches straighten their paired leaves go from tiny to broad.
        start=1. if s.drops%2==0 else -1.
        if age>=16:
            start+=((s.scene+e.beats//16)%4)*2
        along=wrap(u-start)
        branch=np.minimum(abs(along),4-abs(along))
        extent=.51+1.48*min(1.,age/2.25) if age<3 else 1.38+.35*e.rumble+.24*np.sin(.5*t)
        tilt=np.sign(along)*np.where(v["spine"],.12,-.085)
        serration=branch*10.2+tilt*9*f.knob["curl"]+.68*np.sin(t+branch*2.)
        leaf=(np.cos(serration)>-.14-.21*burst)&(branch<extent)
        vein=v["spine"]&(branch<extent)
        add(rgb,i,c["leaf"],leaf*green*(.69+.23*e.rumble+.23*burst))
        add(rgb,i,c["glass"],vein*green*(.78+.33*voice))
        add(rgb,i,c["glint"],(abs(branch-extent)<.094)*green)
        # The kick runs up the ribs of the leaves while the horn opens them.
        sap=abs(branch-2.75*v["kick"])<.19
        add(rgb,i,c["paper"],sap*leaf*green*(.54+.34*breath))
        shoot=(y[j]*x[j]<0)|(burst>.4)
        add(rgb,j,c["leaf"],shoot*green*np.where(z[j]>0,.82,.42)*(.6+.42*burst))
        j=v["depth"]
        add(rgb,j,c["leaf"],(np.cos(11*z[j]-1.6*t)>.06)*green*(.42+.45*burst))
    rgb*=dim*(1-.21*voice)*(.64 if outro else 1.)
    # A black pupil displaces all the light behind it, including the frond.
    r=(.22+.25*voice+.16*f.pad["spy"].held)*f.knob["aperture"]
    eye=wrap(u-gaze)
    ring=abs(eye)-r
    rgb[i[ring<.105]]=0
    light=(.63+.54*voice)*(.49+.51*dim)
    add(rgb,i,c["brass"] if green>.5 else c["leaf"],(abs(ring)<.105)*light)
    add(rgb,i,c["glint"],(abs(eye+.5*r)<.081)*light)
    rgb*=.24+.76*min(1.,f.energy*3.6)
