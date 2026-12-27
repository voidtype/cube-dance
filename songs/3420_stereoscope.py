"""Two sepia views of a moonlit garden. The guitar loop nudges the two
prints in and out of register, each chord picked out by a pair of moons.
When the filter opens the gate snaps into focus in gold. Jade branches
unfold behind it and a single moon recedes to the far lintel. On the
return the gate parts from centre and the garden comes forward through it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Music Sounds Better With You", "artist": "The Sign Posters", "bpm": 123.77, "seconds": 227}
SWATCHES = {"ink":"#b84514","paper":"#ff923a","gold":"#ffcd43","jade":"#00d586","moon":"#fff8cf"}
KNOBS = {"parallax": Knob(1,.1,1.8), "leaves": Knob(1,.4,1.65)}
PADS = {"focus": Pad("fire","jade"), "double": Pad("hold","paper")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    side=(abs(x)>abs(z)) & cube.rails
    # Two views have slightly different margins. A curl on the inner
    # strip of each leaf meets a long straight bar on the outer one.
    return dict(score=Score(),h=Hero("lead",320,970),x=x,y=y,z=z,
                gate=np.flatnonzero((z>0)&(cube.posts | (cube.rails & ~side))),
                hinges=np.flatnonzero(cube.corners&(z>0)),
                grove=np.flatnonzero(side | (cube.posts & (z<0))),
                sky=np.flatnonzero((cube.rails & ~side & (y>0)) | (cube.corners & (y>0))),
                time=0.,age=99.,view=0,focus=0.,note=9.,pitch=.48,count=0,
                thud=9.,snap=9.,hand=1,low=0.,wave=0.,peak=.001,hush=0.,ready=False,
                base=0,sway=0.,phase=0.,twist=0.)


def dab(rgb,i,hue,amount):
    j=np.flatnonzero(amount>.008)
    rgb[i[j]]+=amount[j,None]*hue


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",320,970), time=0.,age=99.,view=0,focus=0.,note=9.,
                 thud=9.,snap=9.,low=0.,wave=0.,peak=.001,hush=0.,ready=False,
                 base=0,sway=0.,phase=0.,twist=0.)
    h=v["h"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["age"]+=b
    v["note"]+=b
    t=v["time"]
    # The loop gets filtered without necessarily losing its kick. Listen
    # for sustained attenuation as well as the listener's bass return.
    wave=f.audio.wave
    energy=float(np.sqrt(np.mean(wave*wave))) if wave is not None and len(wave) else f.energy
    v["wave"]+=(energy-v["wave"])*(1-np.exp(-b/.69))
    v["peak"]=max(v["wave"],v["peak"]*np.exp(-b/128))
    volume=min(1.,v["wave"]/max(.001,v["peak"]))
    v["hush"]=v["hush"]+b if volume<.66 else max(0.,v["hush"]-2*b)
    if v["hush"]>3.5 and v["age"]>15:
        v["ready"]=True
    attack=energy>1.03*v["peak"] and volume<.78
    land=v["ready"] and ((volume>.73 and (e.kick or e.beat or h.note)) or attack)
    if ((s.drop or land) and v["age"]>19) or f.pad["focus"].pressed:
        v.update(age=0.,base=e.beats,view=v["view"]+1,ready=False,hush=0.,focus=1.)
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.15):
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
    v["thud"]=0. if e.kick else v["thud"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"]*=-1
    age=v["age"]
    go=max(s.drive,.72*e.drive,1. if age<10 else 0.)
    full=min(1.,max(0.,(12-age)/3))
    n=e.beats-v["base"]
    invert=v["view"]>0 and v["view"]%2==0
    act=n//32%3
    # After the first lock, slipping back into the original print once
    # per phrase makes the next sync audible even without a phrase grid.
    clear=max(full,float(bool(v["view"]) and n%32<23 and go>.45))
    v["focus"]+=(clear-v["focus"])*(1-np.exp(-b/1.6))
    focus=v["focus"]*(not f.pad["double"].held)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.2))
    low=v["low"]
    hit=max(h.level,np.exp(-v["note"]/.43))
    v["phase"]+=b*(.43+.31*go)
    v["twist"]+=((v["pitch"]-.5)*.65-v["twist"])*(1-np.exp(-b/.18))
    v["sway"]+=(v["twist"]+.16*np.sin(v["phase"])-v["sway"])*(1-np.exp(-b/.7))
    drift=v["sway"]*f.knob["parallax"]
    split=(1-focus)*(.21+.18*np.cos(t*np.pi/4))*f.knob["parallax"]
    gap=.075+split+.38*(1-low)*go+.12*np.sin(t*.8)**2
    if age<4:
        gap=.035+.66*min(1.,age/3)**2 if invert else .035+.54*np.exp(-age*3)
    x,y,z=v["x"],v["y"],v["z"]
    gold=c["paper"]*(1-focus)+c["gold"]*focus
    ink=c["ink"]*(1-focus)+c["jade"]*focus
    # Gate posts carry two heavy hinges. A kick pushes them apart and
    # the two bars swing inward from the opposite ends of the frame.
    i=v["gate"]
    post=f.cube.posts[i]
    k=v["thud"]
    swing=np.sin(np.pi*min(1.,k))**2
    side=np.sign(x[i])
    u=y[i]+side*split*.46-drift*.32
    offset=.44+.23*swing*go
    iron=abs(abs(u)-offset)
    scroll=abs(abs(u)-.31*side*np.sign(u)*np.sin(v["phase"])-.29)
    tip=abs(x[i]-drift*.39)-gap
    length=.15+.23*low+.15*full
    bar=(tip>0)&(tip<length)&(~post)
    curl=(abs(tip)<.075)&(~post)
    weight=.55+.27*go+.26*full
    dab(rgb,i,gold,bar*weight*np.where(y[i]>0,.8,1.))
    dab(rgb,i,gold,post*(iron<.092+.074*low+.048*full)*weight)
    dab(rgb,i,ink,post*(scroll<.09)*(iron>.22)*(.28+.55*focus)*go)
    dab(rgb,i,c["moon"],curl*(.44+.54*hit))
    boot=abs(abs(x[i])-.79+.65*min(1.,1.55*k))
    dab(rgb,i,c["gold"],(~post)*(y[i]<0)*(boot<.19)*max(0.,1-k)*go)
    # A snare opens one leaf against the other. The hinges are visible
    # through the two coloured prints even before they agree.
    a=v["snap"]
    fan=(u*side*v["hand"]+.84-1.68*min(1.,a*1.18))
    dab(rgb,i,c["paper"],post*(abs(fan)<.255)*max(0.,1-a)*go)
    i=v["hinges"]
    pair=(x[i]*y[i]>0)==bool((n//4)%2)
    dab(rgb,i,gold,((pair & ~f.cube.diagonals[i]) | (full>.5))*(.25+.36*low+.3*full)*go)
    # The tree is printed flat until the kick returns. Its trunk
    # recedes more slowly than the moon. Branch tips split on the hats.
    i=v["grove"]
    side=np.sign(x[i])
    post=f.cube.posts[i]
    depth=np.where(post,1+(1-y[i])*.5,(1-z[i])*.5)
    if invert:
        depth=np.where(post,depth,1-depth)
    fork=.21+.34*focus+side*(.12+split*.37)+drift*.35
    branch=abs(depth-fork)
    far=abs(depth-1.42+drift*.29+side*.12)
    twigs=abs(branch-.24-.06*e.air)
    crown=(y[i]>0) | (side==v["hand"]) | (full>.5)
    field=(.36+.39*go+.24*full)*(.34+.66*focus)
    dab(rgb,i,ink,(branch<(.067+.048*low+.045*full)*f.knob["leaves"])*field*crown)
    dab(rgb,i,ink,(far<.094+.10*low)*field*(act!=1 or focus>.4))
    dab(rgb,i,gold,(twigs<.025)*crown*(.16+.75*e.air)*go)
    # A sliver of the jade canopy passes the front posts at full depth.
    i=v["gate"]
    blade=abs(y[i]-np.sign(x[i])*(.48*np.sin(1.5*v["phase"])+drift))
    dab(rgb,i,c["jade"],(blade<.17)*f.cube.posts[i]*focus*(.55+.5*low))
    rgb*=s.light*(.27+.73*max(full,min(1.,volume**1.6)))*(1-.17*hit)
    # On each picked note a new pair of moons lands on the front rail.
    # When the two coincide one disc continues along the back, leaving
    # a narrow bright reflection that answers it in front.
    i=v["sky"]
    back=z[i]<0
    aim=(1 if v["count"]%2 else -1)*(.15+.47*v["pitch"])
    if n//8%2:
        aim=-aim
    mid=aim*(.34+.66*focus)+drift*.42
    d=abs(abs(x[i]-mid)-(.38+split*.55)*(1-focus))
    r=.089+.101*hit+.06*focus
    bright=np.where(back,focus,(1-.78*focus))
    dab(rgb,i,c["moon"],(d<r)*bright*(.59+.54*hit)*s.hero_light)
    dab(rgb,i,c["moon"],(~back)*(abs(x[i]+aim)<.11+.15*hit)*focus*hit*s.hero_light)
    rgb*=min(1.,f.energy*3.8)
