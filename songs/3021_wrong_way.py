"""A rack of bone snail shells. Only one, low at the front, winds left.
The growl shunts that yellow shell into the nearest row. Kicks bite,
snares jam the teeth and throw sparks. A quiet passage leaves the little
shell wrestling its neighbours. At the drop the jam propagates from
shell to shell and they unwind in yellow. Two opposite corners revolt
the next time, and finally the rows bite back from their middles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Deviance - Dirtyphonics Remix", "artist":"Excision/Datsik/Dirtyphonics",
        "bpm":175.43, "seconds":303}
SWATCHES = {"bone":"#d2bb9f","acid":"#e1ff00","bite":"#fcffb5","sulphur":"#92a100"}
KNOBS = {"torque":Knob(1,.35,1.85), "teeth":Knob(1,.55,1.4)}
PADS = {"jam":Pad("hold","bone"), "mutiny":Pad("fire","acid")}


def setup(cube):
    p=cube.xyz.astype(np.float32)
    # In each bay, wrap a spiral around the actual square cross section.
    # Give the eight corner shells their own plane facing the audience.
    ax=abs(p).argmin(axis=1)
    r=np.arange(cube.n)
    q=p[r,ax]/abs(p[cube.edges]).min(axis=1).max()
    a=p[r,(ax+1)%3]
    b=p[r,(ax+2)%3]
    a-=np.sign(a)*1.15
    b-=np.sign(b)*1.15
    x,y,z=p.T
    shell=cube.corners
    cx=x-np.sign(x)*1.15
    cy=y-np.sign(y)*1.15
    theta=np.where(shell,np.arctan2(cy,cx),np.arctan2(b,a))/(2*np.pi)
    bay=np.floor((q+1)*2.5).clip(0,4)
    centre=(bay+.5)/2.5-1
    radius=np.where(shell,np.hypot(cx,cy)*4.5,abs(q-centre)*5)
    # The time the jam reaches a shell is constant across the shell.
    node=np.sign(p)
    node[r,ax]=np.where(shell,node[r,ax],centre)
    root=np.abs(node-[-1,-1,1]).sum(1)*.5
    far=np.abs(node-[1,1,1]).sum(1)*.5
    home=(root==0)
    front=(node[:,2]>.9)
    reach=np.where(front,1.,np.where(node[:,2]<-.9,.19,.49))
    return dict(score=Score(),hero=Hero("bass",50,285),theta=theta.astype(np.float32),
                arm=np.where(shell,radius,(q-centre)*2.5).astype(np.float32),
                radius=radius.astype(np.float32),shell=shell,front=front,
                home=home,root=root.astype(np.float32),pair=np.minimum(root,far).astype(np.float32),
                middle=np.where(shell,1,abs(centre)).astype(np.float32),axis=ax,
                row=(node[:,0]+node[:,1]>0),reach=reach.astype(np.float32),
                teeth=cube.rng.random(cube.n).astype(np.float32),phase=0.,t=0.,growl=9.,
                kick=9.,snap=9.,pitch=.5,hit=0,start=0,jam=99.,count=0,shift=0.,stop=0.)


def light(rgb,tone,value):
    i=np.flatnonzero(value>.008)
    for k in range(3):
        rgb[i,k]+=tone[k]*value[i]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",50,285),phase=0.,growl=9.,kick=9.,snap=9.,
                 start=0,jam=99.,count=0,hit=0,shift=0.,stop=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    v["jam"]+=b
    if s.drop or f.pad["mutiny"].pressed:
        v.update(start=e.beats,count=v["count"]+1,jam=0.)
        if s.drop and f.track and f.track.phrase:
            v["count"]=max(v["count"],sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    n=e.beats-v["start"]
    scene=s.scene%4
    age=v["jam"]
    burst=min(1.,max(0.,(12-age)/4))
    go=max(s.drive,burst)
    raging=age<12 or (s.storm>.5 and s.calm<5)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["growl"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["growl"]>.29):
        v.update(hit=v["hit"]+1,pitch=h.pitch,growl=0.)
    k,a=v["kick"],v["snap"]
    low=max(e.rumble,h.level)
    snap=max(0.,1-a*2.6)
    shove=max(h.level,.99*np.exp(-v["growl"]/.39))
    v["shift"]+=((.14+.53*shove)*(1-2*(v["hit"]%2))-v["shift"])*(1-np.exp(-b/.13))
    brake=1. if f.pad["jam"].held else .83*snap
    v["stop"]+=(brake-v["stop"])*(1-np.exp(-b/.11))
    v["phase"]+=b*(.12+.36*go+.4*low+.48*e.thump)*(1-v["stop"])*f.knob["torque"]
    dist=v["root"]
    if v["count"]%3==2:
        dist=v["pair"]
    elif v["count"] and v["count"]%3==0:
        dist=v["middle"]
    # A moving stop line on the machine. The gears crossing it shudder,
    # stop, then run backwards. They catch again in alternating rows.
    if raging:
        line=.15+age*.69
        if age>8 and (scene!=0 or n//8%2):
            line=(1.4+.98*np.sin(t*.76)) if scene!=3 else .4+1.5*(n//4%2)
    else:
        line=.08+.47*shove+.15*np.sin(t*.9)
        dist=v["root"]
    delta=line-dist
    wrong=(delta>=0)|v["home"]
    snag=np.clip(1-abs(delta)*3.2,0,1)
    direction=np.where(wrong,np.float32(-1),np.float32(1))
    arm=v["arm"]
    # Pull the two nearest teeth in opposite directions on each attack.
    shunt=v["shift"]*(v["root"]<.68)
    spindle=v["theta"]+arm*.83+direction*shunt
    roll=v["phase"]*(1-2*((v["axis"]==n//16%3)&(scene==2)).astype(np.float32))
    turn=spindle-direction*roll+snag*.11*np.sin(24*t)
    rim=v["radius"]
    thick=(.086+.033*low+.032*burst)*f.knob["teeth"]
    wound=abs(turn-np.rint(turn))<thick
    heart=rim<(.092+.112*low+.085*burst)
    # Alternate the rear bank in service. A missing tooth travels
    # through the other rows as they take the strain.
    active=v["front"] | ((go>.46)&((v["reach"]>.3)|(v["row"]==bool(n//8%2))))
    missing=(v["middle"]==np.float32(.4)) & (v["row"]==bool(n//4%2))
    active &= ~missing
    body=(wound|heart)&active
    weight=v["reach"]*(.59+.24*go+.17*burst)
    # A sharp rake down both front rows on the snare. A kick knocks
    # the outer lip off five shells together and it contracts to the hub.
    rake=abs(v["pair"]-a*2.85)<.27
    knock=abs(rim-.97+min(1.62,k*1.76))<.11
    stress=knock*active*go*weight*(.63+.32*e.thump)
    light(rgb,c["bone"],(body&~wrong)*weight*(.78-.38*snag))
    light(rgb,c["acid"],(body&wrong)*weight*(.86+.23*shove))
    light(rgb,c["sulphur"],stress*(.32+.68*wrong))
    light(rgb,c["bite"],rake*(v["teeth"]>.61)*weight*max(0.,1-a)*(.34+.52*go))
    light(rgb,c["acid"],snag*active*(rim>.60)*weight*(.55+.36*low))
    rgb*=s.light*(.2+.8*max(0.,min(1.,s.togo/8)))*(1-.14*h.level)
    # Follow the individual growls with one badly meshing pair. The
    # first shell never loses its yellow centre, even during a stall.
    target=(v["hit"]+round(v["pitch"]*3))%4
    axis=(v["axis"]==int(target%2))
    row=v["row"]==bool(target//2)
    pick=(axis&row&v["front"]&(~v["shell"])) if raging else (axis&(v["root"]<.68))
    lip=abs(rim-.47-.33*v["shift"])<.24
    light(rgb,c["bite"],pick*lip*(.42+.49*shove)*s.hero_light)
    light(rgb,c["acid"],v["home"]*(rim<.43+.55*shove)*(.58+.48*shove)*s.hero_light)
    peak=np.maximum(rgb[:,0],rgb[:,1])
    rgb*=(min(1.,f.energy*3.5)/np.maximum(1.,peak/.73))[:,None]
