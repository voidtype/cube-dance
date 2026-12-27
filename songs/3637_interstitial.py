"""Minimal Disorder. Twenty violet sites on the front plane, one extra
yellow atom wedged between them. Each lead blip shoves the defect along.
The kick compresses the bottom row, a snare cleaves the top one and the
sub slides whole columns. In a break the atoms settle into perfect order.
The drops propagate a fault, collide two faults, shear opposite planes,
then exchange the atoms with their own empty spaces.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Minimal Disorder - Original Mix", "artist":"Joe Maker",
        "bpm":128.0, "seconds":424}
SWATCHES = {"lattice":"#5c10ff","deep":"#2812be","sulphur":"#ffdf02","ion":"#fffbc0"}
KNOBS = {"slip":Knob(1.,.25,1.65), "radius":Knob(1.,.65,1.45)}
PADS = {"collide":Pad("fire","sulphur"),"invert":Pad("toggle","lattice")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # One lattice interval contains a corner, with four more in the beam.
    # Squash each corner to a single phase so the X can latch separately.
    u,v=np.clip(x*2.59,-2.,2.),np.clip(y*2.59,-2.,2.)
    ring=np.where(cube.posts,np.where(x>0,2.5+v,12.5-v),
                  np.where(y>0,7.5-u,17.5+u))
    ring=np.where(cube.corners,np.where(y>0,np.where(x>0,5,10),np.where(x>0,0,15)),ring)
    i=np.flatnonzero(cube.posts | cube.corners | (cube.rails & (abs(z)>.767)))
    # Only two perpendicular rows are visible through the crystal.
    back=i[(z[i]<0) & ~cube.corners[i]]
    i=i[z[i]>0]
    j=np.flatnonzero(cube.rails & (abs(z)<.767))
    return dict(hero=Hero("lead",470,1130),pluck=Hero("stab",470,1130),score=Score(),i=i,u=ring[i],x=x[i],y=y[i],
                back=back, echo=ring[back], vertical=cube.posts[back],
                banks=(x[i]*y[i]>0),half=np.sign(x[i]), up=np.sign(y[i]),
                cell=(u[i]+2), group=(ring[i]//5)%2==0, wave=abs(wrap(ring[i]-2)),
                toe=abs(wrap(ring[i]-17.5)),head=abs(wrap(ring[i]-7.5)),
                diag=cube.diagonals[i], joint=cube.corners[i],
                post=cube.posts[i],j=j,deep=z[j]*2.59,pair=x[j]*y[j]>0,
                age=9.,pitch=.5,place=2,prev=2,beat=0,hit=9.,clap=9.,hand=1,
                slot=-1,slide=0.,offset=0.,time=0.,fault=99.,mode=0,impact=9.,low=0.)


def wrap(x):
    return x-20*np.floor(x*.05+.5)


def add(rgb,i,colour,alpha):
    k=np.flatnonzero(alpha>.006)
    rgb[i[k]]+=colour*alpha[k,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",470,1130),pluck=Hero("stab",470,1130),age=9.,pitch=.5,place=2,prev=2,beat=0,
                 hit=9.,clap=9.,slot=-1,slide=0.,offset=0.,time=0.,fault=99.,
                 mode=0,impact=9.,low=0.)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    a["time"]+=b
    a["fault"]+=b
    a["impact"]+=b
    if s.drop:
        a.update(fault=0.,beat=e.beats,mode=(s.drops-1)%4,place=2,prev=2,offset=0.,slide=0.)
        if f.track and f.track.phrase:
            count=sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                      for k,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
            if count:
                a["mode"]=(count-1)%4
    if f.pad["collide"].pressed:
        a["impact"]=0.
    n=e.beats-a["beat"]
    reply=n//8%2
    across=n//16%2
    mode=(a["mode"]+n//32)%4
    age=a["fault"]
    surge=min(1.,max(0.,(12-age)/4))
    weight=max(s.drive,surge)
    a["hit"]=0. if e.kick or s.drop else a["hit"]+b
    a["clap"]=0. if e.snap else a["clap"]+b
    if e.snap:
        a["hand"]*=-1
    k,t=a["hit"],a["clap"]
    a["age"]+=b
    # A new sustained pitch can move the extra atom without an amplitude dip.
    pluck=a["pluck"].hear(f.audio,e,f.dt,s.span)
    if h.note or (pluck.note and a["age"]>.36 and not h.on) or (h.on and a["age"]>.22 and abs(a["pitch"]-h.pitch)>.135):
        direction=-1 if reply else 1
        leap=1+int(h.pitch*3)
        a.update(age=0.,pitch=h.pitch,prev=a["place"],place=(a["place"]+direction*leap)%20)
    voice=max(h.level,np.exp(-a["age"]*4.8))
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    low=min(1.,max(e.rumble,f.audio.bass))
    a["low"]+=(low-a["low"])*(1-np.exp(-b/.11))
    slot=int(phase*4)
    if slot!=a["slot"]:
        a["slot"]=slot
        if slot and low>.18:
            a["offset"]+=(-1 if across else 1)*(.14+.26*low)*weight
    a["slide"]+=(a["offset"]-a["slide"])*(1-np.exp(-b/.09))
    i,u,x,y=a["i"],a["u"],a["x"],a["y"]
    post,joint=a["post"],a["joint"]
    # The lock extends through the build, driving every site back
    # to its integer position except the offending atom.
    lock=min(1.,max(0.,(16-s.togo)/14))
    pressure=weight*(1-lock)*f.knob["slip"]
    nearest=wrap(u-a["place"]-.5)

    twin=mode==1 or a["impact"]<4
    if twin:
        mate=wrap(u+a["place"]+.5)
        nearest=np.where(abs(mate)<abs(nearest),mate,nearest)
    local=np.sign(nearest)*np.maximum(0.,1-abs(nearest)*.39)
    shear=a["half"] if reply else 1.
    column=a["slide"]*shear+.23*a["low"]*a["up"]
    # Kick packs sites along the floor. The clap splits the top row
    # down the middle, changing the stronger half each time.
    base=1.36*x*np.exp(-4*k)*(-1 if across else 1)
    roof=1.5*a["half"]*np.exp(-3*t)*(.75+.25*a["hand"]*a["half"])
    strain=np.where(post,column,np.where(y>0,roof,base))
    slip=(.43+.31*voice)*local
    if mode==2:
        slip+=np.sign(x*y)*.45*np.sin(np.pi*a["time"]*.5)
    elif mode==3:
        slip+=.5*(np.floor(u+.5)%2)
    q=u+pressure*(strain-slip)
    if (mode==3) ^ f.pad["invert"].active:
        q+=.5
    q=np.where(joint,u,q)
    # One short travelling front every two beats during fracture.
    # Each newly reached atom changes colour, then locks one plane over.
    wave=a["wave"]
    if mode==1:
        wave=abs(wave-5)
    elif mode==2:
        wave=np.where(x*y>0,wave,10-wave)
    if mode==3:
        # Every other row unzips from its centre at the last drop.
        wave=np.where(post,a["cell"],2-abs(x)*2.59)*2.
    phase_wave=age*5-wave
    broken=((phase_wave-10*np.floor(phase_wave*.1))<2.55)*surge
    q+=.43*broken*(~joint)
    width=(.139+.032*a["low"]+.034*surge)*f.knob["radius"]
    site=np.clip((width-abs(q-np.rint(q)))*14+.5,0,1)
    select=a["group"] ^ bool(reply ^ across)
    lacing=(a["diag"]==select)
    latch=lacing & (a["banks"]==bool(reply) if surge<.15 else True)
    site=np.where(joint,latch,site)
    power=.42+.48*weight+.24*surge
    if not s.drops and s.opened<16:
        site*=np.where(post | (y<0),1.,.14)
    if weight>.25:
        echo=a["echo"]+.5*a["slide"]
        rows=a["vertical"]==bool(across)
        dots=(abs(echo-np.rint(echo))<.15+.04*surge)&rows
        add(rgb,a["back"],c["deep"],dots*weight*.51)
    ring=np.clip(1.36-abs(nearest)*1.85,0,1)
    add(rgb,i,c["lattice"],site*power*(1-.74*ring)*(1-.8*broken))
    add(rgb,i,c["sulphur"],broken*(.43+.48*site))
    # The kick rolls a dense cluster out of the front foot. Snare throws
    # two single vacancies along the lintel with the opposite momentum.
    toe,head=a["toe"],a["head"]
    add(rgb,i,c["lattice"],(abs(toe-3.9*k)<.95)*max(0.,1-k)*weight)
    add(rgb,i,c["sulphur"],(abs(head-4.6*t)<.53)*max(0.,1-t)*weight*.8)
    # Offbeat hats light the spaces between rows down the depth axis.
    j,d=a["j"],a["deep"]
    line=d+np.float32(.5)*a["pair"]+.5*reply
    hat=max(0.,1-abs(phase-.52)*5)*min(1.,3*e.air)
    add(rgb,j,c["deep"],(abs(line-np.rint(line))<.105)*(a["pair"]==bool(across))*weight*(.44+.42*low))
    add(rgb,j,c["ion"],(abs(line-np.rint(line))>.39)*hat*.57)
    rgb*=s.light*(1-.21*voice)
    # The interstitial is always in front. The vacated site trails off.
    tail=abs(wrap(u-a["prev"]-.5))
    add(rgb,i,c["sulphur"],(tail<.45)*np.exp(-a["age"]*2.7)*.55*s.hero_light)
    add(rgb,i,c["sulphur"],ring*(.63+.48*voice)*s.hero_light)
    add(rgb,i,c["ion"],(abs(nearest)<.23)*voice*.84*s.hero_light)
    rgb*=min(1.,.16+3*f.energy)*(.24+.76*min(1.,max(0.,s.togo/8)))
