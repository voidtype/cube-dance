"""A peppered moth hides in the mill. Spots of cream on soot resolve into a pair
of wings when the bass growls. A clap knocks the dust off the bricks. At the drop
the wall is scoured clean, showing the moth in negative with two amber eyespots.
It settles on one front corner, jumps to the other, then hatches its twin below."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Pepper - Original Mix", "artist":"Emperor/Ivy Lab", "bpm":174., "seconds":309}
SWATCHES = {"limewash":"#ffe6ae","brick":"#a5300b","dust":"#e48835","eye":"#ff6300"}
KNOBS = {"Wingspan":Knob(1.,.65,1.3), "Pepper":Knob(1.,.25,1.6)}
PADS = {"Flush":Pad("fire","limewash"), "Twin":Pad("toggle","eye")}


def setup(cube):
    g=Place(cube)
    x,y,z=g.x,g.y,g.z
    # For each roost, unfold the three radiating arms onto one length scale.
    moths=[]
    for corner in (3,7,5,1):
        r=2*g.gaps[:,corner]
        i=np.flatnonzero(r<1.86)
        arm=np.abs(cube.xyz[i]-cube.corner_xyz[corner]).argmax(1)
        moths.append((i,r[i],arm==1,arm==2,cube.diagonals[i],g.grain[i]))
    u=np.where(cube.posts,y,np.where(abs(x)<abs(z),x,z))
    brick=(u+.115*(g.lane>.46)+.08*np.sign(y)).astype(np.float32)
    fleck=(.72*g.grain+.28*np.sin(53*u+g.lane*19)**2).astype(np.float32)
    return dict(hero=Hero("bass",73,251),score=Score(),moths=moths,brick=brick,grain=fleck,
                front=z>.73,wall=z>-.36, depth=np.where(cube.posts,y+1,abs(u)*.67),
                exposure=np.where(z>.73,1.,np.where(z>-.36,.41,.055)).astype(np.float32),low=y<-.74,post=cube.posts,
                u=u, y=y, x=x, z=z, soot=0.,wing=0., k=9.,j=9.,age=9.,ring=99.,
                order=0,base=0,roost=0,old=0,flight=9.,dust=0.,clock=0.,flip=1)


def paint(rgb,c,mask,i=None):
    j=np.flatnonzero(mask>.012)
    rgb[j if i is None else i[j]]+=c*mask[j,None]


def stripe(x,w):
    return np.clip(.5+32*(w-np.abs(x)),0,1)


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(soot=0.,wing=0.,k=9.,j=9.,age=9.,ring=99.,order=0,base=0,roost=0,old=0,
                 flight=9.,dust=0.,clock=0.,hero=Hero("bass",73,251))
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        number=s.drops
        if f.track and f.track.phrase:
            number=sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                       for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12) or number
        a.update(order=number,base=e.beats,roost=(number-1)%4,flight=9.)
    n=e.beats-a["base"]
    act=(n//32+a["order"])%4
    answer=n//8%2
    a["clock"]+=b
    a["k"]=0. if e.kick or s.drop else a["k"]+b
    a["j"]=0. if e.snap else a["j"]+b
    a["ring"]=0. if s.drop or f.pad["Flush"].pressed else a["ring"]+b
    a["age"]=0. if h.note else a["age"]+b
    a["flight"]+=b
    if e.snap:
        a["flip"]*=-1
    # On the percussion break it can fly to another brick, retaining the
    # silhouette at the old site for a fraction of a beat.
    if e.beat and n and n%16==0 and a["flight"]>4 and s.drive>.4:
        a.update(old=a["roost"],roost=(a["roost"]+(1,3,2,1)[act])%4,flight=0.)
    ring=a["ring"]
    burst=min(1.,max(0.,(10-ring)/2))
    go=max(burst,s.drive)
    clear=max(burst,min(1.,max(0.,(s.storm-.51)*2.2))*go)
    a["soot"]+=(h.level-a["soot"])*(1-np.exp(-b/.46))
    soot=a["soot"]
    attack=np.exp(-a["age"]/.31)
    flap=max(attack,.75*e.crack,.48*h.level)
    a["wing"]+=(flap-a["wing"])*(1-np.exp(-b/.12))
    a["dust"]+=b*(.15+.28*go)
    speck,u,front=a["grain"],a["u"],a["front"]
    k,j=a["k"],a["j"]
    # Soot on staggered courses. The bass erases the pale flecks in clumps.
    size=(2.18,1.76,2.58,1.97)[act]
    course=size*a["brick"]+.17*answer+.16*e.thump*a["low"]
    tile=stripe(course-np.rint(course),.25)
    coal=(speck>.66+.22*soot)*tile
    exposure=a["exposure"]
    paint(rgb,c["dust"],coal*exposure*(.33+.28*go)*(1-.63*clear))
    # Kick knocks whole bricks out of the bottom course. The impact
    # travels up the wall. The snare shakes a billow loose from above.
    if k<1.28:
        depth=a["depth"]
        cracked=stripe(depth-1.85*k,.36+.17*e.rumble)*(a["low"]|a["post"])
        paint(rgb,c["brick"],cracked*exposure*(.31+.69*tile)*(.26+go)*min(1.,(1.28-k)*2))
    if j<1.48:
        wave=1-a["y"]+.42*(1-a["x"]*a["flip"])+.28*(1-a["z"])
        blown=stripe(wave-2.3*j,.43)*(speck<.49+.26*e.air)
        paint(rgb,c["limewash"],blown*exposure*(.27+.55*go)*min(1.,1.48-j))
    # An amber course moves under the blackened bricks as the low line
    # opens. Each pair of bars trades solid brick for punched mortar.
    fill=tile if not answer else 1-tile
    belt=a["y"]+.53*np.sin(a["dust"]*1.8)+.41*a["x"]*(1-2*(n//16%2))
    bed=(np.abs(belt)<.32+.45*soot)*fill
    paint(rgb,c["brick"],bed*(.03+.96*exposure)*go*(.45+.7*soot))
    if clear>.01:
        # The scour starts at the moth, travels through to the other face,
        # leaving warm pale masonry in patches.
        ash=(speck>.55+.14*soot)*tile*a["wall"]
        paint(rgb,c["dust"],ash*(.32+.33*burst)*clear)
        if ring<2.7:
            d=1-a["z"]+.31*(1-a["y"])+.17*(1-a["x"])
            paint(rgb,c["limewash"],stripe(d-1.36*ring,.56)*tile*burst*.76)
    rgb*=s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Resting on the corner's crossed lacing. The two wings open at
    # different speeds, fold on a growl, and keep their black scalloped rim.
    twin=f.pad["Twin"].active or (a["order"]>=3 and clear>.45) or (act==2 and go>.6)
    places=[(a["roost"],1.)]
    if twin:
        places.append((a["roost"]^2,.84))
    elif a["flight"]<1:
        places.append((a["old"],1.-a["flight"]))
    for pos,power in places:
        i,r,down,side,cross,g=a["moths"][pos]
        stroke=a["wing"]+.16*np.sin(1.3*a["clock"]+pos)
        span=(.56+.35*go+.22*burst+.49*stroke)*f.knob["Wingspan"]
        fan=span*(1-.13*down-.36*side+.15*down*e.crack)
        x=r/np.maximum(.24,fan)
        fringe=stripe(x-.91-.055*np.sin(31*r),.092)
        shape=np.clip((1-x)*20,0,1)
        grain=(g>(.32+.33*soot)*f.knob["Pepper"])
        # The moth turns black by taking light out of the wall.
        rgb[i]*=(1-power*np.clip((1.13-x)*18,0,1)*(.55+.45*clear))[:,None]
        edge=np.clip((1.42-x)*13,0,1)*(x>.87)
        cream=(.67+.28*burst)*edge*(.72+.28*grain)*clear
        wing=shape*grain*(1-clear)*(.43+.43*attack+.13*go)
        paint(rgb,c["limewash"],(cream+wing)*power*s.hero_light,i)
        paint(rgb,c["dust"],fringe*power*(.43+.5*flap)*s.hero_light,i)
        eye=stripe(x-(.55+.12*stroke),.078+.051*attack)*(~side)
        paint(rgb,c["eye"],eye*power*(.57+.66*attack+.22*clear)*s.hero_light,i)
        paint(rgb,c["limewash"],(cross & (r<.36))*power*(.26+.66*attack)*s.hero_light,i)
    rgb*=min(1.,.26+3*f.energy)
