"""The Magic Man shows a brass cage by its inner wires. A saffron bird hops
to the lead, throwing a small fan of feathers as the white gloves pinch the
corners. At the drop the cage contracts into a line and goes up one sleeve.
The bird hangs in mid-air until the big cage closes round it. Further tricks
switch sleeves, divide the bird in two and turn the cage inside out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Magic Man", "artist": "Calabasa", "bpm": 126.0, "seconds": 426}
SWATCHES = {"brass": "#ec7521", "bird": "#ffcf00", "glove": "#fff5e1",
            "lining": "#a30c3b", "wire": "#9e440a"}
KNOBS = {"wings": Knob(1., .45, 2.), "bars": Knob(1., .55, 1.6)}
PADS = {"vanish": Pad("fire", "glove"), "doves": Pad("hold", "bird")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    u = np.where(cube.posts,y,np.where(abs(x)<abs(z),x,z))
    # Even distance around the proscenium, starting at the lower left.
    r = np.maximum(abs(x),abs(y))
    a,b = x/r,y/r
    path = np.where(abs(a)>=abs(b),np.where(a<0,1+b,5-b),
                    np.where(b>0,3+a,7-a))*.5
    near = np.flatnonzero(z>.71)
    wire = np.sum(abs(cube.xyz)<1.12,axis=1)
    face = (z>.72)
    return dict(hero=Hero("lead",295,770), score=Score(), x=x, y=y, z=z,
                u=u, rack=cube.rails, post=cube.posts, face=face, joint=cube.corners,
                cross=cube.diagonals, inner=wire==3, outer=wire==1,
                near=near, path=path[near], latch=0., t=0., kick=9., snap=9.,
                puff=99., trick=0, start=0, hand=-1, level=0.,
                perch=.5, last=.5, pitch=.5, hop=9., turns=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,770), t=0., kick=9., snap=9., puff=99.,
                 trick=0,start=0,hop=9.,turns=0,last=.5,perch=.5,level=0.,latch=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,db=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,trick=s.drops)
        if f.track and f.track.phrase:
            v["trick"]=max(s.drops,sum(p.kind=="chorus" and
                (not i or f.track.phrases[i-1].kind!="chorus")
                for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["vanish"].pressed:
        v["puff"]=0.
    else:
        v["puff"]+=db
    v["t"]+=db
    t,age,act=v["t"],v["puff"],v["trick"]
    n=e.beats-v["start"]
    flip=(n//8+act)%2
    view=(n//16+act)%4
    wide=min(1.,max(0.,(10-age)*.5))
    go=max(s.drive,wide)
    sleeve=-1 if act%2 else 1
    v["kick"]=0. if e.kick else v["kick"]+db
    v["snap"]=0. if e.snap else v["snap"]+db
    if e.snap:
        v["hand"]*=-1
    if e.kick:
        v["latch"]+=1
    v["level"]+=(e.rumble-v["level"])*(1-np.exp(-db/.08))
    k,snap,low=v["kick"],v["snap"],v["level"]
    x,y,z,u=v["x"],v["y"],v["z"],v["u"]
    face,rack,post=v["face"],v["rack"],v["post"]

    def ink(mask,colour,power):
        if power>.015:
            j=np.flatnonzero(mask)
            rgb[j]+=c[colour]*power

    # Each short pluck throws the little bird to a fresh perch. Split it
    # into an upper and lower copy for the last two tricks.
    v["hop"]+=db
    if h.note or (h.on and v["hop"]>.24 and abs(h.pitch-v["pitch"])>.15):
        v["turns"]+=1
        left=(v["turns"]+flip)%2
        pitch=.21+.58*h.pitch
        spot=pitch if left else 3-pitch
        if v["turns"]%4==0 or h.pitch>.78:
            spot=1.25+.50*h.pitch
        elif v["turns"]%4==2 and view in (0,2):
            spot=3.75-.50*h.pitch
        v.update(hop=0.,pitch=h.pitch,last=v["perch"],perch=spot)

    # The miniature is the inner row of chords. The big cage catches on
    # the outer row, with a second moving set of bars behind it.
    if age>.77:
        close=min(1.,(age-.77)/.92)
        far=(z>.72) | ((x*(1-2*flip)>.72) & (z>-.70))
        if go>.4 and view==2:
            far=face | (y>.72)
        elif go>.4 and view==3:
            far=face | (y<-.72)
        big=(s.storm>.59 and act>0) or wide>0
        if wide:
            far=face | (rack & (z>-.69)) | (x*sleeve>0)
        wire=v["outer"] if big else v["inner"]
        arc=(1-y if act%2 else 1+y)*.5
        closed=(arc<close*1.14)
        tilt=.21*np.sin(t*.6)+.19*low
        # The doors fold alternately about the post hinges, bass sets the gap.
        bar=(u+(x*tilt if view%2 else z*tilt))*f.knob["bars"]
        bar=bar*(2.4 if n//32%2 else 3.25)+.25*v["latch"]+.41*low
        slat=abs(bar-np.rint(bar))<.052+.054*low+.068*wide
        edge=(rack | post) & far & closed
        ink(edge & wire,"brass",.38+.32*go+.29*wide)
        ink(edge & slat & ~wire,"brass",.23+.58*go+.31*wide)
        ink(v["joint"] & face & closed & ~v["cross"] & (wire | (abs(x)<.83)),
            "wire",.56+.28*low+.34*wide)
        if not big and s.opened<16:
            rgb[np.flatnonzero((z<.71) | (rack & ~slat & (y<0)))]*=.012
        if go>.32 and (big or s.opened>=16):
            # Kick pulls the velvet tray out from under the bird.
            reach=.72*min(1.,k*1.9)
            tray=rack & (y<0) & (face | ((z>-.54) & (x*v["hand"]>0)))
            ink(tray & (abs(u)<.085+.76*reach) & ~slat,"lining",go*(.36+.54*e.thump))
            ink(tray & (abs(abs(u)-reach)<.095),"bird",go*max(0.,1-k))
        if wide:
            ink(v["cross"] & face & closed,"brass",wide*.89)
            ink(post & ~face & slat,"lining",wide*.73)
    else:
        # Fold the brass along the ceiling and whip the line up a sleeve.
        seam=-1+2*min(1.,age/.30)
        hem=-1+2*min(1.,max(0.,(age-.21)/.33))
        ink(face & (y>.69) & (x*sleeve>seam-.10),"brass",1.1)
        ink(face & (y>.69) & (abs(x*sleeve-seam)<.21) & (age<.32),"glove",1.)
        ink(face & (x*sleeve>.69) & (y>hem),"lining",1.)
        ink(face & (x*sleeve>.69) & (abs(y-hem)<.27),"glove",1.)
    # White fingertips and their cuffs. Clap pinches, hats loosen the braid.
    hand=v["hand"]
    grip=(x*hand>0) if not flip else (x*y*hand>0)
    fingertips=v["joint"] & face & grip
    ink(fingertips & v["cross"],"glove",.27+.53*e.crack)
    ink(fingertips & ~v["cross"] & (z>.94) & (abs(y)>.91),"lining",.39+.44*go)
    if snap<.95 and age>.77:
        down=.76-1.56*snap
        ink(post & face & (abs(y*hand*np.sign(x)-down)<.147),
            "glove",(.34+.46*go)*(1-snap))
    off=max(0.,1-5*abs(f.audio.beat-.53))*min(1.,e.air*2)
    ink(rack & (y>0) & (abs(u*5-np.rint(u*5))<.12),"bird",off*.78)
    rgb*=s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.23*h.shine)

    # A clean black cut round the bird, two feather tips trail the wing.
    hop=v["hop"]
    flare=max(h.level,np.exp(-hop/.36))
    near=v["near"]
    path=v["path"]
    pos=v["perch"]+.058*np.sin(t*2.3)+.12*np.sin(min(1.,hop*1.85)*np.pi)
    birds=[pos]
    if f.pad["doves"].held or (act>=4 and s.storm>.55) or (act==2 and wide):
        birds.append(pos+2.)
    for p in birds:
        dist=abs(path-p)
        dist=np.minimum(dist,abs(4-dist))
        wing=(.069+.040*flare)*f.knob["wings"]
        rgb[near[dist<wing+.074]]*=.044
        rgb[near[dist<wing]]+=c["bird"]*(.75+.52*flare)*s.hero_light
        rgb[near[dist<.037]]+=c["glove"]*flare*s.hero_light
        rgb[near[abs(dist-wing-.026)<.012]]+=c["bird"]*s.hero_light
    if hop<.56:
        feather=abs(path-v["last"])
        rgb[near[abs(feather-.065-.24*hop)<.027]]+=c["bird"]*(1-hop/.56)*s.hero_light
    rgb*=min(1.,.13+3.2*f.energy)
