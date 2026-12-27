"""Foolish. A rose light drags a little leather case from the warm doorway
round to the front gate. Her voice throws an enormous pink shadow up the jambs.
She keeps going back. The chorus splits the latch and cold light floods in
under her feet. Next time both doors swing and the shadow goes out ahead of her.
At the last goodbye she leaves the case on the step."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Foolish", "artist": "Ashanti", "bpm": 180.4, "seconds": 227}
SWATCHES = {"rose":"#ff084b", "heart":"#ffb3c4", "case":"#ba4f0b", "brass":"#ffc554",
            "room":"#ff8046", "grey":"#675466", "night":"#4273ff", "moon":"#c7e9ff"}
KNOBS = {"stride": Knob(1,.55,1.25), "shadow": Knob(1,.3,1.6)}
PADS = {"unlatch": Pad("fire","moon"), "go back": Pad("hold","room")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z > .72
    post = np.flatnonzero(cube.posts)
    # Unfold the left-hand floor beam and the threshold into a single walk.
    floor = np.flatnonzero((cube.rails|cube.corners)&(y<0)&(front|(x<-.72)))
    roof = np.flatnonzero(cube.rails & (y>0) & (front|(x<-.72)))
    def path(i):
        return np.where(z[i]>.72, 1.5+.58*x[i], .5+.58*z[i]).astype('f')
    return dict(score=Score(), hero=Hero("voice",305,935), post=post, y=y[post],
                right=x[post]>0, front=front[post], outer=z[post]>.92,
                floor=floor, along=path(floor), roof=roof, over=path(roof),
                joint=np.flatnonzero(cube.corners & (z>.94) & ~cube.diagonals),
                side=x>0,
                age=90., step=0., kick=8., slap=8., note=8., pitch=.5, foot=1,
                place=0., bag=0., low=0., line=0., calls=0)


def paint(rgb,i,tone,a):
    j=np.flatnonzero(a>.012)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,935),age=90.,step=0.,kick=8.,slap=8.,note=8.,
                 place=0.,bag=0.,low=0.,line=0.,calls=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["unlatch"].pressed:
        v.update(age=0.,line=0.,calls=v["calls"]+1)
        if s.drop and f.track and f.track.phrase:
            v["calls"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    else:
        v["age"]+=b
        v["line"]=(v["line"]+b)%32
    age,t=v["age"],v["line"]
    answer=v["calls"]>1
    last=v["calls"]>=3
    v["kick"]=0. if e.kick else v["kick"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.20 and v["note"]>.45):
        v.update(note=0.,pitch=h.pitch,foot=-v["foot"])
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.23))
    low=v["low"]
    voice=max(h.level,np.exp(-v["note"]/.6))
    chorus=age<12 or s.drops and s.storm>.63
    wide=min(1.,max(0.,(12-age)/3))
    drive=max(s.drive,wide)
    outro=f.track and f.track.phrase and f.track.phrase.kind=="outro"
    left=f.track.remaining/s.span if outro and f.track.remaining is not None else 99
    # Short, uneven steps, then a long look back and a quick return.
    reach=1.90 if chorus or outro else min(1.84,1.26+.16*(s.scene%4)+.5*e.lift)
    pause=1. if 13<t<18 else 0.
    travel=min(1.,t/(8 if chorus else 13),max(0.,(30-t)/8))
    if wide:
        travel=.70+.3*min(1.,age/4)
    if outro:
        travel=min(1.,left/20)
    if f.pad["go back"].held:
        travel=0.
    goal=min(1.95,reach*travel*f.knob["stride"])
    if e.kick or h.note or e.beat or wide or outro:
        v["step"]=goal
    v["place"]+=(v["step"]-v["place"])*(1-np.exp(-b/(.25 if wide else .58)))
    pos=v["place"]
    target=2.04 if outro else 1.68 if wide and age>4 else max(.03,pos-.21)
    v["bag"]+=(target-v["bag"])*(1-np.exp(-b/.45))
    home=.18+.65*(1-travel)+.16*pause
    room=c["grey"]+(c["room"]-c["grey"])*home
    # The gate opens from its waist. Kick moves both leaves, bass casts
    # bars through them. A snap sends the bolt into the upper corners.
    i,y,r,front=v["post"],v["y"],v["right"],v["front"]
    opening=.13+.28*low+.27*e.thump
    opening+=wide*(.28+.16*np.sin(age*1.55))
    gap=np.abs(y)-opening
    gate=front & (r | (answer & (wide>0)))
    rail=(v["outer"] | (wide>.1))
    paint(rgb,i,c["night"],gate*rail*(gap>0)*(.37+.54*drive))
    paint(rgb,i,c["moon"],gate*(abs(gap)<.096)*(.62+.55*e.thump))
    paint(rgb,i,room,(~front & ~r)*(y<.1+.63*home)*(.25+.45*home))
    paint(rgb,i,c["room"],(front & ~r)*(y<-.45+.92*low)*(.36+.46*drive))
    j=v["joint"]
    paint(rgb,j,c["moon"],(v["side"][j]|answer)*(.20+.55*wide+.28*e.crack))
    paint(rgb,j,c["room"],(~v["side"][j])*(.14+.45*home))
    i,d=v["roof"],v["over"]
    bolt=abs(d-(1.94-1.64*min(1,v["slap"]*.93)))
    paint(rgb,i,c["brass"],(bolt<.22)*max(0.,1-v["slap"]*.65))
    paint(rgb,i,c["room"],(d<.22+.68*home)*(.3+.35*drive))
    if wide:
        sweep=abs(d-1.5) if answer else 1.95-d
        blade=abs(sweep-.47*(1-np.exp(-age/.85)))
        paint(rgb,i,c["moon"],(blade<.20)*wide)
        paint(rgb,i,c["night"],(blade<.28)*wide*.56)
    # Moonlight breaks into long strips on the floor. Third time the
    # light has got inside the room and runs the other way.
    i,d=v["floor"],v["along"]
    dist=2-d if not last else abs(d-1.5)
    throw=.25+.68*low+.49*e.thump+.61*wide
    slats=np.cos(14*dist-3*low-1.4*t) > -.26
    paint(rgb,i,c["night"],(dist<throw)*slats*(.36+.55*drive))
    paint(rgb,i,c["moon"],(abs(dist-throw)<.12)*(.34+.62*e.thump))
    paint(rgb,i,room,(d<home)*.44)
    dim=.18+.82*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*min(1.,.18+3*f.energy)*(.73+.37*wide)*(min(1.,left/24))
    # The silhouette sings on the front posts and trades sides on syllables.
    i=v["post"]
    lead=(r==(v["foot"]>0))
    centre=(v["pitch"]-.5)*1.16+.15*np.sin(t*.45)
    shadow=abs(y-np.where(lead,centre,-centre))
    length=(.11+.19*voice+.10*drive)*f.knob["shadow"]
    lit=s.hero_light*(.45+.55*dim)*min(1.,left/16)
    paint(rgb,i,c["rose"],front*(shadow<length)*np.where(lead,1.,.33+.46*wide)*lit)
    paint(rgb,i,c["heart"],front*lead*(shadow<.092)*voice*lit)
    i,d=v["floor"],v["along"]
    girl=abs(d-pos)
    bag=abs(d-v["bag"])
    rgb[i[(bag<.098)|(girl<.10)]]*=.04
    paint(rgb,i,c["case"],(bag<.075)*(1.22 if outro else .9)*s.hero_light)
    paint(rgb,i,c["brass"],(bag<.016)*.72*s.hero_light)
    paint(rgb,i,c["rose"],(girl<.09)*lit*1.1)
    paint(rgb,i,c["heart"],(girl<.04)*lit*(.6+.65*voice))
