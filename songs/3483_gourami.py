"""Two kissing gourami fight over the front rail. Each sax attack locks the
coral lips and one fish pushes the other round the bend. Kicks comb the weed
away from their tails and a clap spreads the fins. At the drop the mouths
collide, sending a pressure ring through the tank. The second fight breaks
out down at the gravel, with a second pair shoving the other way overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Snog", "artist": "Alex Bone", "bpm": 130.01, "seconds": 207}
SWATCHES = {"scale":"#ff6398", "silver":"#ffead9", "lip":"#ff081d",
            "weed":"#009762", "bubble":"#49ffd3"}
KNOBS = {"shove":Knob(1,.25,1.6), "fins":Knob(1,.4,1.6)}
PADS = {"smack":Pad("fire","lip"), "dive":Pad("toggle","bubble")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Measure along the glass from the middle of the lintel. The tail can
    # follow the nose round a right angle without changing length.
    front = np.flatnonzero((z>.78) & (cube.posts | cube.corners | (abs(x)<.85)))
    a,b = x[front],y[front]
    u = np.where(abs(a)<abs(b), np.where(b>0,a,4*np.sign(a)-a), np.sign(a)*(2-b))
    reeds = np.flatnonzero((cube.rails & (abs(x)>.83)) | (cube.posts & (z<0)))
    r = np.where(cube.posts[reeds], 2-y[reeds], np.where(y[reeds]>0,1-z[reeds],4+z[reeds]))
    return dict(score=Score(), hero=Hero("lead",285,760), front=front, u=u,
                flank=(abs(a)+abs(b)-abs(a*b) > .97), reeds=reeds, r=r,
                right=x[reeds]>0, laces=cube.diagonals & (z>0),
                rings=[np.sqrt(x*x+(y-sign)**2+(z-1)**2) for sign in (1,-1)],
                age=10., kick=9., snap=9., note=9., turn=0, push=0., goal=0.,
                clock=0., start=0, round=0, fan=1., dive=0., match=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,760), age=10., kick=9., snap=9., note=9.,
                 push=0., goal=0., start=0, round=0, dive=0., match=0., clock=0., turn=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,db=s.ear,f.dt/s.span
    v["clock"]+=db
    t=v["clock"]
    if s.drop:
        v.update(start=e.beats, round=s.drops, push=0., goal=0.)
        if f.track and f.track.phrase:
            v["round"]=max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                    for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    n=e.beats-v["start"]
    reverse=(v["round"]%2==0 and v["round"]>0) ^ f.pad["dive"].active
    act=(s.scene+int(reverse))%4
    impact=max(0.,min(1.,(10-s.since)/2))
    drive=max(impact,s.drive)
    build=max(0.,min(1.,1-s.togo/8)) if s.since>10 else 0.
    v["kick"]=0. if e.kick or s.drop else v["kick"]+db
    v["snap"]=0. if e.snap else v["snap"]+db
    v["note"]+=db
    attack=h.note or (h.on and abs(h.pitch-v.get("pitch",.5))>.22 and v["note"]>.24)
    if attack:
        v["turn"]+=1
        v["pitch"]=h.pitch
        v["note"]=0.
        side=(-1 if (v["turn"]//(1+n//8%2))%2 else 1)
        v["goal"]=side*(.31+.48*h.pitch)
    v["age"]+=db
    if s.drop or f.pad["smack"].pressed or (attack and s.storm>.56 and v["age"]>3.6 and n%4<2):
        v["age"]=0.
    age=v["age"]
    jab=np.exp(-v["note"]/.53)
    lock=max(h.level,jab,np.exp(-age/.84))
    v["push"]+=(v["goal"]*lock-v["push"])*(1-np.exp(-db/.16))
    shove=v["push"]*f.knob["shove"]*min(1.,age*2)
    recoil=.66*np.sin(np.pi*min(1.,age/1.64))**2
    gap=(.08+.26*(1-lock)+.09*np.sin(t*2.2)+.48*build)*(1-min(1.,lock*1.24))+recoil
    # The shoal dives round the front, pausing at each side in the long chorus.
    target=4*int(reverse)
    if s.storm>.58 and s.since>8:
        target+=(0, 1.86, -1.86, 0)[act] * (1-2*(n//16%2))
    if s.drop:
        v["dive"]=target
    v["dive"]+=(target-v["dive"])*(1-np.exp(-db/.73))
    centre=v["dive"]+.14*np.sin(.84*t)+shove
    fan=np.exp(-v["snap"]/.41)
    bass=min(1.,e.rumble*1.36)
    # Long green fronds with a bright severed tip on every low hit.
    i,r=v["reeds"],v["r"]
    sway=.24*np.sin(t*1.44+v["right"]*2)
    stem=np.abs((r+sway+.44*(n//8%2))%2.-1)
    blade=np.clip((.075+.215*bass+.07*drive-stem)*20,0,1)
    rgb[i]+=c["weed"]*(blade*(.28+.56*drive+.16*bass))[:,None]
    path=np.minimum(r,6-r)
    wave=np.clip((.33-abs(path-3.6*v["kick"]))*9,0,1)
    rgb[i]+=c["bubble"]*(wave*(.19+.61*drive))[:,None]
    rgb[v["laces"]]+=c["scale"]*(fan*drive*.8)
    if age<2.65:
        for k in ([0,1] if reverse else [0]):
            dist=v["rings"][k]-(.19+1.58*age)
            rim=np.clip((.32-abs(dist))*10,0,1)*min(1.,2.65-age)
            tone=(c["lip"] if not k else c["bubble"])*(.66+.46*impact)
            edge=(abs(dist)<.07)*rim
            for j in range(3):
                rgb[:,j]+=tone[j]*rim+c["silver"][j]*.75*edge
    rgb*=s.light*(1-.79*build)
    # Each fish has a black eye with one silver pupil, a slit between
    # the paired lips, a tapering flank and a fork that snaps open.
    i,u=v["front"],v["u"]
    second=max(impact,.83*drive if s.storm>.62 and (n//8%3==1 or reverse) else 0.)
    if second<.5:
        # Two fronds on the opposite sill bend away from the kick.
        weed=abs(abs((u-centre+4)%8-4)-3.44+.5*e.thump)
        leaf=np.clip((.16+.16*bass-weed)*20,0,1)
        rgb[i]+=c["weed"]*(leaf*drive*s.light*(.64+.32*bass))[:,None]
    v["match"]+=(second-v["match"])*(1-np.exp(-db/.31))
    for pair in range(2):
        strength=1. if not pair else max(impact,v["match"])
        if strength<.04:
            continue
        origin=centre if not pair else 4+v["dive"]-shove
        q=abs((u-np.float32(origin)+4)%8-4)-np.float32(gap)
        size=np.float32(.9+.13*bass if not pair else .72)
        d=q/size
        body=np.clip((.39-abs(d-.56))*18,0,1)
        body*=np.sqrt(np.maximum(0,1-((d-.56)/.42)**2))
        body*=np.where(v["flank"],1.,.48+.35*e.thump)
        eye=abs(d-.37)
        body[eye<.095]=0.
        fin=(d-.98)/np.float32(.27+(.23*e.thump+.39*fan)*f.knob["fins"])
        tail=((fin>0)&(fin<1))*(.34+.65*fin.clip(0,1))*(1-.81*((fin>.43)&(fin<.59)))
        lip=(d>.014)&(d<.14+.077*jab)
        glint=(eye<.033)|(lip&(d<.055))
        pink=c["scale"]*(.57+.21*drive+.28*impact)
        fincolour=(c["bubble"] if pair else c["lip"])*(.72+fan)
        blush=c["lip"]*(1.1+.42*lock)
        shine=c["silver"]*(.71+.51*jab)
        for j in range(3):
            fish=body*pink[j]+tail*fincolour[j]+lip*blush[j]+glint*shine[j]
            rgb[i,j]=np.maximum(rgb[i,j],fish*strength*s.hero_light*(1-.53*build))
    rgb*=min(1.,.22+f.energy*3)
