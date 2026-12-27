"""Love Generation. A ladle of gold flung across the frame writes each whistle
in a mint arc. Where it strikes, a flower opens in three directions at once.
Bass curls the petals back and the clap shakes out ruby seeds. In the break
only two blooms pass the whistle. Eight throws meet on the drop, then the
flowers turn inside out, catching their own seeds above the ground."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Love Generation - Radio Edit", "artist": "Bob Sinclar", "bpm": 128.0, "seconds": 208}
SWATCHES = {"petal":"#ffcb06","pollen":"#fffbc2","seed":"#ff0045","whistle":"#17ffc4"}
KNOBS = {"bloom": Knob(1.,.55,1.55),"hang": Knob(1.,.6,1.75)}
PADS = {"fling": Pad("fire","whistle"),"bouquet": Pad("fire","petal")}
ORDER = ((3,5,7,1),(7,3,1,5),(5,1,3,7))


def setup(cube):
    p = Place(cube)
    # Each corner owns three half edges. Stagger the outer petals by strip.
    r = np.minimum(1.,p.arm).astype('f')
    bias = (.10*p.lane+.04*np.sin(14*p.arm+6*p.lane)).astype('f')
    throws = {}
    for j in (1,3,5,7):
        for bit in (2,4):
            i,u = cube.route(j^bit,j)
            throws[j,bit] = i,u.astype('f')
    return dict(score=Score(),hero=Hero("lead",530,1270),r=r,idx=p.near,
                petal=r+bias, diag=cube.diagonals,grain=p.grain, toss=throws,
                front=(p.near%2==1), top=(p.y>0), post=cube.posts,
                age=np.full(8,20.,'f'), power=np.zeros(8,'f'), kick=9.,clap=9.,
                pitch=.4, note=9.,last=1,flight=[],time=0.,low=0.,start=0,all=99.,turn=0)


def dye(rgb,c,weight):
    for ch in range(3):
        rgb[:,ch] += weight*c[ch]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",530,1270),flight=[],kick=9.,clap=9.,note=9.,all=99.,start=0,turn=0)
        v["age"].fill(20.)
        v["power"].fill(0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"] += b
    v["note"] += b
    v["all"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    if s.drop:
        v["start"] = e.beats
        v["turn"] = s.drops
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    if s.drop or f.pad["bouquet"].pressed:
        v["all"]=0.
    n=e.beats-v["start"]
    act=(s.scene+v["turn"])%3
    reverse = v["turn"]==2
    burst = max(0.,min(1.,9-v["all"]))
    drive = max(s.drive,burst)
    order = ORDER[act]
    if n//8%2:
        order = order[::-1]

    def open_flower(j, power):
        v["age"][j],v["power"][j] = 0.,power

    if v["all"]==0. or (burst and e.beat and n%2==0):
        open_flower(slice(None),1.)
    elif e.kick and drive>.24:
        j=order[n%4]
        open_flower(j,1.)
        open_flower(j^6,.83)
        if n//16%2 or act==0:
            open_flower(j^1,.66)
    if e.snap and drive>.24:
        open_flower(order[(n+1)%4],.93)
    # Catch legato pitch changes too. The first hit is immediate, then
    # the glowing spoon travels to the far corner and sets it blooming.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.13 and v["note"]>.24) or f.pad["fling"].pressed:
        j = v["last"] ^ (4 if h.pitch>.42 else 2)
        v.update(note=0.,pitch=h.pitch,last=j)
        open_flower(j^(2 if h.pitch<=.42 else 4),1.)
        v["flight"] = v["flight"][-3:]+[[0.,j,4 if h.pitch>.42 else 2]]
    for q in v["flight"]:
        old=q[0]
        q[0]+=b
        if old<.56<=q[0]:
            open_flower(q[1],1.)
    v["flight"]=[q for q in v["flight"] if q[0]<1.]

    j,r,d=v["idx"],v["r"],v["petal"]
    front=v["front"]
    t,low,k,snap=v["time"],v["low"],v["kick"],v["clap"]
    # Ruby calyx. Bass folds the outside of one diagonal pair inwards.
    chosen = ((j==order[0]) | (j==order[1]))
    curl = .19+.19*low+.08*np.sin(t*1.57)
    heart = (d<curl) & (chosen | ((j==v["last"]) & v["diag"]))
    dye(rgb,c["seed"],heart*(.46+.5*drive))
    # Shallow bowl, bright lip, black gap and a scalloped second shell.
    age=v["age"][j]
    full=v["power"][j]*np.clip((1.67-age)*1.75,0,1)
    full *= np.where(front,1.,.63*(v["post"] | v["diag"] | ((burst>.2) & (v["grain"]>.6))))
    phase=np.minimum(1.,age/1.3)
    radius=.17+.75*phase*(2-phase)
    if reverse or act==2:
        radius=np.where(v["top"],1.12-radius,radius)
    dist=abs(d-radius)
    w=(.109+.037*low+.012*burst)*f.knob["bloom"]
    petals = (dist<w) | ((abs(dist-.36)<.048) & (drive>.5) & (act==1) & chosen & (burst<.1))
    dye(rgb,c["petal"],petals*full*(.75+.25*drive))
    dye(rgb,c["pollen"],(dist<.052)*full*.63)
    # Kick pushes the mass to the tips, hat throws pollen just beyond it.
    if k<.82:
        edge = .17+.94*(1-(1-k/.82)**2)
        hit = (abs(r-edge)<.115) & (chosen | (front & (n//8%2==1)))
        dye(rgb,c["petal"],hit*drive*(1-.45*k))
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.54)*6)
    dye(rgb,c["pollen"],(r>.78)*front*(v["grain"]>.64)*hat*drive*.72)
    # Seeds fly off the rim, stall and drop. The second shower rebounds.
    q=snap/f.knob["hang"]
    if q<1.65:
        pos=.88-.65*(q-.42)**2
        if reverse:
            pos=.22+abs(pos-.22)
        rain = (abs(d-pos)<.115) & front & (v["grain"]<.59)
        dye(rgb,c["seed"],rain*min(1.,(1.65-q)*2)*(.35+.65*drive))
    if burst:
        # Opposing heads touch at the middle of the beams.
        meet = (r>.79+.10*np.sin(v["all"]*np.pi)) & (front if n%2 else v["post"])
        dye(rgb,c["whistle"],meet*burst*.78)
    rgb *= s.light*(.18+.82*max(0.,min(1.,s.togo/8)))
    # The whistle hangs in the throat of its last flower between notes.
    bud=(j==v["last"]) & (r<.27+.31*h.level)
    dye(rgb,c["whistle"],bud*(.46+.54*h.shine)*s.hero_light)
    for age,target,bit in v["flight"]:
        i,u=v["toss"][target,bit]
        diff = age/.56-u
        trail = np.clip(1-diff/.57,0,1)*(diff>-.08)
        rgb[i] = rgb[i]*(1-trail[:,None]) + (trail*s.hero_light)[:,None]*c["whistle"]
        rgb[i] += (abs(diff)<.08)[:,None]*c["pollen"]*s.hero_light
    rgb *= min(1.,.15+3.6*f.energy)
