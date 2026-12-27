"""The sky falls in. A crack opens to the clap, a cobalt slab breaks off each
phrase and drops under gravity. Offbeat hats pick out chips. Each syllable
sends a white climber up the broken steps on the front posts. The bass pushes
them apart and the kick drives them back into the ground. At the drop the
ceiling collapses into a staircase. Later falls tip, alternate sides and run
backwards. At the top the climber steps out into black."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Ascension (feat. Vince Staples) - Nic Fanciulli Remix",
        "artist":"Gorillaz/Vince Staples/Nic Fanciulli","bpm":125.0,"seconds":369}
SWATCHES = {"sky":"#063aff","cobalt":"#0717ac","edge":"#279cff","ice":"#dffaff"}
KNOBS = {"gravity":Knob(1.,.48,1.8),"stride":Knob(1.,.45,1.65)}
PADS = {"landslide":Pad("fire","sky"),"climb":Pad("fire","ice")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    post = np.flatnonzero(cube.posts)
    rail = cube.rails | cube.corners
    def deck(mask):
        i = np.flatnonzero(mask)
        return (i,np.where(abs(z[i])>abs(x[i]),x[i],z[i]),z[i]>.75,
                abs(x[i])>abs(z[i]),np.sign(x[i]))
    return dict(score=Score(),hero=Hero("voice",295,705),post=post,
                y=y[post],x=np.sign(x[post]),front=z[post]>0,
                ceiling=deck(rail & (y>0)),ground=deck(rail & (y<0)),
                kick=9.,crack=9.,leap=9.,hat=9.,count=0,phase=-1,lo=0.,last=0.,
                step=0,foot=0,fall=99.,drop=0,loose=99.,rung=0,clock=0.,
                side=1,previous=1,lean=0.,base=-.76,dest=-.76,position=-.76,pitch=.4)


def add(rgb,i,col,amt):
    j = np.flatnonzero(amt>.004)
    rgb[i[j]] += col*amt[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,705),kick=9.,crack=9.,leap=9.,hat=9.,step=0,foot=0,
                 count=0,phase=-1,fall=99.,loose=99.,rung=0,drop=0,base=-.76,dest=-.76,
                 position=-.76,lo=0.,last=0.,lean=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(count=e.beats,drop=s.drops,step=0,foot=0,rung=0,position=-.76,lo=0.,last=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["count"]
    mode = (s.scene+v["drop"]-1)%4
    mirror = 1-2*(n//8%2)
    double = bool(n//16%2)
    v["clock"] += b
    t = v["clock"]
    v["fall"] = 0. if s.drop or f.pad["landslide"].pressed else v["fall"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.beat and n%8==0:
        v.update(loose=0.,rung=(v["rung"]+1)%4)
    else:
        v["loose"] += b
    fall = v["fall"]
    avalanche = min(1.,max(0.,(11-fall)/2))
    live = min(1.,.15+3*f.energy)
    go = max(avalanche,s.drive)
    near = max(0.,min(1.,1-s.togo/8))
    # The low line moves only on occupied sixteenths between the kicks.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    slot = int(phase*4)%4
    bass = min(1.,max(f.audio.bass,e.rumble))
    v["hat"] += b
    if slot!=v["phase"]:
        v["phase"] = slot
        if slot==2 and e.air>.035:
            v["hat"] = 0.
        if slot and bass>.17:
            v["foot"] += mirror
            v["last"] = bass*(1 if v["foot"]%2 else -1)
        elif not slot:
            v["last"] = 0.
    v["lo"] += (v["last"]-v["lo"])*(1-np.exp(-b/.07))
    v["lean"] += (mirror-v["lean"])*(1-np.exp(-b/.38))
    kick,crack = v["kick"],v["crack"]
    crush = np.exp(-kick/.28)
    sub = v["lo"]
    # Strip the high ledges back to bare edges when the low end disappears.
    quiet = (1-go)*min(1.,s.calm/6)
    # Ceiling splits at the snare. Dislodged tiles leave dark holes.
    j,u,front,depth,x = v["ceiling"]
    centre = .24*v["lean"] if double else 0.
    r = abs(u-centre)
    tile = np.floor((u+1)*2).astype(int).clip(0,3)
    missing = (tile==v["rung"]) & (v["loose"]<5)
    fissure = min(1.,crack*1.55)
    torn = abs(r-fissure)<.17
    roof = (abs(2*u-np.rint(2*u))>.23) & ~missing & (r>.16+.32*e.crack)
    blue = front | (depth & (x==mirror) & double & (u>.15))
    add(rgb,j,c["cobalt"],roof*blue*(.38+.55*go)*(1-.62*quiet)*(1-.66*avalanche))
    add(rgb,j,c["edge"],torn*(front | (depth & (x==mirror)))*max(0.,1-crack)*(.53+.45*go))
    # Distinct little offbeat cuts travel across the two side rails.
    hat = max(0.,1-3.9*v["hat"])*min(1.,3.6*e.air)
    chips = abs(4*u+.25*mirror-np.rint(4*u+.25*mirror))<.14
    add(rgb,j,c["ice"],chips*depth*hat*.58)
    if avalanche:
        add(rgb,j,c["sky"],(r>.15)*(r<.84)*front*avalanche*max(0.,1-fall))
    # Floor plates meet at the kick, recoil in different directions with
    # the subsequent bass notes. Alternate bars split the plate in two.
    j,u,front,depth,x = v["ground"]
    at = abs(u) if not double else abs(abs(u)-.49)*1.8
    impact = abs(at-.85*min(1.,kick*1.64))<.21
    add(rgb,j,c["edge"],impact*(front | (depth & (x==-mirror)))*max(0.,1-kick)*(.35+.65*go))
    shift = u-.42*sub
    base = abs(shift-.6*np.rint(shift/.6))<.059+.057*bass
    add(rgb,j,c["sky"],base*(front | (depth & (x==-mirror) & (u>0)))*(.25+.69*go)*(1-.78*quiet))
    add(rgb,j,c["cobalt"],(abs(u)<.08+.32*bass)*~front*~depth*go*.52)
    # Four actual landings. A short bounce follows each collision.
    i,y,x,front = v["post"],v["y"],v["x"],v["front"]
    field = np.zeros_like(y)
    lip = np.zeros_like(y)
    weight = np.where(front,1.,.16 if double else .065).astype(np.float32)
    tick = f.knob["gravity"]
    for k in range(4):
        hand = 1-2*(k%2)
        side = hand*v["lean"]
        target = -.68+.405*k
        delta = (.12 if mode in (1,3) else .045)*x*side
        if mode==2:
            delta = .11*np.sin(t*1.58+k*1.6)*x
        if mode==3 and double:
            target = -target
        ledge = target+delta+.115*sub*hand-.12*crush
        if fall<6:
            delay = .34*k if mode==0 else .44*(3-k)
            if mode in (1,3):
                delay += .48*(x!=hand)
            progress = np.maximum(0.,(fall*tick-delay)/1.24)
        else:
            progress = v["loose"]*tick/1.73 if v["rung"]==k else 4.
        bounce = np.clip((progress-1)*3,0,1)
        height = 1.08+(ledge-1.08)*np.minimum(1.,progress)**2+.32*bounce*(1-bounce)
        gap = y-height
        width = .072+.037*bass+.034*avalanche
        visible = (x==hand*mirror) | (avalanche>.1) | (double & (k==1)) | (mode==2 and k==3)
        mask = visible & (abs(gap)<width)
        field[mask] = 1-.85*quiet if k!=v["step"] else 1
        lip[mask & (gap>width-.052)] = 1
    add(rgb,i,c["sky"],field*weight*(.4+.55*go))
    # Splinters of the falling slab hang in the air for a fraction of a beat.
    if fall<3.5:
        shards = abs(y-.86+1.46*((fall*.86+.12*x)%1)**2)<.18
        add(rgb,i,c["edge"],shards*front*(1-fall/3.5)*.86)
    add(rgb,i,c["edge"],lip*weight*(.32+.61*go))
    kickwave = abs(y+.86-1.97*min(1.,kick*1.42))<.155
    add(rgb,i,c["edge"],kickwave*weight*max(0.,1-1.32*kick)*go)
    rgb *= live*s.light*(1-.84*near)
    # A sung attack gives the climber a new foothold. Scoop up and land
    # on the pitch, with a broken blue trail left below the boot.
    v["leap"] += b
    if h.note or (h.on and v["leap"]>.32 and abs(h.pitch-v["pitch"])>.21) or f.pad["climb"].pressed or s.drop:
        v["step"] = (v["step"]+1)%5
        if s.drop:
            v["step"] = 0
        k = v["step"]
        v.update(leap=0.,base=v["position"],previous=v["side"],pitch=h.pitch,
                 dest=-.68+.36*k+.09*(h.pitch-.5),side=mirror*(1 if k%2==0 else -1))
    p = min(1.,v["leap"]/.46)
    rise = .68*p*(1-p)*f.knob["stride"]
    v["position"] = v["base"]+(v["dest"]-v["base"])*p+rise
    hot = max(h.level,np.exp(-v["leap"]/.36))
    here = x==v["side"]
    ball = abs(y-np.clip(v["position"],-.72,.72))
    bright = live*s.hero_light*(.36+.64*(1-near))
    leave = max(0.,1-1.8*p) if v["step"]==4 else 1.
    add(rgb,i,c["ice"],(ball<.076+.077*hot)*here*front*(.61+.56*hot)*bright*leave)
    tail = abs(y-v["base"])<.19
    add(rgb,i,c["edge"],tail*front*(x==v["previous"])*(1-p)*bright)
    if v["step"]==4:
        j,u,face,depth,x = v["ceiling"]
        path = abs(u-v["side"]*(1-1.35*max(0.,p-.3)))
        add(rgb,j,c["ice"],face*(path<.15)*bright*min(1.,(1-p)*3))
