"""A limp washing-up glove with a thumb across the sill. The bass inflates
four fingers at different rates, with a squeaking cuff on each kick. The
others curl down in the build. One orange finger shoots to the roof and
buckles over it on impact. Next time it changes hands and finally both
front fingers spring loose, swapping the insult back and forth."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Middle Finger", "artist": "Dog Blood", "bpm": 124.0, "seconds": 218}
SWATCHES = {"latex":"#d9ec02", "dirty":"#808300", "rude":"#ff3800", "shine":"#fff89d"}
KNOBS = {"inflate": Knob(1.,.45,1.55), "wobble": Knob(1.,0.,2.)}
PADS = {"salute":Pad("fire","rude"), "pinch":Pad("hold","latex")}


def setup(cube):
    x,y,z = cube.xyz01.T
    base = np.flatnonzero(cube.rails & (y<.5))
    fingers = np.flatnonzero(cube.posts | cube.corners)
    roof = np.flatnonzero(cube.rails & (y>.5))
    across = abs(x-.5)<abs(z-.5)
    rail = np.where(across,x,z)
    side = (x>.5).astype(int)+2*(z<.5)
    # The front two fingers have separate creases on each longitudinal rod.
    return dict(hero=Hero("bass",55,253), score=Score(), fingers=fingers, y=y[fingers],
                column=side[fingers], seam=(x[fingers]+z[fingers]-np.rint(x[fingers]+z[fingers]))*4,
                knit=cube.diagonals[fingers], outer=z[fingers]>.97, roof=roof, corner=side[roof],
                bend=np.minimum(rail[roof],1-rail[roof]), base=base,
                u=rail[base], sill=across[base]&(z[base]>.5), rear=across[base]&(z[base]<.5),
                clock=0., kick=99., slap=99., hit=99., launch=99., air=np.zeros(4),
                lift=np.zeros(4), turn=0, start=0, side=0, pressure=0., shot=0)


def put(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=99.,slap=99.,hit=99.,launch=99.,pressure=0.,start=0,shot=0,hero=Hero("bass",55,253))
        v["lift"].fill(0)
        v["air"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["hit"] += b
    v["launch"] += b
    if s.drop or f.pad["salute"].pressed:
        shot = s.drops
        if s.drop and f.track and getattr(f.track,"phrases",None):
            ph = f.track.phrases
            shot = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12)
        v.update(launch=0.,start=e.beats,shot=max(1,shot),kick=0.,slap=0.)
        v["air"] *= .15
    t,k,clap,r = v["clock"],v["kick"],v["slap"],v["launch"]
    n,shot = e.beats-v["start"],v["shot"]
    swap,flip = n//8%2,n//16%2
    scene = (s.scene+shot)%3
    main = (shot+swap)%2
    burst = min(1.,max(0.,(12-r)/4))
    go = max(s.drive,burst)
    alive = min(1.,.18+3*f.energy)
    pinch = min(1.,max(0.,s.togo/6))*(.16 if f.pad["pinch"].held else 1.)
    salute = (r<12 or (shot and s.storm>.58 and go>.4)) and not f.pad["pinch"].held
    # Air stays trapped until the seams open. Each new growl finds
    # a different finger, then rattles the whole hand as the pitch bends.
    if h.note or (h.on and abs(h.pitch-v["pressure"])>.21 and v["hit"]>.24):
        v["turn"] = (v["turn"]+1)%4
        v["side"] = (0,3,1,2)[v["turn"]] ^ swap
        v["hit"],v["pressure"] = 0.,h.pitch
        v["air"][v["side"]] = 1.
        v["air"][v["side"]%2] = 1.
    v["air"] *= np.exp(-b/(2.8 if go>.45 else 1.1))
    breath = max(h.level,e.rumble)
    shake = f.knob["wobble"]
    age = v["hit"]
    idx = np.arange(4)
    order = np.array([.0,2.3,4.4,1.4])
    flex = .5+.5*np.sin(t*(1.5 if scene else .76)+order+np.pi*flip)
    target = (.08+go*(.18+.19*flex)+.25*v["air"]+.16*breath)*pinch
    target *= f.knob["inflate"]
    target += .20*np.exp(-k/.32)*go + .07*np.sin(14*age+order)*np.exp(-age)*shake
    if scene==2:
        target *= np.where(idx%2==swap,1.,.62)
    proud = (idx==main) | ((idx<2)&(shot>=3)&(r<8 or bool(flip)))
    if salute:
        target *= .43
    v["lift"] += (np.clip(target,.09,.89)-v["lift"])*(1-np.exp(-b/.18))
    tall = v["lift"].copy()
    if salute:
        rise = min(1.,r/.57)
        tall[proud] = .19+.95*(1-(1-rise)**2)+shake*(.14*np.sin(12*r)*np.exp(-r/3)-.14*e.crack)
    else:
        proud[:] = False
    # Latex with a tight rolled tip, two dark knuckle folds and a narrow
    # specular streak. A kick forces a bubble up under the skin.
    i,y,which = v["fingers"],v["y"],v["column"]
    orange = proud[which]
    height = tall[which]+.066*v["seam"]*np.sin(8*t+which)*shake
    gap = height-y
    palm = np.clip(gap*30+.6,0,1)
    fold = (abs(gap-.21)<.023)|(abs(gap-.29)<.015)
    shade = np.where(which<2,1.,.13)
    skin = palm*(~fold)*np.where(which<2,1.,.095)
    skin *= (~v["knit"]) | (y>.5) | orange
    put(rgb,i,c["latex"],skin*(~orange)*(.29+.25*go+.17*breath))
    put(rgb,i,c["rude"],skin*orange*1.18)
    put(rgb,i,c["shine"],(abs(gap-.05)<.047)*np.where(which<2,1.,.28*v["air"][which])*(.51+.36*h.level))
    put(rgb,i,c["shine"],v["outer"]*orange*skin*(.10+.09*np.sin(5*t+y*6)))
    bubble = np.clip((.138-abs(y-1.46*k))*17,0,1)
    put(rgb,i,c["rude"],bubble*go*shade*(~orange)*.97)
    put(rgb,i,c["latex"],bubble*orange*.42)
    # The thumb is laid sideways across the front. The cuff squeezes
    # in from either side, with black concertina folds behind its lip.
    j,u = v["base"],v["u"]
    thumb = 1-u if main else u
    end = .33+.28*breath+.19*h.pitch+.1*np.sin(t*2.5)
    cuff = abs(u-.5)
    rib = abs(cuff*7-1.5*e.thump-np.rint(cuff*7-1.5*e.thump))<.122
    put(rgb,j,c["dirty"],rib*(.43+.46*go)*np.where(v["rear"],.08,1.))
    put(rgb,j,c["latex"],v["sill"]*(thumb<end)*(abs(thumb-end+.24)>.055)*(.45+.28*breath))
    put(rgb,j,c["shine"],v["sill"]*(abs(thumb-end)<.062)*.9)
    pump = np.clip((.078-abs(cuff-.43*min(1.,k*1.8)))*18,0,1)*max(0.,1-k)
    put(rgb,j,c["rude"],pump*go)
    # A slap stretches the tips across the roof and lets them recoil.
    j,d,tip = v["roof"],v["bend"],v["corner"]
    front = np.where(tip<2,1.,.09)
    snap = np.clip((.115-abs(d-.86*clap))*19,0,1)
    put(rgb,j,c["latex"],snap*front*go*.78)
    if salute:
        spill = (.20+.124*np.sin(9*r)*shake+.095*breath)*min(1.,max(0.,(r-.31)*3.5))
        put(rgb,j,c["rude"],proud[tip]*(d<spill)*1.07)
        put(rgb,j,c["shine"],proud[tip]*(abs(d-spill)<.044)*.90)
    rgb *= s.light*(.20+.80*pinch)*(1-.13*h.shine)
    # The squeeze leaves a clean hot collar at the pitch of the growl.
    hot = np.where(orange,.35+.5*h.pitch,np.minimum(.84,height-.07))
    select = (which==v["side"]%2)|orange
    collar = select*(abs(y-hot)<.079+.032*h.level)
    put(rgb,i,c["shine"] if salute else c["rude"],collar*max(.35*h.level,np.exp(-age/.57))*s.hero_light)
    rgb *= alive
