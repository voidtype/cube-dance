"""A lilac-breasted roller showing off. Each call folds a turquoise wing
and beats the bird higher. It hangs under the lintel while the updraft dies.
The short opening chorus gets one barrel roll. At the big drop the bird
tumbles from post to post, showing blue flight feathers on each bank, then
skims the grass. On the return a second bird dives up into the first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "High Roller - Far Too Loud Remix", "artist": "Pegboard Nerds, SPLITBREED",
        "bpm": 128.0, "seconds": 243}
SWATCHES = {"breast":"#d777ff", "pin":"#fbe5ff", "wing":"#00e6ec",
            "blue":"#1642ff", "dusk":"#6323d5"}
KNOBS = {"span":Knob(1,.54,1.48), "bank":Knob(1,.3,1.55)}
PADS = {"dive":Pad("fire","blue"), "flock":Pad("hold","breast")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype('f')/1.3).T
    return dict(hero=Hero("lead",310,860), score=Score(), x=x, y=y, z=z,
                lane=g.lane.astype('f'), diag=cube.diagonals,
                post=np.flatnonzero(cube.posts|(cube.corners&(z>0))),
                top=np.flatnonzero((y>.77)&(z>.76)), base=np.flatnonzero((y<-.77)&(z>.76)),
                sides=np.flatnonzero(cube.rails&(abs(z)<.77)),
                kick=9.,snare=9.,call=9.,pitch=.5,alt=-1,start=0,flight=0,
                air=0.,wind=0.,lift=0.,bass=0.,manual=99.,phase=0.)


def draw(rgb,i,colour,value):
    j = np.flatnonzero(value>.008)
    if j.size:
        rgb[i[j]] += colour*value[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,860),kick=9.,snare=9.,call=9.,pitch=.5,alt=-1,
                 start=0,flight=0,air=0.,wind=0.,lift=0.,bass=0.,manual=99.,phase=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, flight=s.drops, air=0., manual=99.)
        if f.track and f.track.phrase:
            v["flight"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
    v["manual"] = 0. if f.pad["dive"].pressed else v["manual"]+dt
    n = e.beats-v["start"]
    flight,age = v["flight"], min(s.since,v["manual"])
    show = max(0.,min(1.,(10-age)/2))
    go = max(show,s.drive)
    fly = bool(show or (s.drops and s.storm>.61 and s.togo>16))
    mirror = -1 if n//8%2 else 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snare"] = 0. if e.snap else v["snare"]+dt
    k,sn = v["kick"],v["snare"]
    v["call"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["call"]>.26):
        v.update(pitch=h.pitch,call=0.,alt=-v["alt"])
        v["lift"] += .13+.19*h.pitch
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.13))
    bass = v["bass"]
    voice = max(h.level*.83,np.exp(-v["call"]/.42))
    v["wind"] += dt*(.28+.48*go+.41*bass)
    v["air"] += (v["lift"]-v["air"])*(1-np.exp(-dt/.14))
    v["phase"] += dt
    t = v["phase"]
    # Short flaps, long glide. During the build the two wingtips come
    # together at the top and stop there until the music tips them over.
    high = max(0.,min(1.,(23-s.togo)/18))
    up = (v["air"]*.43+t*.065)%1
    centre = (-.67+1.43*np.sin(up*np.pi)**2)*(1-high)+.89*high
    roll = v["alt"]*mirror*(.36+.56*voice)*(1-high)
    dive = pull = 0.
    if fly:
        period = (8, 4, 8, 16)[s.scene%4]
        p = (age%period)*8/period
        dive = min(1.,p/4.4)
        pull = max(0.,1-abs(p-4.55)/1.27)
        centre = .92-1.76*(dive**1.45) + 1.76*np.sin(np.pi*.5*max(0.,(p-4.4)/3.6))**2
        turns = 1 if flight==1 else 2 if n//16%2==0 else 3
        roll = np.cos(p*np.pi*turns/2.2)*mirror
        if s.scene%4==2:
            roll = np.sin(2*np.pi*p/4+np.pi*v["pitch"])
    bank = roll*f.knob["bank"]
    twin = f.pad["flock"].held or (flight>=3 and fly) or (fly and s.scene%4==3)

    # A compression wave on the ground, splitting on each kick. The
    # approaching bird leaves two low parallel streaks at the pullout.
    i = v["base"]
    x = v["x"][i]
    wave = abs(abs(x)-(.085+1.25*k))
    draw(rgb,i,c["blue"],(wave<.197+.092*bass)*max(0.,1.23-k*1.36)*(.36+.56*go))
    draw(rgb,i,c["wing"],(wave<.095)*max(0.,1-k)*go*.72)
    if pull:
        draw(rgb,i,c["breast"],(abs(x)<.96)*pull*.8)
        draw(rgb,i,c["pin"],(abs(x-(p-4.55)*mirror)<.28)*pull*.77)

    # Three flight feathers seen edge on. The clap scissors them open
    # across the roof. A thin offbeat reflection moves down the side rails.
    i = v["top"]
    x = v["x"][i]
    scissor = abs(abs(x)-.83+min(1.,sn*1.45)*.83)
    draw(rgb,i,c["wing"],(scissor<.208)*max(0.,1-sn)*(.44+.46*go))
    draw(rgb,i,c["breast"],(scissor<.105)*max(0.,1-sn)*go*.62)
    if high or (fly and age<1.3):
        perch = max(high,max(0.,1-age/1.3))
        folded = abs(x-.16*np.sin(v["wind"]*1.6))
        draw(rgb,i,c["breast"],(folded<.37)*perch*.87)
        draw(rgb,i,c["pin"],(folded<.13)*perch*(.45+.5*voice))
    i = v["sides"]
    z,y = v["z"][i],v["y"][i]
    gust = z*1.48+.45*v["wind"]*np.sign(y)
    vane = abs(gust-np.rint(gust))
    hat = min(1.,e.air*4)*max(0.,1-abs(f.audio.beat-.53)*5)
    draw(rgb,i,c["blue"],(vane<.078+.064*bass)*(.23+.50*go)*np.where(y>0,1.,.58))
    draw(rgb,i,c["wing"],(vane>.398)*hat*.65)

    # The updraft is sucked into the wake on the descent. Bass opens
    # dark gaps between successive ribs. Only one side gets the hard bank.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    side = np.sign(x)
    front = z>0
    depth = np.where(front,1.,.163).astype('f')
    a = y*(1.18+.49*(n//16%2))-.63*v["wind"]+.31*side*mirror+.19*v["lane"][i]
    rib = abs(a-np.rint(a))
    draw(rgb,i,c["dusk"],(rib<.069+.084*bass)*depth*(.32+.42*go))
    wake = abs(y+.87-1.92*k+side*bank*.22)
    draw(rgb,i,c["blue"],(wake<.192)*depth*(.25+.54*go)*max(0.,1-k))
    if fly:
        tip = ((side*roll>0) ^ (y<0)) & v["diag"][i]
        draw(rgb,i,c["wing"],tip*(.39+.41*abs(roll))*max(show,.62))
    rgb *= s.light*(.15+.85*min(1.,max(0.,s.togo/8)))

    # A lilac breast with a white throat, turquoise primaries and dark
    # slits between the blue tips. The pitch of each call shifts the joint.
    face = s.hero_light*(.49+.26*go+.25*show)
    for sign in (1,-1) if twin else (1,):
        joint = centre*sign+.23*side*bank*(1-abs(centre))+.24*(v["pitch"]-.5)*(1-high)
        delta = (y-joint)*sign
        near = side*roll*sign>0
        strength = np.where(near,1.,.075+.30*(1-abs(roll)))*depth
        width = f.knob["span"]*(.25+.21*voice+.17*bass+.15*show)*(1-.57*high)
        feather = abs(delta-.15*side*bank)
        vanes = (feather<width)&(np.sin(23*feather+3*side*bank)>-.39)
        draw(rgb,i,c["blue"],vanes*strength*face)
        quill = (abs(delta+.32*sign)<.11)&near&front
        draw(rgb,i,c["wing"],quill*np.exp(-v["call"]/.29)*face)
        draw(rgb,i,c["wing"],(abs(feather-width)<.070)*strength*face*(.74+.28*voice))
        breast = (abs(delta)<.164+.073*voice)&near&front
        rgb[i[breast]] *= .08
        draw(rgb,i,c["breast"],breast*face*(.89+.34*voice))
        draw(rgb,i,c["pin"],breast*(abs(delta)<.076)*voice*face)
    rgb *= min(1.,.17+f.energy*3.5)
