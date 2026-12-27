"""Two stemmed glasses on a long plum table. One is clear and the other
poisoned. A glove turns the table under cover of shadow, and every syllable
points the blame at one glass with a glint on its lip. The rims meet overhead
on the drop, spilling wine down the frame in forked cracks. The second toast
shatters the table too. At the last clink the poison is in both glasses."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Blame You - Original Mix", "artist":"Mefjus/Zoe Klinck", "bpm":172.0, "seconds":368}
SWATCHES = {"wine":"#be0055", "split":"#ff116b", "venom":"#aaff12", "clear":"#bfa8df",
            "glint":"#fff8ff"}
KNOBS = {"pour":Knob(1.,.32,1.48), "fracture":Knob(1.,.4,1.6)}
PADS = {"toast":Pad("fire","glint"), "switch":Pad("toggle","venom")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # From the foot of each post, over the lintel to the point of contact.
    face = (z>.97)&(y>=-1.01)&(cube.posts|cube.corners|(abs(x)<1.))
    j = np.flatnonzero(face)
    a = abs(x[j])
    u = np.where(y[j]>a,3.9-a,1.3+y[j])
    outer = np.where(y[j]>a,y[j]>1.15,a>1.15)
    floor = np.flatnonzero((y<-.97)&~cube.posts)
    # Choose a different fault line on each chord. Breaks branch at the
    # corner Xs and travel at a different speed down each strip.
    run = np.zeros(cube.n,int)
    for n,r in enumerate(cube.runs):
        run[r] = n
    noise = cube.rng.uniform(-1.,1.,len(cube.runs))[run].astype(np.float32)
    gap = (1.3-y)+.58*(1.3-z)+.38*abs(x)
    vein = gap+.13*noise+.13*np.sin(7*gap+5*noise)
    return dict(hero=Hero("voice",280,925),score=Score(),x=x,y=y,z=z,j=j,u=u,
                outer=outer, side=np.sign(x[j]), rear=z[j]<1.15, floor=floor,
                top=np.flatnonzero((y>.98)&(z<.98)), cross=cube.diagonals,
                crack=vein, lane=noise, weight=np.where(z>.85,1.,.53).astype(np.float32),
                beat=0, tap=8., snap=8., t=0., call=8., low=0., turn=0.,
                toast=99., count=0, hand=1, point=1, sling=0.)


def light(rgb,indices,colour,a):
    hit = np.flatnonzero(a>.015)
    rgb[indices[hit]] += colour*a[hit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,925),beat=0,tap=8.,snap=8.,t=0.,call=8.,low=0.,
                 turn=0.,toast=99.,count=0,hand=1,point=1,sling=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["toast"] += b
    if s.drop:
        v.update(beat=e.beats,count=s.drops)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not r or f.track.phrases[r-1].kind!="chorus")
                             for r,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.08)
    if s.drop or f.pad["toast"].pressed:
        v["toast"] = 0.
    n = e.beats-v["beat"]
    v["tap"] = 0. if e.kick or s.drop else v["tap"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.135))
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["sling"])>.21 and v["call"]>.34):
        v.update(call=0.,point=-v["point"],sling=h.pitch)
    t,k,p,low = v["t"],v["tap"],v["snap"],v["low"]
    age = v["toast"]
    hit = np.clip((10-age)*.5,0.,1.)
    go = max(s.drive,hit)
    loud = max(hit,s.storm*(s.drops>0))
    two = v["count"]>=2
    together = v["count"]>=3 and loud>.5 and n//16%2==0
    lift = min(1.,max(0.,1-s.togo/5))
    # The last five beats bring the lips together, slowly at first.
    rise = max(lift**2,max(0.,1-max(0.,age-.42)/1.45)**2)
    bounce = max(0.,1-k/.88)
    jump = 4*bounce*(1-bounce)
    bite = max(h.level,np.exp(-v["call"]/.4))
    # The hand rotates the table. Change ownership behind the shadow.
    speed = 8 if s.scene%2 else 16
    v["turn"] += b*(.62+.38*go)/speed
    sweep = v["turn"]%1
    palm = np.clip(1.15-abs(sweep-.5)*6,0,1)
    switch = (-1 if f.pad["switch"].active else 1)*(-1 if int(v["turn"]+.5)%2 else 1)

    # The cloth and its reflection. The kick knocks two wedges out of the
    # middle. They collide with the table legs and recoil with the bass.
    i = v["floor"]
    x,z = v["x"][i],v["z"][i]
    d = np.where(abs(z)>.98,abs(x),2.6-z)
    recess = abs(d-1.27*jump)
    cloth = ((z>.98)&(v["y"][i]<-1.14))|((abs(z)<.98)&(abs(x)>1.13))
    tear = (recess<.21+.18*low)*go
    black = abs(x-(sweep-.5)*4.7)<.46
    if two and loud>.35:
        cloth &= (abs(np.sin(6.1*d+2*t))>.46)
    light(rgb,i,c["wine"],cloth*(.52+.37*low)*(~black))
    light(rgb,i,c["split"],tear*(.45+.51*bounce))
    # Reflections of the feet and stems just below the tabletop.
    leg = (abs(abs(x)-1.12)<.115)&(z>.98)
    light(rgb,i,c["clear"],leg*(.43+.19*jump)*(1-rise))
    i = v["top"]
    z = v["z"][i]
    ding = abs(z-.64+.4*np.sin(t*.51))<.115
    light(rgb,i,c["clear"],ding*min(1.,e.air*3.2)*go)

    # Forks of spilled wine. The snare breaks one side first, the other
    # side answers. Next time the cracks run up too, under the table.
    vein = v["crack"]
    if two and n//8%2:
        vein = 4.7-vein
    if s.scene%3==1:
        vein = abs(vein-2.12)
    direction = v["hand"]
    lag = vein+.57*(v["x"]*direction<0)
    if go>.05 or loud>.1:
        crack = abs(lag-3.24*p)<.30*f.knob["fracture"]
        hot = np.maximum(0.,1-abs(lag-3.24*p)*4)
        body = abs(np.sin(vein*3.7+v["lane"]*3+t*(1.25 if n//16%2 else .66)))
        lines = (body<(.13+.18*low)*f.knob["fracture"]) & (v["lane"]<.32)
        if age<3:
            crack |= abs(vein-1.97*age)<.46
        power = (crack*(.32+.34*loud)+lines*(.21+.43*loud))*v["weight"]*go
        j = np.flatnonzero(power>.025)
        rgb[j] += c["wine"]*power[j,None]
        rgb[j] += c["split"]*(hot[j]*go*.73)[:,None]
    rgb *= s.light*(1-.75*lift)*(1+.28*hit)

    # Two goblets. The foot is a solid bar, the stem one fine outside
    # chord. Bass pushes the liquid high against a black gap below the rim.
    i,u,side = v["j"],v["u"],v["side"]
    slant = .11*side*np.sin(1.17*t)+.18*(side==v["point"])*bite
    place = .43+.48*jump*go+.22*low+slant+.24*palm
    if s.scene%3==2 and loud>.5:
        place += .41*(side==direction)
    base = (1-rise)*place+rise*2.42
    height = u-base
    bowl = (height>.65)&(height<1.31)
    foot = abs(height)<.085
    stem = (height>.085)&(height<.66)&v["outer"]&~v["rear"]
    rim = abs(height-1.39)<.089
    sidewall = bowl & v["outer"]
    poison = (side==switch)|together
    inside = bowl & (height<.65+(.23+.33*low+.10*e.thump+.19*rise)*f.knob["pour"])
    shade = 1-.88*palm*(1-rise)
    glint = (side==v["point"])*bite
    # Reserve a black cut around the pair so the stain remains readable
    # against the wine running down the back of the glass.
    cut = (height>-.11)&(height<1.51)
    rgb[i[cut]] *= .32*(1-rise)
    glass = (foot*.49+stem*.55+sidewall*.29+rim*.57)*shade
    light(rgb,i,c["clear"],glass*(1-.87*poison))
    light(rgb,i,c["venom"],glass*poison*.74+inside*poison*(.44+.29*go+.15*rise)*shade)
    light(rgb,i,c["clear"],inside*(~poison)*(.46+.31*go)*shade)
    # The accusation slides along the lip, leaving the rest of that glass dark.
    gliss = abs(height-1.33+.57*min(v["call"]*1.7,1.)-.21*v["sling"])<.13
    light(rgb,i,c["glint"],(rim*.23+gliss*.81)*glint*(1-rise)+.24*rim*rise)
    if age<1.8:
        dist = abs(3.9-u-1.92*max(0.,age-.29))
        light(rgb,i,c["glint"],(dist<.112)*.72)
        light(rgb,i,c["split"],(dist<.42)*(dist>.18)*.91*min(1.,age*1.6))
    if lift>0 or hit>0 or s.hero_light<.999:
        rgb[i] *= s.hero_light*(1-.49*lift)*(1+.12*hit)
    rgb *= min(1.,.18+3.4*f.energy)
