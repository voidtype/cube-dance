"""Come Alive on a frozen morning. The hook makes a pair of jumper clamps
bite lower, flinging sparks while the starter labours. The drop catches the
engine, opens the two cream headlights and shakes the ice off the roof.
Once running, the notes fire individual cylinders. The second start brings
up the high beams and runs the two banks of pistons in opposition."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Come Alive", "artist": "Netsky", "bpm": 173.0, "seconds": 250}
SWATCHES = {"live":"#ff101b", "earth":"#594f81", "navy":"#202897",
            "ice":"#9dbfff", "lamp":"#ffcc75", "arc":"#fff6d9"}
KNOBS = {"jaw span":Knob(1.,.48,1.65), "revs":Knob(1.,.55,1.75)}
PADS = {"jump":Pad("fire","live"), "high beam":Pad("hold","lamp")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    ax,az=abs(x),abs(z)
    # The jaw is split across two parallel chords. The earth lead has an
    # unlit core, outlined by a line of violet insulation.
    posts=np.flatnonzero(cube.posts & (z>0))
    roof=np.flatnonzero(cube.rails & (y>0) & (z>-.78))
    base=np.flatnonzero(cube.rails & (y<0) & (z>-.78))
    lamps=np.flatnonzero(cube.corners & (z>.76) & (y<0))
    cap=np.flatnonzero(cube.corners & (z>.95) & (y>0))
    grille=np.where(az>ax,x,np.sign(x)*(2-z))
    grit=cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead",590,1410), x=x,y=y,z=z,
                posts=posts, roof=roof, base=base, lamps=lamps, cap=cap,
                diag=cube.diagonals, grit=grit, u=grille,
                outer=(ax>.95)&(az>.95), front=(az>.95), sign=np.sign(x),
                frost=np.sin(31*grille+4*grit)+np.sin(13*grille),
                charge=np.zeros(6,np.float32), pitch=.5, turn=0., clock=0.,
                heat=0., cast=0, age=99., kick=99., snap=99., start=0, gear=0,
                spark=99., contact=0., polarity=1, count=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",590,1410),age=99.,kick=99.,snap=99.,spark=99.,
                 heat=0.,start=0,gear=0,count=0)
        v["charge"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(heat=1.,gear=s.drops,start=e.beats,turn=0.)
        if f.track and f.track.phrase:
            v["gear"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
        v["charge"][::2]=1.
    n=e.beats-v["start"]
    second=v["gear"]>1
    catching=min(1.,max(0.,(10-s.since)/2))
    go=max(s.drive,catching)
    v["clock"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    running=max(catching,s.storm if s.drops and s.calm<5 else 0.)
    v["heat"]+=(running-v["heat"])*(1-np.exp(-b/.83))
    hot=v["heat"]
    v["age"]+=b
    v["spark"]+=b
    v["charge"]*=np.exp(-b/.87)
    strike=h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["age"]>.27)
    if strike or f.pad["jump"].pressed:
        v.update(age=0.,pitch=h.pitch,count=v["count"]+1)
        which=min(5,max(0,int(h.pitch*6)))
        if which==v["cast"]:
            which=(which+3)%6
        v["cast"]=which
        v["charge"][which]=1.
        v["polarity"]=1 if which>2 else -1
    k,r,t=v["kick"],v["snap"],v["clock"]
    pop=np.exp(-v["age"]/.43)
    tremor=.044*np.sin(t*10)*hot
    action=(s.scene+int(second))%3
    spin=(.36+1.13*go+1.24*e.rumble+1.35*e.thump)*f.knob["revs"]
    v["turn"]+=b*spin
    shaft=v["turn"]
    # The hanging clamps descend a tooth per note, recoil, then try again.
    close=.5*(1+np.cos(.62*t))
    depth=min(1.,v["count"]%9/9+.22*close)
    depth=max(depth,e.lift)
    bite=.46-1.01*depth-.18*pop
    if s.drop or f.pad["jump"].pressed or (strike and depth>.47):
        v.update(spark=0.,contact=bite)
    spark=v["spark"]
    x,y,z,u=v["x"],v["y"],v["z"],v["u"]
    i=v["posts"]
    side=v["sign"][i]
    live=side<0
    # When the clamps leap off they reveal the pistons underneath.
    pin=bite+.11*side*np.sin(.91*t)*(1-e.lift)
    offset=y[i]-pin
    jaw=(.055+.19*(1-pop))*f.knob["jaw span"]
    fork=abs(offset-np.where(v["outer"][i],-jaw*.44,jaw*.44))<.104
    wire=(offset>.08) & (v["outer"][i] | (live & v["front"][i] & (offset<.62)))
    cable=np.where(live[:,None],c["live"],c["earth"])
    out=cable*(wire*(.65+.28*e.rumble)*(1-hot))[:,None]
    out+=fork[:,None]*(c["arc"]*(.51+.44*pop))*(1-hot)
    if spark<1.35:
        dist=abs(y[i]-v["contact"])
        chips=(abs(dist-1.28*spark)<.24)*(v["grit"][i]>.21)
        out+=c["arc"]*(chips*max(0.,1-spark)*(side==v["polarity"]))[:,None]

    # A piston pair for the low end, then a separate scarlet return
    # stroke for each kick. Snare throws the exhaust up the other side.
    phase=shaft+side*(np.pi/2 if second or n//8%2 else .25)
    if action==2:
        phase+=np.where(v["front"][i],0.,np.pi)
    piston=.51*np.cos(phase)+tremor
    block=abs(y[i]-piston)<.145+.19*e.rumble
    rod=(y[i]<piston) & v["outer"][i]
    out+=c["live"]*((block+.42*rod)*hot)[:,None]
    boom=(abs(y[i]+.69-1.63*k)<.26)*max(0.,1.-k)
    out+=c["live"]*(boom*go)[:,None]
    smoke=(abs(y[i]-.71+1.75*r)<.22)*max(0.,1.-r)*go
    out+=c["ice"]*(smoke*(.55+.35*hot))[:,None]
    rgb[i]=out

    # Grille slats shake against their mountings. Six distinct cylinders
    # answer the lead across the front bumper and along the side vents.
    i=v["base"]
    p=u[i]+tremor
    slot=(p+.78)*3.85
    cell=np.floor(slot).astype(int)%6
    d=abs(slot-np.floor(slot)-.5)
    grate=(d<.19+.075*e.rumble)
    power=np.where(z[i]>.7,1.,.1+.42*hot)
    fuel=v["charge"][cell]*power
    crank=abs(abs(p)-.23-2.65*k)
    rgb[i]=c["navy"]*(grate*(.66+.29*e.rumble)*power)[:,None]
    rgb[i]+=c["live"]*((crank<.42)*go*max(0.,1-k))[:,None]
    rgb[i]+=c["lamp"]*((d<.37)*fuel*(.55+.53*hot))[:,None]
    rgb[i]+=c["arc"]*((d<.15)*fuel**2)[:,None]

    # Spill from the reflectors reaches inwards from each headlamp,
    # then retracts as the engine settles into its beat.
    if catching:
        span=.46-.18*min(1.,s.since/8)+.095*e.thump
        spill=np.clip((span-abs(abs(p)-.84))*14,0,1)
        rgb[i]+=c["lamp"]*(spill*catching*.87)[:,None]

    # Rime slides off in a single slab, breaks into chips, then leaves
    # the roof clear for the running lights and a second bank of plugs.
    i=v["roof"]
    p=u[i]
    snow=(v["frost"][i]>.67+.31*np.sin(p*3+.33*t))
    slide=s.since if not second else 2.7-s.since
    sheet=abs(p+1.65-1.33*slide) if s.since<3.2 else 9.
    top=snow*(.29+.19*h.level)*(1-hot)
    top*=np.where(z[i]>.7,1.,.19)
    top+=np.clip((.82-sheet)*6,0,1)*.83
    slush=(abs(abs(p)-2.9*r)<.33)*max(0.,1-r)*go
    rgb[i]=c["ice"]*(top+slush*.72)[:,None]
    a=p*(1 if n//16%2 else -1)+.17*shaft
    lights=abs(3*a-np.rint(3*a))<.145
    # Slotted red running lights spread on the first few revolutions.
    bar=(abs(3*a-np.rint(3*a))<.28)*catching
    rgb[i]+=c["live"]*(np.maximum(lights*hot,bar)*(.64+.32*e.crack))[:,None]
    i=v["cap"]
    rgb[i]=c["ice"]*(v["diag"][i]*(.35+.34*e.air)*(1-hot))[:,None]
    if second or f.pad["high beam"].held:
        rgb[i]+=c["lamp"]*((~v["diag"][i])*max(hot,float(f.pad["high beam"].held))*.86)[:,None]

    rgb*=s.light*(.14+.86*min(1.,s.togo/10))*(.77+.23*hot)
    # Headlamps. Brown filaments try to catch independently, then both
    # shutters fly open and the reflectors tilt with the bass.
    i=v["lamps"]
    full=max(hot,float(f.pad["high beam"].held))
    eye=(z[i]>.96) | (v["diag"][i] & (full>.6))
    lid=.877+.078*np.sin(.7*shaft+v["sign"][i])*(1-catching)
    aperture=(abs(abs(y[i])-lid)<.029+.115*full)
    filament=(~v["diag"][i])*(.21+.48*pop*(v["sign"][i]==v["polarity"]))
    beam=np.maximum(filament*(1-full),aperture*full)*eye
    rgb[i]=c["lamp"]*(beam*(.77+.22*e.thump+.34*catching))[:,None]*s.hero_light
    rgb*=min(1.,.13+3.4*f.energy)
