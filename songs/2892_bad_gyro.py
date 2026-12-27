"""Three green sensors point up. The fourth is fitted upside down. A white
rocket inches off its stand, corrects a tilt the wrong way and somersaults
nose first into the floor. Each bass growl hurls another piece clear of the
wreck. On later launches the two stages separate and crash at opposite ends.
The faulty sensor keeps reporting green, even after the engines cut out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"01. DLR, Break - Human Error","artist":"","bpm":172.0,"seconds":388}
SWATCHES = {"ceramic":"#fff3df","check":"#00ff68","jet":"#ff6000",
            "slag":"#e52403","hot":"#ffc056"}
KNOBS = {"Thrust":Knob(1.,.25,1.75),"Tumble":Knob(1.,.35,1.65)}
PADS = {"Abort":Pad("fire","jet"),"Swap gyro":Pad("toggle","check")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Unwrap the launch pad. The nose is at 2 on the left gantry,
    # at 4 when flying horizontally, and at 6 on impact.
    i = np.flatnonzero((z>.96) & ((z>1.13)|(cube.diagonals & (z>1.08))))
    a,b = x[i],y[i]
    along = np.where(np.abs(a)>np.abs(b),np.where(a<0,1+b,5-b),np.where(b>0,3+a,7-a))
    j = np.flatnonzero(cube.posts)
    k = np.flatnonzero(cube.rails & (z<.97) & (z>-.65))
    m = np.flatnonzero(cube.corners & ((cube.diagonals & (z>0)) | (z>1.23)))
    return dict(hero=Hero("bass",48,238),score=Score(),face=i,along=along,
                seam=np.maximum(np.abs(a),np.abs(b))>1.16,lace=cube.diagonals[i],
                post=j,height=y[j],lane=np.abs(x[j])>1.15,front=z[j]>0,
                number=((x[j]>0)*2+(z[j]<0)).astype(int),
                rail=k,distance=np.where(z[k]<-.98,3+x[k],1-z[k]),
                bank=x[k]>0,roof=y[k]>0,corner=m,cross=cube.diagonals[m],
                corner_id=((x[m]>0)*2+(z[m]<0)).astype(int),upper=y[m]>0,
                time=0.,age=99.,kick=9.,clap=9.,note=9.,pitch=.5,low=0.,
                turn=0.,base=0,arm=0,checks=np.zeros(4),pieces=[],heat=np.zeros(4))


def add(rgb,i,colour,amt):
    lit = np.flatnonzero(amt>.012)
    if lit.size:
        rgb[i[lit]] += colour*amt[lit,None].astype(np.float32)


def wrap(d):
    return d-8*np.rint(.125*d)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,age=99.,kick=9.,clap=9.,note=9.,pitch=.5,low=0.,turn=0.,
                 base=0,arm=0,checks=np.zeros(4),pieces=[],heat=np.zeros(4),
                 hero=Hero("bass",48,238))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("time","age","kick","clap","note"):
        v[key] += b
    if s.drop or f.pad["Abort"].pressed:
        v.update(age=0.,base=e.beats,kick=0.,turn=0.,pieces=[])
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v.update(clap=0.,arm=1-v["arm"])
    age = v["age"]
    n = e.beats-v["base"]
    pair = n//8%2
    flip = (s.drops in (2,4)) ^ f.pad["Swap gyro"].active
    scene = (s.scene+max(0,s.drops-1))%4
    launch = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,launch)
    outro = bool(f.track and f.track.phrase and f.track.phrase.kind=="outro")
    burn = age<10 or (s.drops and go>.35 and s.togo>16 and s.calm<5)
    v["low"] += (min(1.,max(e.rumble,.8*h.level))-v["low"])*(1-np.exp(-b/.19))
    bass = v["low"]
    v["checks"] *= np.exp(-b/.84)
    v["heat"] *= np.exp(-b/1.03)
    if e.beat:
        v["checks"][(0,1,3,2)[n%4]] = 1.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.126 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch)
        v["heat"][(0,2,1,3)[(n+v["arm"])%4]] = 1.
        if burn and age>3:
            v["pieces"] = v["pieces"][-3:]+[[0.,v["arm"],.62+1.9*h.pitch]]
    if age-b<3<=age and burn:
        v["pieces"] = [[0.,i%2,1.+.39*i] for i in range(5)]
    k,clap = v["kick"],v["clap"]
    thrust = f.knob["Thrust"]
    v["turn"] += b*(.39+.83*bass)*f.knob["Tumble"]
    i = v["face"]
    u = (6-v["along"] if flip else v["along"])%8
    # Four changes of attitude. The motor fires into the sky after
    # impact. In the long breaks the upper stage comes loose and spins.
    if age<3:
        nose = np.interp(age,[0,.55,1.,1.48,2.45,3],[2.,2.38,2.22,2.88,4.37,6.])
    elif age<8:
        nose = 6-.55*abs(np.sin((age-3)*np.pi))*np.exp(-(age-3)*.42)
    elif not burn:
        nose = 1.71+.2*e.thump+.27*e.lift+.12*np.sin(.78*v["time"])
    elif scene==0:
        nose = 6-.62*bass-.27*np.sin(v["turn"]*2)
    elif scene==1:
        nose = 4+1.87*np.sin(.82*v["turn"])
    elif scene==2:
        nose = (v["turn"]*(1 if pair else -1))%8
    else:
        nose = 6-4*(.5+.5*np.cos(v["turn"]*.64))**3
    trail = (nose-u)%8
    length = 1.67 if age<8 or not burn else 1.14+.46*bass
    cone = (trail<.34)&v["seam"]
    hull = (trail<length)&(trail>.36)&(np.abs(trail-.66)>.078)
    hot = min(1.,max(0.,age-2.8)) if burn else 0.
    enamel = c["ceramic"]*(1-hot)+c["jet"]*hot
    add(rgb,i,enamel,hull*(.48+.27*bass+.21*launch))
    add(rgb,i,c["ceramic"],cone*(.71+.27*go))
    # The jet bell has two separate tongues, one per visible chord.
    flame = trail-length-.06
    fuel = (.22+.49*bass+.83*max(0.,1-k)+.41*launch)*thrust
    tongues = fuel*(.71+.24*v["seam"]+.11*np.sin(11*flame+6*v["turn"]))
    jet = np.clip(1-flame/np.maximum(.04,tongues),0,1)*(flame>0)
    add(rgb,i,c["jet"],jet*(.55+.61*go))
    add(rgb,i,c["hot"],(flame>0)*(flame<.26*fuel)*(.42+.48*go))
    if (s.drops>=2 and burn and age>1.5) or (age>8 and burn and n//16%2):
        second = np.abs(wrap(6-u-nose+.52*np.sin(v["turn"])))
        add(rgb,i,c["ceramic"],(second<.35)*(.56+.29*e.thump))
        add(rgb,i,c["slag"],(second>.42)*(second<1.15)*go)
    # At the crash the bass throws glowing pieces with independent
    # launch speeds. Gravity drags them back to the bottom corners.
    fragments = np.zeros_like(u)
    sparks = np.zeros_like(u)
    for piece in v["pieces"]:
        piece[0] += b
        t,side,speed = piece
        d = t*(speed*2.37-1.97*t)
        gap = np.abs(wrap(u-(d if side else 6-d)))
        fade = max(0.,1-.42*t)*go
        np.maximum(fragments,(gap<.2+.082*speed)*fade,out=fragments)
        np.maximum(sparks,(gap<.093)*fade,out=sparks)
    add(rgb,i,c["slag"],fragments)
    add(rgb,i,c["hot"],sparks)
    v["pieces"] = [p for p in v["pieces"] if p[0]<1.22*p[2]]
    # One front splits across the pad on the kick, a second front
    # shears the roof on the snare. Loose fragments go down the sides.
    shock = np.abs(np.abs(wrap(u-7))-3.76*k)
    shatter = np.abs(np.abs(wrap(u-3))-4.33*clap)
    add(rgb,i,c["jet"],(shock<.39)*go*max(0.,1-.78*k))
    add(rgb,i,c["ceramic"],(shatter<.26)*go*.8*max(0.,1-.84*clap))
    j,d = v["rail"],v["distance"]
    tv = np.where(v["roof"],clap,k)
    debris = np.abs(d-3.9*tv)
    add(rgb,j,c["jet"],(debris<.39)*go*max(0.,1-.57*min(k,clap)))
    shards = np.sin(5.3*d-v["turn"]*3.1+v["bank"]*2)
    add(rgb,j,c["slag"],(shards>.42)*(v["roof"]==bool(pair))*bass*go)
    if launch:
        add(rgb,j,c["hot"],(shards<-.39)*launch*.74)
    j,a = v["corner"],v["corner_id"]
    fault = 0 if flip else 2
    add(rgb,j,c["jet"],v["cross"]*v["heat"][a]*go)
    add(rgb,j,c["slag"],(~v["cross"])*(v["upper"]==bool(pair))*(a==2*(n//2%2))*bass*go*.73)
    if launch:
        add(rgb,j,c["jet"],v["cross"]*(a%2==0)*launch*.86)
    if outro:
        rgb *= max(.01,go-.15)
    rgb *= s.light*(.13+.87*min(1.,s.togo/9))
    # The green telltales are ticks on the corner Xs and moving
    # arrowheads on the posts. The faulty one travels down on each growl.
    j,a = v["post"],v["number"]
    wrong = a==fault
    call = max(h.level,np.exp(-v["note"]/.41))
    y = np.where(wrong,-v["height"],v["height"])
    tip = -.32+.68*v["pitch"]+.32*call+.19*v["checks"][a]
    gap = tip-y
    arrow = ((gap>0)&(gap<.155)) | ((gap>.25)&(gap<.6)&v["lane"])
    rgb[j[(gap>-.08)&(gap<.65)]] *= .04
    if outro:
        arrow &= wrong
    glow = np.where(wrong,.91,.3+.64*v["checks"][a])*(.68+.38*call)
    lit = j[arrow]
    rgb[lit] += c["check"]*glow[arrow,None]*max(.38,s.hero_light)
    j,a = v["corner"],v["corner_id"]
    check = v["cross"]&(v["upper"]==(a!=fault))
    add(rgb,j,c["check"],check*(not outro)*v["checks"][a]*(1-launch)*s.hero_light*.86)
    rgb *= min(1.,.19+3.85*f.energy)
