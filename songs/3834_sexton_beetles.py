"""Two sexton beetles walk the outline of a grave. Ripped orange bands across
jet shells, silver feelers that flick to each high synth note. A mouse lies on
the sill. Its tail twitches, then the beetles burrow under it. Each kick digs
out an arc of blue slate, each crack scatters the stones. The bass heaves the rim.
The grave closes. One beat of nothing. The orange bands dance, split into
a colony and, at the next burial, tumble down from the lintel in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Undertaker","artist":"Wolfgang Gartner","bpm":128.0,"seconds":390}
SWATCHES = {"band":"#ff4904","shell":"#215d63","ash":"#d9e7d7","slate":"#397d91","clay":"#ba2300"}
KNOBS = {"wings":Knob(1.,.6,1.45),"dig":Knob(1.,.45,1.4)}
PADS = {"hatch":Pad("fire","band"),"burrow":Pad("hold","slate")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T/1.3
    # Two paths from the mouse to the lintel, one up each jamb.
    a = np.where(abs(x)>abs(y),2+y,np.where(y<0,abs(x),4-abs(x)))
    front = (z>.75) & (cube.posts | cube.corners | (abs(x)<.78))
    i = np.flatnonzero(front)
    floor = np.flatnonzero(front & (y<-.76))
    soil = np.flatnonzero(~front & (y<-.76))
    top = np.flatnonzero(~front & (y>.76))
    return dict(hero=Hero("lead",455,1240),score=Score(),i=i,a=a[i],side=np.sign(x[i]),
                rough=(.108*(g.lane[i]-.5)+.064*(g.grain[i]-.5)).astype(np.float32),
                fleck=g.grain[i],floor=floor,x=x[floor],level=(y[floor]+1)*5,
                soil=soil,z=z[soil],clod=g.grain[soil],bank=x[soil],top=top,
                rim=np.where(abs(x[top])>.73,2-z[top],4-abs(x[top])),
                dust=g.grain[top],t=0.,step=0.,start=0,kick=9.,snap=9.,note=9.,
                pitch=.5,flip=1,hatch=99.,buried=0.,funeral=0, pace=0.,shovel=0.)


def paint(rgb,i,col,m):
    take = np.flatnonzero(m>.007)
    rgb[i[take]] += col*m[take,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",455,1240),start=0,kick=9.,snap=9.,note=9.,hatch=99.,
                 funeral=0,buried=0.,step=0.,pace=0.,shovel=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,funeral=s.drops,pace=0.,step=0.,buried=1.)
        if f.track and f.track.phrase:
            v["funeral"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = (s.scene+v["funeral"])%4
    v["t"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["hatch"] = 0. if f.pad["hatch"].pressed else v["hatch"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.24):
        v.update(note=0.,flip=-v["flip"],pitch=h.pitch)
        v["step"] += .32
    if e.kick:
        v["step"] += .48
        v["shovel"] = min(1.,v["shovel"]+.041)
    if e.snap:
        v["step"] += .18
    v["pace"] += (v["step"]-v["pace"])*(1-np.exp(-b/.14))
    age = s.since
    dance = min(1.,max(0.,(12-age)/2))
    spawn = max(dance,min(1.,max(0.,(6-v["hatch"])/2)))
    go = max(s.drive,dance)
    sub = min(1.,e.rumble)
    live = min(1.,.22+3.5*f.energy)
    t = v["t"]
    build = max(0.,1-s.togo/12)
    down = max(float(f.pad["burrow"].held),build, float(age<32 or (s.drops and s.storm>.69)))
    v["buried"] += (down-v["buried"])*(1-np.exp(-b/(.75 if down else 4.)))
    grave = v["buried"]
    i,a,side = v["i"],v["a"],v["side"]
    rough = v["rough"]
    # Each impact sends soil up in a parabola. The snare knocks a shower
    # off the top, broken into larger stones on the way down.
    k = min(1.,v["kick"]/.96)
    height = 4*k*(1-k)*(.97+.92*go)*f.knob["dig"]
    clods = abs(a-.95-height+rough*3)
    paint(rgb,i,c["slate"],(clods<.44)*(v["fleck"]>.14)*(.36+.64*go)*(1-.54*k))
    cut = 3.96-3.24*min(1.,v["snap"])**2
    shower = abs(a-cut+rough*4)<.23+.47*v["snap"]
    paint(rgb,i,c["ash"],shower*(v["fleck"]>.43)*max(0.,1-v["snap"])*(.28+.56*go))
    # Low end rolls wet slate out along the sides in uneven heaps.
    j,z,x = v["soil"],v["z"],v["bank"]
    r = np.where(abs(x)>.76,1-z,3-abs(x))
    ridge = np.sin(6*r-2.6*t+1.45*np.sign(x))+.65*v["clod"]
    paint(rgb,j,c["slate"],(ridge>.77-.47*sub)*(.26+.57*go+.16*sub))
    paint(rgb,j,c["clay"],(abs(r-.28-1.94*k)<.32)*(v["clod"]>.22)*go*(1-k))
    bank = abs(a-.65-.73*sub+rough*2)
    paint(rgb,i,c["shell"],(bank<.21+.25*sub)*(.52+.48*go))
    j, rim = v["top"],v["rim"]
    dust = (v["dust"]>.8) & (abs(rim-1-3*v["snap"])<.65)
    paint(rgb,j,c["ash"],dust*go*min(.68,2*e.air))
    # The body, the pointed nose, one black eye, then the crooked thread
    # of the tail. Successive rails disappear under the soil.
    j,x = v["floor"],v["x"]
    x = x+.09*e.thump*(1-grave)
    line = v["level"]+.06
    body = (x>-.34) & (x<.35) & (line<1.46-1.16*abs(x))
    nose = (x>.28) & (x<.48) & (line<.83)
    tail = (x<-.32) & (x>-.76+.15*e.crack) & (line<.4)
    ash = (body|nose|tail) & ~((abs(x-.32)<.03)&(line>.4))
    mouse = ash*(line>1.62*grave+.12*v["shovel"])*(.58+.22*h.level)*(1-grave)
    if grave>.1:
        paint(rgb,j,c["slate"],(abs(x)<grave)*(.42+.46*sub)*(line<.85)*grave)
    rgb *= s.light*(1-.79*build)*live

    # Approach in opposite directions, then circle the mouse together.
    # The three dances are a jig, a fall and a sideways scuttle.
    phase = .36*v["pace"]+.11*t
    arc = 1.21+.80*np.cos(phase+.46*side)
    if act==1:
        arc = 1.72+1.25*np.sin(phase*1.2+side*1.2)
    elif act==2:
        arc = 2.18+side*1.31*np.sin(phase)
    elif act==3:
        arc = 1.58+.98*np.cos(phase*1.6+side*.72)
    arc = arc*(1-build)+(.31+.16*np.sin(4*t))*build
    if dance:
        beat = (age-1)%2
        hop = 1-(beat-1)**2
        if v["funeral"]%3==1:
            peak = .44+2.45*hop+.26*side*np.sin(age*3.14)
        elif v["funeral"]%3==2:
            peak = 3.65-2.87*beat**2/4+.22*side
        else:
            peak = 2+side*1.45*np.cos(age*3.14/2)
        arc = arc*(1-dance)+dance*peak
    # Mirror the tips around the frame so a shell never gets clipped
    # by the midpoint of an edge. The black body masks the soil beneath.
    hot = max(np.exp(-v["note"]/.32),.56*h.level)
    scale = (.74+.28*go+.23*sub+.12*spawn)*f.knob["wings"]
    dist = abs(a-arc)
    if spawn or (go>.6 and (n//16)%2):
        dist = np.minimum(dist,abs(a-(4-arc)))
    shell = dist/scale+rough
    wing = shell<.62
    stripes = (abs(shell-.31)<.135+.04*spawn)
    shine = ((shell<.09) & (v["fleck"]>.36)) | (abs(shell-.59)<.035)
    rgb[i[wing]] *= .055
    power = live*(.64+.25*go+.31*spawn)*(1-.66*build)*s.hero_light
    paint(rgb,i,c["band"],stripes*power)
    paint(rgb,i,c["shell"],shine*power*.89)
    paint(rgb,i,c["clay"],(abs(shell-.105)<.06)*power)
    # The high, crooked synth opens feelers to different lengths.
    pick = (side==v["flip"]) | (spawn>.1)
    tip = .69+.38*v["pitch"]+.21*hot
    antenna = (abs(shell-tip)<.105) & pick
    paint(rgb,i,c["ash"],antenna*hot*live*s.hero_light*.9)
    paint(rgb,i,c["slate"],(abs(shell-.51)<.05)*pick*(.34+.56*hot)*live*s.hero_light)
    paint(rgb,i,c["band"],(shell>.64)*(shell<tip)*pick*hot*live*s.hero_light*.59)
    if spawn:
        j,r = v["top"],v["rim"]
        shells = abs(r-2.4-.81*np.sin(phase*3))
        paint(rgb,j,c["band"],(abs(shells-.45)<.24)*spawn*.9*live)
    # A narrow ash outline survives the last bar. The two halves of the
    # grave meet on the downbeat, before the first hop clears the dirt.
    j = v["floor"]
    paint(rgb,j,c["ash"],mouse*live*s.hero_light)
    if build>0.:
        seam = abs(x)-min(.86,(1-build)*2.4)
        paint(rgb,j,c["slate"],(seam>0)*(seam<.32)*build*live*.78)
    if age<1.:
        rgb *= 0.
