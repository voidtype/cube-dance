"""Human. Each syllable sets one more red weight on a pair of ivory shoulders.
He sags under the load, draws breath in the break, then shrugs it all off.
The weights break apart at his feet and a blue pulse runs out between them.
The second time he throws them back over his head. The breaks keep knocking
the pieces loose, first on alternate sides and finally from both ends at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Human - Calyx & TeeBee Remix","artist":"Rag'n'Bone Man, Calyx, TeeBee","bpm":172.0,"seconds":257}
SWATCHES = {"iron":"#ff101c","rust":"#a7031e","vein":"#214bff","bone":"#ffeadd"}
KNOBS = {"burden":Knob(1,.35,1.35),"recoil":Knob(1,.1,1.75)}
PADS = {"shrug":Pad("fire","bone"),"unload":Pad("hold","vein")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    rim = np.flatnonzero(~side)
    # Distance from the throat down either shoulder to the floor centre.
    # Normalise each chord so that the heavy plates line up around corners.
    scale = np.maximum(abs(x),abs(y))
    arc = np.where(abs(x)>abs(y),1-.5*y/scale,np.where(y>0,.5*abs(x)/scale,2-.5*abs(x)/scale))
    return dict(score=Score(),hero=Hero("voice",265,810),rim=rim,d=arc[rim],
                hand=(x[rim]>0).astype(int),front=z[rim]>0,inner=scale[rim]<.90,
                side=np.flatnonzero(side),x=x,y=y,z=z,
                load=np.array([1.,2.]),mass=np.array([1.,2.]),struck=np.full(2,8.),
                age=99.,second=False,kick=9.,snap=9.,t=0.,start=0,count=0,roll=0.,bass=0.)


def lay(rgb,i,shade,value):
    on = np.flatnonzero(value>.012)
    if on.size:
        rgb[i[on]] += value[on,None]*shade


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",265,810),age=99.,second=False,kick=9.,snap=9.,
                 start=0,count=0,t=0.,roll=0.,bass=0.)
        a["load"][:] = a["mass"][:] = 1
        a["struck"][:] = 8
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["shrug"].pressed:
        a.update(age=0.,start=e.beats)
        if s.drop:
            a["second"] = s.drops>1
            if f.track and getattr(f.track,"phrases",None):
                a["second"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-24*s.span
                                  for p in f.track.phrases)
        a["load"][:] = 0
    else:
        a["age"] += b
    age = a["age"]
    impact = min(1.,max(0.,(11-age)/3))
    go = max(impact,s.drive)
    released = (impact or (s.drops and s.calm<5 and s.togo>24)) and not f.pad["unload"].held
    n = e.beats-a["start"]
    style = (n//32+2*a["second"])%4
    switch = n//8%2
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.15))
    bass = a["bass"]
    a["t"] += b
    a["roll"] += b*(.32+.84*bass)*go
    a["struck"] += b
    if h.note:
        a["count"] += 1
        who = (0,1,1,0,1,0,0,1)[a["count"]%8] ^ switch
        a["struck"][who] = 0.
        if not released:
            if a["load"][who]>=6:
                a["load"] *= .47
            a["load"][who] += 1.
    if f.pad["unload"].held:
        a["load"][:] = 0
    elif s.togo<14 and s.since>20:
        a["load"][:] = np.maximum(a["load"],6.-s.togo*.34)
    a["mass"] += (a["load"]-a["mass"])*(1-np.exp(-b/.27))
    i,d,j = a["rim"],a["d"],a["hand"]
    front,inner = a["front"],a["inner"]
    hit = a["struck"][j]
    stress = np.maximum(0.,1-hit*1.6)
    depth = np.where(front,1.,.33*go*inner*(j==switch)*(age<9))
    k,clap = a["kick"],a["snap"]
    alt = j==switch
    if not released:
        # One more plate, then a buckle. A red cap lands first, the
        # shoulder catches up under its weight and the ivory joint recoils.
        count = np.clip(a["mass"]*f.knob["burden"],0,6)[j]
        breath = .08*np.sin(a["t"]*.53+j*.8)
        chin = .32+.09*bass+breath
        level = chin+.137*count+.09*stress-.11*e.thump*go*f.knob["recoil"]
        distance = level-d
        notch = distance/.139
        metal = (distance>.069)&(distance<.048+.139*count)&(abs(notch-np.rint(notch))<.32)
        lay(rgb,i,c["iron"],metal*depth*(.52+.4*bass+.24*stress))
        # Voice lands on the exposed edge of the newest weight.
        rim = abs(d-chin-.22*stress**2)
        lay(rgb,i,c["bone"],(rim<.054)*front*(.36+.83*stress+.33*h.level))
        lay(rgb,i,c["bone"],(abs(distance)<.058)*depth*(.65+.42*stress))
        bruise = (distance<-.071)&(distance>-.22-.15*bass)
        lay(rgb,i,c["vein"],bruise*depth*(.49+.44*go))
        # Pressure closes the gap between the collarbones.
        lay(rgb,i,c["rust"],(d<chin-.072)*(d>.22-.031*count)*front*(~inner)*.88)
    else:
        # At release the two piles separate and bounce. Later
        # the rhythm section breaks the fallen stack back into fragments.
        u = 2-d if a["second"] else d
        if age<2.4:
            flight = np.minimum(1.,np.maximum(0.,age-.19*j)/1.35)
            drift = 1.12*flight**2-.19*np.sin(np.pi*flight)
            bounce = max(0.,1-abs(age-1.84)*2.3)
            q = u-drift+.36*bounce**2*f.knob["recoil"]
            metal = (q>.19)&(q<1.27)&(np.cos(36*q)>.0)
            edge = abs(q-1.26)
            lay(rgb,i,c["iron"],metal*depth*1.08)
            lay(rgb,i,c["bone"],(edge<.088)*depth)
            lay(rgb,i,c["vein"],(q<.17)*(q>-.42)*depth)
        else:
            roll = a["roll"]
            travel = np.sin(roll*(.74 if style==0 else 1.17)+alt*np.pi)
            if style==1:
                travel = 2*abs(travel)-1
            if style>=2:
                u = np.where(alt,2-u,u)
            split = abs(u-1.-.23*travel)
            rate = (4.1,3.1,4.75,3.5)[style]
            space = (split if style%2 else u)*rate-.79*travel-.41*e.thump*f.knob["recoil"]
            metal = abs(space-np.rint(space))<.17+.11*bass
            window = split<.54+.22*bass+.24*impact
            lay(rgb,i,c["iron"],metal*window*depth*(.71+.31*bass))
            shard = abs(split-.66-.25*travel)
            lay(rgb,i,c["bone"],(shard<.05)*depth*(.56+.54*stress))
        # The sung note shows a clean bone between the cracks.
        joint = abs(d-.62-.77*h.pitch-.2*stress)
        lay(rgb,i,c["bone"],(joint<.073+.068*stress)*front*(.11+.91*stress+.35*h.shine))

    # Two separate blue beats, the strong one from the feet and its weak
    # returning echo. The snare rips a gap in the load at the throat.
    pulse = d-2+1.72*k
    wave = (abs(pulse)<.115)|((abs(pulse-.37)<.058)&inner)
    # On crossing a weight the pulse cuts a dark seam instead of mixing to pink.
    rgb[i[wave&front]] *= .14
    lay(rgb,i,c["vein"],wave*depth*(.29+.74*go))
    rip = abs(d-.12-1.65*clap)
    lay(rgb,i,c["iron"],(rip<.135)*front*go*(alt|bool(n//16%2)))
    lay(rgb,i,c["bone"],(rip<.044)*front*go*.79*max(0.,1-clap))
    # The load travels into the depth of the frame in alternating feet.
    i = a["side"]
    z = a["z"][i]
    left = (a["x"][i]>0)==bool(switch)
    top = a["y"][i]>0
    press = (z>.90-.83*bass)*(left^top)
    lay(rgb,i,c["iron"],press*(.39+.48*go))
    lay(rgb,i,c["vein"],(abs(z-.88+1.7*k)<.3)*(~top)*go)
    lay(rgb,i,c["bone"],(abs(z-.88+1.83*clap)<.15)*top*go*.72)
    if impact:
        lay(rgb,i,c["vein"],(top==a["second"])*(z>.0)*impact*.87)
    rgb *= s.light*(.16+.84*min(1.,s.togo/8))*(.16+.84*min(1.,3*f.energy))*(1+.27*impact)
