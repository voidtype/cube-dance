"""An angel in the snow and a space beside her. Her arms sweep two fans
of rose feathers around the left corners, reaching across the middle on
the long notes. The bass deepens the impression. On the chorus a second
angel opens in the untouched snow, in honey, and stays only while the
voice lasts. Next time the two reach out to touch, then trade colours
and brush each other's prints away."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Wish You Were Here", "artist": "Ernie & The Family Mckone FEAT. Laura Jackson",
        "bpm": 118.0, "seconds": 237}
SWATCHES = {"snow": "#91d5ff", "dusk": "#c53569", "rose": "#ff3961",
            "honey": "#ffa129", "down": "#fff5d6"}
KNOBS = {"armspan": Knob(1., .56, 1.32), "feathers": Knob(1., .25, 1.5)}
PADS = {"wish": Pad("fire","honey"), "embrace": Pad("hold","down")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    side = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero((z>0)&~side)
    # Distance along two folded wings, from shoulder to middle of beam.
    radius = (1+abs(y[i])-abs(x[i])).astype(np.float32)
    rod = (g.lane[i]-.5).astype(np.float32)
    return dict(hero=Hero("voice",285,780),score=Score(),i=i,r=radius,rod=rod,
                gold=x[i]>0,high=y[i]>0,x=x[i],y=y[i],grit=g.grain[i],
                
                hem=np.flatnonzero(side),z=z[side],above=y[side]>0,side=x[side]>0,
                vein=abs(y[side])>.91,flakes=g.grain[side],
                time=0.,start=0,call=9.,kick=9.,clap=9.,pitch=.4,swing=0.,
                bass=0.,reach=0.,wish=99.,song=0.,sweep=0.,verse=0,accent=0,arm=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,780),time=0.,start=0,call=9.,kick=9.,clap=9.,
                 swing=0.,bass=0.,reach=0.,wish=99.,song=0.,sweep=0.,verse=0,accent=0,arm=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["wish"] = 0. if f.pad["wish"].pressed else v["wish"]+dt
    v["call"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["call"]>.36):
        v.update(call=0.,pitch=h.pitch,accent=v["accent"]+1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if s.drop:
        v.update(start=e.beats,verse=s.drops,sweep=0.,song=1.,arm=1.)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    mirror, together = n//8%2,n//16%2
    second = v["verse"]>1
    k,a,t = v["kick"],v["clap"],v["time"]
    lift = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive,lift)
    note = np.exp(-v["call"]/.43)
    sung = min(1.,max(h.shine*1.42,h.level*1.2,note))
    chorus = bool(f.track.phrase.kind=="chorus") if f.track and f.track.phrase else s.storm>.6
    promise = max(lift,float(chorus)*sung,float(f.pad["embrace"].held),min(1.,max(0.,5-v["wish"])))
    v["song"] += (promise-v["song"])*(1-np.exp(-dt/(.14 if promise>v["song"] else 1.25)))
    other = v["song"]
    v["bass"] += (max(f.audio.bass,e.rumble)-v["bass"])*(1-np.exp(-dt/.14))
    bass = min(1.,v["bass"])
    # Each vocal attack opens the upper or lower fan first. Gravity
    # carries it back between notes. Beyond the tips only the print stays.
    v["sweep"] += dt*(.125 if s.scene%3==2 else .25)
    rocking = .5+.5*np.cos(2*np.pi*v["sweep"])
    wish = f.pad["embrace"].held or v["wish"]<1.
    reach = max(float(wish),float(second and s.since<2),min(1.,h.held*1.6)*float(together))
    v["reach"] += (reach-v["reach"])*(1-np.exp(-dt/.38))
    strength = min(1.,.05+.59*rocking+.16*sung+.28*note+.05*lift)
    v["arm"] += (strength-v["arm"])*(1-np.exp(-dt/(.105 if strength>v["arm"] else .46)))
    i,r,high,right = v["i"],v["r"],v["high"],v["gold"]
    leading = high==bool(v["accent"]%2)
    split = (leading*2.-1.)*(.12+.14*v["pitch"])*(1-lift)
    if second and mirror:
        split = np.where(right,-split,split)
    span = .42+1.19*v["arm"]*f.knob["armspan"]+.12*bass
    tip = np.clip(span+split+.23*v["rod"]+.46*v["reach"],.28,1.99)
    if s.since<8 and not wish:
        # One pair opens from the shoulders. On their reunion the hands
        # begin together, recoil and meet again on the fourth beat.
        beat = s.since
        if second:
            arc = .5+.5*np.cos(beat*np.pi/2)
            pose = .51+1.47*arc+.21*np.sin(beat*np.pi/2)*(high*2.-1.)
        else:
            arc = .5-.5*np.cos(np.pi*(min(beat*1.45,1.)+max(0.,beat-.69)*.5))
            pose = .56+1.20*arc
        blend = min(1.,(8-beat)/2)
        tip = np.clip(tip*(1-blend)+(pose+.20*v["rod"])*blend,.34,1.99)
    lag = tip-r
    feathers = f.knob["feathers"]
    ribs = abs(lag-.32*np.rint(lag/.32))
    ridge = (ribs<.086*feathers)&(lag>0)&(lag<.54+.69*bass)
    # A broad inner stroke, with dark seams between the outer feathers.
    wing = np.maximum(ridge*.58, (abs(lag)<.18+.09*go)*.85)
    wing += (r<.17+.31*bass)*(.35+.35*go)
    if second and s.since<8:
        wing += (abs(r-(2.-tip))<.16)*.53
    wing *= np.where(right,other,1.)*(.71+.21*go+.23*lift)
    edge = (abs(lag)<.058+.062*note)*np.where(right,other,1.)*(.44+.58*note+.21*lift)
    swap = second and ((n//8)%4 in (1,2)) and chorus
    # Soft blue snow under the unoccupied side. The two prints erase it.
    x,y = v["x"],v["y"]
    ice = (~high)&(r>1.04)&((abs(y)>.93)|(v["grit"]>.75))
    sky = high & (r>1.05)&(abs(y)>.93)&(abs(x-.34*np.sin(.4*t))<.65)
    spare = 1-np.minimum(1.,wing*1.65)
    snow = ice*spare*(.48+.22*bass)
    dusk = sky*spare*(.32+.24*h.level)
    # Kick sends bootprints away from centre. Clap brushes loose powder
    # over the top rail and down the far, unmarked post.
    if k<1.:
        boot = abs(r-2+1.85*k)
        snow += (~high)*(boot<.19+.10*go)*(.26+.59*go)*(1-.62*wing)
    if a<1.2:
        brush = 2-r-1.87*a
        snow += high*(abs(brush)<.32)*(v["grit"]>.3)*(.22+.55*go)*(1-.48*wing)
    if v["reach"]>.12:
        touch = abs(x-.25*v["reach"]*(1-2*mirror))
        edge += (touch<.22*v["reach"])*high*v["reach"]
    # Snow kicked back along the side beams. The hat catches individual flakes.
    z = v["z"]
    roll = abs(z-.76*np.sin(1.55*t+v["above"]*1.6))
    trail = (roll<.15+.22*bass)*v["vein"]*(.32+.42*go)
    hat = min(1.,2.8*e.air)*max(0.,1-4*abs(f.audio.beat-.5))
    dust = (v["flakes"]>.81)*hat*(z>-.55)
    slip = np.where(v["above"],a,k)
    spray = (abs(z-1+2.28*slip)<.26)*go*(.42+.26*lift)
    rgb[v["hem"]] = (trail+spray+dust)[:,None]*c["snow"]
    pre = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.21+.79*pre)
    # Lay the warm impression over the cool ground. The voice keeps its
    # light through the last bar, even as the powder disappears.
    body = np.empty((len(i),3),np.float32)
    for j in range(3):
        colour = np.where(right!=swap,c["honey"][j],c["rose"][j])
        base = snow*c["snow"][j]+dusk*c["dusk"][j]
        body[:,j] = (base+wing*colour)*s.light*(.22+.78*pre)+edge*c["down"][j]*s.hero_light
    rgb[i] = body
    rgb *= .18+.82*min(1.,3.4*f.energy)
