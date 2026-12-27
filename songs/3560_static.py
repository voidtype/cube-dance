"""Something in the air. Violet hairs stand up from the ground under a low
bruised cloud. Each pitched call sends a crooked leader down to meet them.
On contact just one front post burns through, the others collapsing. The
return stroke runs into the roof, the next into the earth, the last forks
at both ends. The sub keeps the ground charged between strikes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Something In The Air - Dark Sky Remix", "artist": "Dark Sky, Maya Jane Coles",
        "bpm": 120.0, "seconds": 391}
SWATCHES = {"cloud": "#766493", "charge": "#6504ff", "fork": "#be54ff", "bolt": "#f7edff"}
KNOBS = {"reach": Knob(1., .55, 1.4), "tremor": Knob(1., 0., 2.4)}
PADS = {"strike": Pad("fire", "bolt"), "attract": Pad("hold", "fork")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    q = (x > 0).astype(int) + 2*(z < 0)
    u = np.where(np.abs(x) < np.abs(z), x, z)
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    # A leader steps sideways from rod to rod, fixed until the next note.
    i = np.flatnonzero(cube.posts)
    rod = (np.abs(x[i]) > .91).astype(int) + 2*(np.abs(z[i]) > .91)
    path = (rod + (cube.xyz01[i, 1]*13).astype(int)) % 4
    return dict(score=Score(), hero=Hero("lead", 335, 900), q=q, lane=lane, u=u,
                post=i, height=cube.xyz01[i, 1], path=path, x=x, z=z, y=y,
                cloud=np.flatnonzero(cube.rails & (y > 0)),
                earth=np.flatnonzero(cube.rails & (y < 0)),
                joint=np.flatnonzero(cube.corners), diag=cube.diagonals,
                depth=np.where(z > .65, 1., np.where(z > -.75, .65, .36)).astype(np.float32),
                time=0., kick=9., clap=9., call=9., side=0, pitch=.45,
                start=0, age=90., root=0, strike=0, bass=0., count=0, tilt=1)


def ink(rgb, i, col, value):
    j = np.flatnonzero(value > .006)
    rgb[i[j]] += value[j, None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(time=0., kick=9., clap=9., call=9., age=90., start=0, count=0,
                 hero=Hero("lead", 335, 900), bass=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["age"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["tilt"] *= -1
    if s.drop:
        v["start"] = e.beats
        v["strike"] = s.drops
        if f.track and f.track.phrase:
            v["strike"] = max(1, sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if s.drop or f.pad["strike"].pressed:
        v.update(age=0., root=(v["strike"]-1)%2 if s.drop else 1-v["root"])
    v["call"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch) > .21 and v["call"] > .3):
        v.update(call=0., side=1-v["side"], pitch=h.pitch, count=v["count"]+1)
    t, k, snap, age = v["time"], v["kick"], v["clap"], v["age"]
    n = e.beats-v["start"]
    act, reply, swap = (s.scene+s.drops)%4, n//8%2, n//16%2
    contact = min(1., max(0., (9-age)/2))
    go = max(s.drive*min(1., .25+s.opened/24) if not s.drops else s.drive, contact)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    bass = v["bass"]
    force = .32+.68*go
    rise = max(e.lift, float(f.pad["attract"].held))
    call = max(np.exp(-v["call"]/.65), h.level)
    # A low torn ceiling. A clap splits it along the wind, hats pick out its frayed underside.
    i = v["cloud"]
    u, lane = v["u"][i], v["lane"][i]
    a = u*v["tilt"] if not swap else 2*np.abs(u)-.8
    rift = np.abs(a+.78-min(2., 2.7*snap))
    bank = np.sin(4*u+.75*t+1.2*lane+v["x"][i])+.42*np.sin(8*u-1.3*t)
    ink(rgb,i,c["cloud"],(bank > .20)*(v["z"][i] > .25)*(.48+.38*go)*v["depth"][i])
    ink(rgb,i,c["fork"],(rift < .27)*(v["z"][i] > .08)*max(0., 1.-snap)*force)
    off = max(0., 1-abs(f.audio.beat-.5)*5)*min(1., e.air*3)
    ink(rgb,i,c["bolt"],(np.cos(17*u+2*reply) > .76)*(v["z"][i] < .7)*off*.74)
    # Low pressure rolls out from the feet. The kick hits the earth before it climbs the hairs.
    i = v["earth"]
    d = .83-np.abs(v["u"][i])
    wave = np.abs(d+.12-min(1.45,1.75*k))
    foot = np.abs(d-.10-.49*bass-.17*np.sin(.83*t+3*v["x"][i]))
    ink(rgb,i,c["charge"], (foot < .09+.12*bass)*(v["z"][i] > .18)*go*(.45+.55*bass)*v["depth"][i])
    ink(rgb,i,c["fork"], (wave < .16)*(v["z"][i] > .12)*max(0., 1.-k)*go)
    i = v["joint"]
    high = v["y"][i] > 0
    spark = np.where(high, .38+.58*e.crack, (.23+.7*e.thump+.32*bass)*go)
    ink(rgb,i,c["cloud"],high*(~v["diag"][i])*(v["q"][i]==v["side"])*.42*e.crack)
    ink(rgb,i,c["charge"],v["diag"][i]*spark*(v["q"][i]==np.where(high,v["side"],reply)))

    # Four independent feelers. Every eight beats the answering rods change.
    i, y, path = v["post"], v["height"], v["path"]
    q, lane = v["q"][i], v["lane"][i]
    front = (q < 2) | (q == 2+reply)
    wind = np.sin((.65+.21*q)*t+q*2.3)
    if act == 2:
        wind = np.sin(1.57*t+3.14*(q%2))
    elif act == 3:
        wind = np.sin(3.14*t/2+q*1.57)
    tremble = f.knob["tremor"]*(.052*np.sin(9*t+lane*14)+.08*(lane-.5))
    rising = .12+.18*go+.16*bass+.13*wind+.21*rise+.14*e.thump+tremble
    rising *= f.knob["reach"]*(1-.85*contact)
    strand = (path+v["count"]+reply)%4
    body = (y < rising)*np.where(strand==0,1.,np.where(strand==1,.56,0.))*front
    ink(rgb,i,c["charge"],body*(.62+.49*go)*v["depth"][i])
    ink(rgb,i,c["fork"],(np.abs(y-rising)<.038)*front*force*(1-contact))
    ink(rgb,i,c["fork"],(np.abs(y-.09-1.4*k)<.09)*front*go*max(0.,1.-k)*(1-contact))
    # Return stroke divides at the joint and lights two branches back to the far corners.
    if contact:
        root = v["root"]
        for edge in (["cloud"] if v["strike"]==1 else ["earth"] if v["strike"]==2 else ["cloud","earth"]):
            j = v[edge]
            dist = np.maximum(1-v["z"][j],1-(2*root-1)*v["x"][j])
            gap = np.abs(dist-(age%2)*1.9)
            ink(rgb,j,c["fork"],(gap<.45)*contact)
            ink(rgb,j,c["charge"],(dist<1.1)*contact*.66)
        j = v["joint"]
        ink(rgb,j,c["fork"],(v["q"][j]==root)*contact)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.26*call)
    # Wide tip to a thin leader. It stops just short of a hair until the strike.
    landing = np.maximum(rising+.055, .8-.49*call-.19*rise+.12*v["pitch"])
    which = (q==v["side"]) | ((q==1-v["side"]) & (swap==1) & (go>.5))
    tip = np.abs(y-landing)
    light = which*(1-contact)*s.hero_light
    ink(rgb,i,c["fork"],(y>landing)*(strand==2)*light*(.55+.5*call))
    ink(rgb,i,c["bolt"],(tip<.045+.07*call)*light*(.51+.72*call))
    if contact:
        burn = (q==v["root"])*contact
        ink(rgb,i,c["bolt"],burn*(.66+.4*np.exp(-age)+.32*e.thump))
        ink(rgb,i,c["fork"],burn*(np.abs(y-(age%1))<.17))
    rgb *= min(1.,.25+4*f.energy)
