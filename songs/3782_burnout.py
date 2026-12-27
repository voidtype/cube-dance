"""Black Betty on the handbrake. Two red tail lights shake above the rear tyres.
Every guitar attack squeezes another slab of smoke out from under them. A kick
spits red dirt across the road and a snare tears a hole right through the stack.
The first chorus buries the ute. On the next, the tyres draw black doughnuts.
The last burnout shreds the rubber into ribbons flailing over the roof."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Black Betty - Edit", "artist": "Spiderbait", "bpm": 124.0, "seconds": 205}
SWATCHES = {"lamp":"#ff0610", "dirt":"#f24603", "dust":"#ff942a", "smoke":"#ffe2bc"}
KNOBS = {"rev":Knob(1,.45,1.8), "smoke":Knob(1,.45,1.45)}
PADS = {"burnout":Pad("fire","smoke"), "brake":Pad("hold","lamp")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    road = np.flatnonzero((y<0)&~cube.posts)
    roof = np.flatnonzero((y>0)&~cube.posts)
    posts = np.flatnonzero(cube.posts)
    # Tyre travel around the road, zero between the tail lights.
    scale = np.maximum(abs(x),abs(z))
    a,b = x/scale,z/scale
    run = np.where(b>=abs(a),a,np.where(a>=abs(b),2-b,np.where(-b>=abs(a),4-a,6+b)))
    run = (run+1)%8-1
    return dict(hero=Hero("stab",275,1650),score=Score(),road=road,roof=roof,posts=posts,
                run=run[road], u=run[roof], y=y[posts], x=x[posts], z=z[posts],
                soot=g.grain[posts], lane=g.lane[posts].astype(np.float32),
                gravel=g.grain[road], front=(z[road]>.78), cross=cube.diagonals[road],
                puffs=[], kick=9., crack=9., turn=0., rev=0., low=0., edition=0, anchor=0,
                hand=0, manual=99., hit=9., rapid=0.)


def put(rgb, i, ink, val):
    j = np.flatnonzero(val>.01)
    rgb[i[j]] += ink*val[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("stab",275,1650),puffs=[],kick=9.,crack=9.,turn=0.,rev=0.,
                  low=0.,edition=0,anchor=0,hand=0,manual=99.,hit=9.,rapid=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st.update(anchor=e.beats,edition=s.drops,turn=0.)
        if f.track and f.track.phrase:
            st["edition"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["anchor"]
    gear = st["edition"]
    manual = f.pad["burnout"].pressed
    st["manual"] = 0 if manual else st["manual"]+dt
    age = min(s.since,st["manual"])
    blast = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive, blast, min(1.,f.energy*1.65)*.75)
    st["kick"] = 0 if e.kick or s.drop else st["kick"]+dt
    st["crack"] = 0 if e.snap else st["crack"]+dt
    k,snap = st["kick"],st["crack"]
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.12))
    bass = st["low"]
    st["hit"] += dt
    st["rapid"] *= np.exp(-dt/5)
    if h.note or s.drop or manual or (st["hit"]>.94 and (e.snap or (e.kick and h.level>.23))):
        if st["hit"]<.82:
            st["rapid"] = min(1.,st["rapid"]+.35)
        st["hand"] ^= 1
        st["hit"] = 0.
        st["puffs"] = st["puffs"][-3:]+[[0.,st["hand"]]]
    if s.drop or manual:
        st["puffs"] = [[a,j%2] for j,a in enumerate((0.,.68,1.36,2.04))]
    brake = f.pad["brake"].held
    spin = not brake and (gear>=2 and (s.storm>.55 or go>.68) or st["rapid"]>.75 and gear)
    shred = gear>=3 and (blast or n//16%2 or s.scene%3==2)
    st["rev"] += dt*(.32+.51*bass+.19*e.thump)*f.knob["rev"]
    if spin:
        st["turn"] += dt*(1 if n//8%2 else -1)*(.58+.7*bass+.34*e.thump)*f.knob["rev"]
    turn = st["turn"] if spin else 0.
    # A sideways skid under a pair of fixed brake lights. Black contact
    # patches with orange leading edges cut through the moving gravel.
    i,r = st["road"],st["run"]
    tread = abs((r-turn+1)%2-1)
    grit = st["gravel"]
    near = st["front"]
    tire = .28+.19*bass
    wake = (tread>tire)&(tread<tire+.19+.13*bass)
    if shred:
        wake &= np.cos(17*r-5*st["rev"])>-.35
    traction = np.where(near,1.,.61 if spin or blast else .18)
    put(rgb,i,c["dirt"],wake*(.33+.44*bass+.23*blast)*traction*go)
    put(rgb,i,c["dust"],(abs(tread-tire)<.052)*(.48+.46*bass)*traction*go)
    wheel = abs((r+4)%8-4)
    fan = abs(abs(wheel-.94)-1.72*k)
    put(rgb,i,c["dirt"],(fan<.255)*(grit>.18)*go*max(0.,1.15-k))
    put(rgb,i,c["dust"],(fan<.095)*(grit>.48)*go*max(0.,1-k))
    lamp = abs(wheel-.83-.046*e.thump)
    mask = (lamp<.19)&~st["cross"]
    rgb[i[mask]] = c["lamp"]*(1.25 if brake else .71+.5*e.thump+.28*blast)
    put(rgb,i,c["lamp"],(lamp<.065)*(.5+.5*e.crack))

    # Smoke on either side of the tailgate. The wind bends individual
    # strands and the back wheels get the wake a fraction of a beat late.
    i,y,x,z = st["posts"],st["y"],st["x"],st["z"]
    front = z>0
    drift = st["lane"]-.5
    trail = np.zeros_like(y)
    for puff in st["puffs"]:
        puff[0] += dt
        t,side = puff
        plume = (x>0)==bool(side)
        pos = -1.+t*(.87+.12*go)-.29*(~front)-.17*(~plume)
        d = abs(y-pos+drift*(.11+.12*t)+.065*np.sin(x*5+t*4+y*3))
        roll = np.clip((f.knob["smoke"]*(.155+.049*t+.018*blast)-d)*17,0,1)
        weight = np.where(plume|bool(blast),1.,.48)
        np.maximum(trail,roll*weight*min(1.,max(0.,(3.12-t)*.8)),out=trail)
    st["puffs"] = [p for p in st["puffs"] if p[0]<3.15]
    hole = abs(y-(.1 if n//8%2 else -.24))
    tear = max(0.,1-snap*1.95)*min(1.,age/1.35)
    trail *= np.where(hole<.83*tear,.04,1.)
    trail *= np.where(front,1.,.22 if spin or blast else .09)
    trail *= (.62+.43*go+.24*blast)*(.72+.28*st["soot"])
    put(rgb,i,c["smoke"],trail*(.82+.18*y))
    put(rgb,i,c["lamp"],trail*np.clip(-y+.18,0,1))
    put(rgb,i,c["dirt"],(abs(hole-.83*tear)<.125)*tear*go*front)
    # Compression under the tray even while the riff is taking a breath.
    piston = (y<-.63+.21*bass+.15*e.thump)&front
    put(rgb,i,c["lamp"],piston*(.54+.39*bass))
    rgb *= s.light*min(1.,.22+s.togo/9)
    # A whip of rubber over the roof on the snare. The final burst
    # leaves two ragged strips waving in opposite directions.
    i,u = st["roof"],st["u"]
    side = np.where(u>4,u-8,u)
    cut = abs(abs(side)-2.84*snap)
    put(rgb,i,c["dust"],(cut<.24)*max(0.,1-snap)*go*s.hero_light)
    if shred or blast:
        whip = np.sin(4.6*side+np.sign(side)*st["rev"]*3.2)
        if shred:
            whip = np.cos(9*side+st["rev"]*5)
            # Two unravelling shreds wind up opposite sides through the smoke.
            shreds = np.sin(10*y+x*st["rev"]*5+drift*3)
            slit = front & (shreds>.20)
            rgb[st["posts"][slit]] *= .06
            put(rgb,st["posts"],c["lamp"],(shreds>.75)*front*go*s.light)
        put(rgb,i,c["dirt"],(whip>.56)*(abs(side)<1.55)*(.44+.31*blast)*go*s.light)
    # Every fresh exhaust pulse has a sharp ivory lip.
    lip = abs(y+1-min(2.,st["hit"]*1.25))
    put(rgb,st["posts"],(c["smoke"]*.86),(lip<.13)*front*max(0.,1-st["hit"])*s.hero_light)
    rgb *= min(1.,.14+f.energy*3.3)
