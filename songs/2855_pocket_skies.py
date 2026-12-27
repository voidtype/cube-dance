"""Universes. Eight closed boxes, each with a different sky. The singer
passes a silver bead between their lids, opening a red dwarf, a tidal
spiral or a backwards shower of stars. Bass dilates the little worlds.
All eight lids fly off on the chorus. Skies spill out through one another,
then trade boxes, gather in binaries and finally eclipse one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Universes", "artist": "ShockOne, Phetsta, Reija Lee", "bpm": 174.81, "seconds": 331}
SWATCHES = {"lagoon":"#00c6ac", "deep":"#005389", "dwarf":"#ff153d", "pearl":"#c6faff"}
KNOBS = {"orbit":Knob(1.,.25,2.), "lid":Knob(1.,.5,1.5)}
PADS = {"unseal":Pad("fire","lagoon"), "eclipse":Pad("hold","dwarf")}
TOUR = (3,7,5,1,3,1,5,7)
RATES = np.array([.21,.38,-.25,.20,.43,-.17,-.32,.28],np.float32)


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    j = a.near
    offset = abs(cube.xyz-cube.corner_xyz[j])
    # Angle about each box's inward diagonal, and distance along one
    # of three outlets. A sky can go right through its neighbour.
    angle = np.arctan2((offset[:,0]-offset[:,2])*.866,
                       offset[:,1]-.5*(offset[:,0]+offset[:,2]))
    other = j ^ np.array([4,2,1])[offset.argmax(axis=1)]
    routes = {}
    for l,r in zip(TOUR, TOUR[1:]+TOUR[:1]):
        i,u = cube.route(l,r)
        routes[l,r] = i,u
    worlds = {}
    for shift in (0,2,4,6):
        sky = j ^ shift
        waves = (sky==3)|(sky==5)|(sky==6)
        fire = (sky==1)|(sky==7)|(sky==2)
        worlds[shift] = sky,waves,fire,~(waves|fire)
    return dict(worlds=worlds, hero=Hero("voice",320,1240), score=Score(), j=j, other=other, angle=angle,
                dist=a.gaps.min(axis=1).astype('f'), diag=cube.diagonals, case=a.corner,
                dust=a.grain, front=z>.69, post=a.post, lane=a.lane.astype('f'), routes=routes,
                spin=np.arange(8,dtype='f'), open=np.zeros(8,'f'), k=9., clap=9., wave=90.,
                time=0., step=0, start=0, song=0., pitch=.5, note=10., beads=[], low=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,1240), k=9., clap=9., wave=90., time=0., step=0,
                 start=0, song=0., pitch=.5, note=10., beads=[], low=0.)
        v["spin"][:] = np.arange(8)
        v["open"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["note"] += b
    v["wave"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if s.drop or f.pad["unseal"].pressed:
        v.update(wave=0., start=e.beats)
        v["open"][:] = 1.
    n = e.beats-v["start"]
    act = (n//32)%4
    flip = n//8%2
    wave,k,snap = v["wave"],v["k"],v["clap"]
    spill = max(0.,min(1.,(11-wave)/3.))
    go = max(s.drive, spill)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["spin"] += b*RATES*f.knob["orbit"]*(.74+1.38*go+.9*low)
    # A new syllable hands the pearl on. A held vowel lifts the lid,
    # keeping the space open until the end of the breath.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.36):
        v["note"],v["pitch"] = 0.,h.pitch
        old = TOUR[v["step"]]
        v["step"] = (v["step"]+1)%8
        new = TOUR[v["step"]]
        v["beads"] = v["beads"][-2:]+[[0.,old,new,1.15+.74*h.pitch]]
        v["open"][old] = 1.
    sky = np.arange(8)
    target = .18+.72*(np.sin(v["spin"]*2.8)>.28)
    target *= .68+.32*go
    target[TOUR[v["step"]]] = .78+.22*h.level
    if v["time"]<16:
        target *= (sky%2==1)
    goal = np.maximum(target,spill)
    v["open"] += (goal-v["open"])*(1-np.exp(-b/np.where(goal>v["open"],.42,1.2)))
    j,dist,front = v["j"],v["dist"],v["front"]
    box = v["case"]
    # Each universe has its own rate, direction and texture.
    # After the chorus they can swap, even across the diagonal.
    shift = (0,4,2,6)[act] if s.drops or s.opened>32 else 0
    owner,whirl,sun,rain = v["worlds"][shift]
    theta = v["angle"]+v["spin"][owner]*3.4+dist*18
    swirl = np.sin(theta)
    opened = v["open"][j]
    scale = (.044+.088*opened+.059*low*go+.048*spill)*f.knob["lid"]
    glow = np.where(front,1.,.072+.048*go+.142*spill).astype('f')
    def shine(name,power):
        l = np.flatnonzero(power>.012)
        rgb[l] += c[name]*power[l,None]
    # Lids are a hairline on the lacing. They swing off the boxes on
    # the drop, leaving their four-pointed rims behind.
    seam = box & v["diag"] & (dist<.11) & (dist>.035)
    shine("pearl",seam*(.21+.15*opened)*(1-spill)*glow)
    pool = (dist<scale)*glow*(.21+.76*opened)*((opened>.41) | (~v['diag'] & (v['dust']>.58)))
    shine("lagoon",pool*whirl*(swirl>-.13))
    shine("deep",pool*whirl*(swirl<-.13)*.8)
    eclipse = f.pad["eclipse"].held or (act==3 and n//8%2==1)
    radius = scale*(.8+.17*np.sin(theta*.39))
    ring = (dist>radius*.58) | (~v["diag"] & (not eclipse))
    shine("dwarf",sun*pool*ring*1.24)
    shine("pearl",sun*pool*(abs(radius-dist)<.014)*.52)
    streak = (np.sin(77*dist+v["spin"][owner]*11+v["lane"]*4)>.12)
    shine("pearl",pool*rain*streak)
    shine("deep",pool*rain*(~streak))
    # A kick pushes concentric shells off the lower boxes. Snare
    # shatters the opposite diagonal into a spray of coral glass.
    if k<1.12:
        delta = dist-.09-k*.53
        shine("lagoon",(abs(delta)<.082)*((j&2)==0)*glow*go*.85)
        shine("deep",(abs(delta+.12)<.066)*v["post"]*go*glow)
    if snap<1.1:
        hit = (abs(dist-.055-.46*snap)<.091)*((j&2)>0)
        shine("dwarf",hit*(v["dust"]>.27)*glow*go)
        shine("pearl",hit*(v["dust"]>.84)*front*go*.77)
    # Both ends of every edge can launch. Cross the midpoint without
    # changing speed, using the far box's phase for the incoming sky.
    if s.drops and wave>24 and go>.45:
        # In the long instrumental passage, gravitational arcs link two
        # boxes at a time. Reverse the slingshot on the answering phrase.
        progress = .5-.36*np.cos(v["time"]*np.pi*(.5 if act%2 else 1.))
        radial = np.where((j&2)>0,dist,1.-dist)
        arc = abs(radial-progress)
        shine("deep",v["post"]*(arc<.18)*go*(front | (j==2+4*flip))*.78)
        shine("lagoon",v["post"]*(arc<.064)*go*front*.8)
    if go>.16 or spill:
        sky = np.arange(8) ^ shift
        if act==2:
            sky = sky & 5
        launch = v["spin"][sky]+.13*flip
        if wave<8:
            launch = (.59*wave + (sky%3)*.082).astype('f')
        elif act==1:
            launch *= 1.6
        hot_sky = (sky==1)|(sky==7)|(sky==2)
        awake = (v["open"]>.56) | (spill>.1)
        for source,u in ((j,dist),(v["other"],1.-dist)):
            path = u-launch[source]
            wake = path-np.rint(path)
            active = awake[source]
            breadth = .037+.034*low+.037*spill
            trail = (abs(wake)<breadth) & active & (~box)
            if eclipse:
                trail &= (dist>.25)
            w = trail*glow*go
            hot = hot_sky[source]
            shine("dwarf",w*hot)
            shine("lagoon",w*(~hot))
            shine("pearl",w*(abs(wake)<.017)*.50)
    rgb *= s.light*(.25+.75*min(1.,max(0.,s.togo/8)))*(1-.28*h.shine)
    for pearl in v["beads"]:
        age,l,r,speed = pearl
        pearl[0] += b
        i,u = v["routes"][l,r]
        progress = min(1.,age*speed)
        if progress>=1.:
            v["open"][r] = 1.
        lag = progress-u
        halo = np.clip(1.-abs(lag)/.085,0,1)
        tail = (lag>.057)*(lag<.195)*.31
        strength = min(1.,max(0.,(1.12-age)*2.3))*s.hero_light
        rgb[i] += c["pearl"]*((halo**.72+tail)*strength)[:,None]
    v["beads"] = [p for p in v["beads"] if p[0]<1.12]
    rgb *= min(1.,.23+3.8*f.energy)
    np.minimum(rgb,.84,out=rgb)
