"""Smooth Criminal. Four ivory suits lean from fixed heels in short guitar
accents. The further the hats tip in across the lintel, the longer the
black shadows behind the shoes. Kick stamps the spats, snare flicks the
cuffs and the bass stretches the shadows. At the chorus the whole line
freezes past the point of balance, then snaps upright. Next time they
straighten in canon. In the bridge a single collar answers the singer."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Smooth Criminal", "artist": "Alien Ant Farm", "bpm": 126.87, "seconds": 208}
SWATCHES = {"ivory": "#ffefca", "dove": "#2084ff", "midnight": "#1236a8", "spat": "#fbffff"}
KNOBS = {"angle": Knob(1.,.48,1.18), "brim": Knob(1.,.62,1.67)}
PADS = {"lean": Pad("hold","dove"), "stamp": Pad("fire","spat")}


def setup(cube):
    x,y,z = cube.xyz.T
    # One distance scale up the post and over the corner, with parallel
    # scales on both sides of each suit for the lapels.
    post = cube.posts
    top = (y>.99) & ~post & (abs(z)>.99)
    j = np.flatnonzero(top | post)
    face = (z[j]>0)
    who = (x[j]>0).astype(int)+2*(~face)
    up = np.where(post[j], y[j]+1, 2.23+1.16-abs(x[j]))
    lane = np.where(post[j],abs(x[j]),y[j])
    floor = np.flatnonzero((y<-.99) & ~post)
    ceiling = np.flatnonzero(cube.rails & (y>.99) & (abs(z)<.99))
    return dict(hero=Hero("lead",320,1040), guitar=Hero("lead",135,415), score=Score(),
                j=j, who=who, front=face, up=up, edge=abs(z[j])>1.15, outer=lane>1.15, lace=cube.diagonals[j],
                feet=floor, X=x[floor], Z=z[floor], sole=y[floor]<-1.15,
                crossed=cube.diagonals[floor], ceiling=ceiling, depth=z[ceiling],
                count=0, start=0, attack=9., pick=.45, thud=9., snap=9., echo=9.,
                t=0., part=0, step=1, swing=1, bass=0., target=np.zeros(4),
                lean=np.zeros(4), hot=np.zeros(4), lag=np.array([0.,.34,1.02,.68]))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1040),guitar=Hero("lead",135,415),attack=9.,
                 thud=9., snap=9., echo=9., start=0, count=0, part=0, bass=0.)
        v["lean"][:],v["target"][:],v["hot"][:] = 0.,0.,0.
    h,g = v["hero"],v["guitar"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g.hear(f.audio,e,f.dt,s.span)
    for name in ("t","attack","thud","snap","echo"):
        v[name] += b
    if s.drop:
        v.update(start=e.beats,part=s.drops,count=0,echo=0.)
        if f.track and f.track.phrase:
            v["part"] = 1+sum(q.kind=="chorus" and f.track.phrases[k+1].kind!="chorus"
                              and f.track.phrases[k+1].time<(f.track.elapsed or 0)
                              for k,q in enumerate(f.track.phrases[:-1]))
    n = e.beats-v["start"]
    style = (s.scene+v["part"])%4
    bridge = bool(f.track and f.track.phrase and f.track.phrase.kind=="bridge")
    fan = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,fan)
    if e.kick or f.pad["stamp"].pressed or s.drop:
        v.update(thud=0.,step=-v["step"])
    if e.snap:
        v.update(snap=0.,swing=-v["swing"])
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.15))
    bass = v["bass"]
    # Pick attacks and changes of fret within a continuous distorted tone.
    # The high octave takes over when the lower strings leave space.
    voice = g if g.on and g.level>.74*h.level else h
    pick = voice.pitch
    fresh = g.note or h.note or (voice.on and abs(pick-v["pick"])>.137)
    v["hot"] *= np.exp(-b/.29)
    v["target"] *= np.exp(-b/(.66+.44*g.level))
    if fresh and v["attack"]>.135:
        v.update(attack=0.,pick=pick,count=v["count"]+1)
        solo = (v["count"]+n//8)%2
        if style==1:
            solo = int(pick>.47)
        answer = .18 if style==0 else .51
        depth = .36+.56*pick
        v["target"][:] = depth*np.array([answer,answer,1.,1.])
        v["target"][solo] = .92-.45*pick if style==2 else depth
        v["hot"][solo] = 1.
        v["hot"][3-solo] = .78
        if style==3:
            v["hot"][1-solo] = .7
    # Count in on the heels. Stop hard for two beats, then release from
    # one heel to the next the second time. The riff plays on the hatbands.
    goal = v["target"].copy()
    if n//8%2:
        goal[2:] = goal[:2][::-1]
    if n//16%2:
        goal[1] = 1.-goal[0]
    goal *= .63+.37*go
    goal += .1*bass
    if s.togo<8:
        goal *= .14+.86*max(0.,s.togo/8)
    lag = v["lag"] if v["part"]>=2 else np.zeros(4)
    age = v["echo"]-lag
    if s.since<5:
        goal = np.where(age<0.,.06,np.where(age<2.,1.,np.where(age<3.,0.,goal)))
    elif style==3 and n%8>=6:
        goal[::2] = .93
        goal[1::2] = .02
    if bridge:
        lead = int(h.pitch>.48)
        goal[lead] = .15+.87*h.level
        goal[1-lead] *= .12
    if f.pad["lean"].held:
        goal[:] = 1.
    v["lean"] += (goal-v["lean"])*(1.-np.exp(-b/(.064 if s.since<5 else .108)))
    # Project the rotating figure onto the truss. The hat moves inwards
    # as sin(angle), the shoulder drops as cos(angle). The feet never move.
    j,who,u = v["j"],v["who"],v["up"]
    rays = np.minimum(1.12,v["lean"]*f.knob["angle"])
    hot = v["hot"][who]
    rear = (v["edge"] & v["outer"]) | ((u>2.) & (fan>.25))
    weight = np.where(v["front"],1.,rear*(.19+.19*go+.11*fan))
    hat = 2.17+1.04*np.sin(rays)[who]
    down = 1.-np.cos(rays)[who]
    brim = u-hat
    backbeat = np.exp(-v["snap"]/.43)
    high = 1.78-1.28*down
    outer = v["outer"]
    # Jacket, waistcoat and cutaway. The sleeves on opposite diagonals
    # answer one another, the snare showing a broad French cuff.
    cuff = .71+.59*backbeat+.36*(who%2==(v["swing"]>0))-.52*down
    if s.since<2.:
        cuff = np.where(age[who]>=0.,.56,cuff)
    sleeve = (u>cuff) & (u<high) & outer
    chest = (u>high-.47-.22*fan) & (u<high+.08) & ~outer
    trouser = (u>.26) & (u<.49+.21*bass) & outer
    collar = (abs(u-high)<.08+.06*h.level)
    if bridge:
        collar &= who==lead
        hot = np.where(who==lead,h.level,0.)
    shirt = (chest | sleeve | trouser)*(.46+.20*bass+.28*fan)
    wrist = (abs(u-cuff)<.08+.14*backbeat) & outer
    # Shadow of the tilted hat on the outside of the jacket.
    tail = (u>high+.22) & (brim<-.23) & outer & ~v["lace"]
    lining = tail*(.55+.38*go) + (~outer & (u>.36) & (u<cuff) & (u>.77))*.63*go
    hatband = abs(brim+.055)<.107*f.knob["brim"]
    felt = (abs(brim)<.25*f.knob["brim"]) & ~hatband & ~v["lace"]
    band = hatband | (v["lace"] & (abs(brim)<.19))
    cloth = np.maximum(shirt,felt*(.68+.26*fan))
    # Blue silk runs down the lapel, then knots into a bow on the hold.
    lapel = (u>high-.32-.22*fan) & (u<high-.09) & ~outer
    # Let the top of the sleeve carry the fold all the way to the brim.
    fold = tail & (down>.34) & v["front"]
    lining[fold] = 0.
    band |= fold
    cloth[lapel | band] = 0.
    band |= lapel
    rgb[j] = ((cloth*weight)[:,None]*c["ivory"] + (lining*weight)[:,None]*c["midnight"]
              + ((wrist | collar)*weight*(.53+.47*backbeat))[:,None]*c["spat"]
              + (band*weight*(.72+.3*fan))[:,None]*c["dove"])

    # A snare flick travels the length of both ribbons trailing the hats.
    i,d = v["ceiling"],v["depth"]
    wave = abs(d-1.+2.2*v["snap"])
    rip = (wave<.43)*(.32+.58*go)
    rgb[i] = rip[:,None]*c["dove"]
    # White spats. The kick drives a pair of soles inwards, leaving
    # black shadows on blue floorboards behind the planted heels.
    i,x,z = v["feet"],v["X"],v["Z"]
    side = (x*v["step"]>0)
    stamp = np.exp(-v["thud"]/.36)
    click = np.exp(-abs(age[:2][(x>0).astype(int)]-2.23)/.32)
    power = np.maximum(stamp,click)
    instep = 1.04-abs(x)
    toe = (.23+.21*bass+.36*power)*np.where(side | (fan>.1),1.,.58)
    shoe = (z>.98) & (instep<toe) & (~v["crossed"] | (power>.56))
    white = shoe*(.46+.36*power+.18*fan)
    line = (z>.98) & (abs(instep-toe)<.085)
    length = .45+1.05*bass+.40*v["lean"][:2][(x>0).astype(int)]
    cut = abs(z-(1.-length))
    floor = (abs(x)>.99) & (z<.99) & (cut>.28) & (z>-.95) & (v["sole"] | (fan>.5))
    light = floor*np.where(v["sole"],.31+.33*go,.3+.46*power)
    rgb[i] = (white[:,None]*c["spat"] + (line | (floor & (cut<.38)))[:,None]*c["dove"]
              + light[:,None]*c["midnight"])
    hold = .17+.83*min(1.,max(0.,s.togo/8))
    rgb *= hold*s.light
    # Each picked note catches one hat. Keep the thin blue band intact.
    shine = ((felt | collar) & ~band)*hot*weight
    lit = np.flatnonzero(shine>.03)
    rgb[j[lit]] += (shine[lit]*s.hero_light)[:,None]*c["spat"]
    rgb *= min(1.,.18+3*f.energy)
