"""Riding Spaceships. A wobbling pistachio saucer picks up a piebald cow,
inspects her, puts her down. She comes straight back for another go. A bass
burp grabs her, the high chirp swings her bell. At the drop three saucers
trade cows in flight. On the last ride she gets the controls and flies off."""
from math import sin, cos, pi, exp
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Riding Spaceships (Justin Martin vs. Leroy Peppers)", "artist":"Justin Martin", "bpm":120.0, "seconds":238}
SWATCHES = {"hull":"#86ff33","beam":"#ffdf45","milk":"#fff9fa","bell":"#ff5604","grass":"#00ac57"}
KNOBS = {"wobble":Knob(1,0,1.65), "gravity":Knob(1,.45,1.8)}
PADS = {"beam up":Pad("fire","beam"), "fleet":Pad("toggle","hull")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    def rails(*which):
        return np.concatenate([cube.paths[k] for k in which])
    roof = rails(3,9,11)
    floor = rails(1,8,10,0)
    leg = rails(5,7,4,6)
    trim = np.flatnonzero(cube.corners)
    # For a cow crossing a corner the distance continues along the
    # horizontal rail, with the same strip keeping its black patches.
    route = np.flatnonzero((z>.74)&(cube.posts | cube.corners | (abs(x)<1.01)))
    u = np.where(cube.posts[route], y[route], np.sign(y[route])*(2-abs(x[route])))
    return dict(score=Score(),bass=Hero("bass",48,235),chirp=Hero("lead",380,980),
                roof=roof, main=np.arange(len(roof))<len(cube.paths[3]), floor=floor, post=leg, trim=trim, route=route, height=u,
                x=x,y=y,z=z, flat=np.where(abs(x)<abs(z),x,z), diag=cube.diagonals,
                lane=(z[route]>1.14).astype(np.float32)+2*(abs(x[route])>1.14),
                clock=0.,start=0, kick=9., snap=9., bell=9., grab=9., ride=0.,
                hand=1, tug=0., spin=0., rumble=0., visit=0, tilt=.5)


def shine(rgb,i,tone,light):
    j = np.flatnonzero(light>.01)
    if j.size:
        rgb[i[j]] += light[j,None]*tone


def ease(x):
    a = max(0.,min(1.,x))
    return a*a*(3.-2*a)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snap=9.,bell=9.,grab=9.,ride=0.,start=0,visit=0,spin=0.,tug=0.,
                 rumble=0.,bass=Hero("bass",48,235),chirp=Hero("lead",380,980))
    h,ch = v["bass"],v["chirp"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    ch.hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bell"] += b
    v["grab"] += b
    v["rumble"] += (e.rumble-v["rumble"])*(1-exp(-b/.18))
    if ch.note:
        v.update(bell=0.,tilt=ch.pitch)
    if s.drop:
        v.update(ride=0.,start=e.beats,visit=s.drops,hand=1,spin=0.)
        if f.track and f.track.phrase:
            v["visit"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    n = e.beats-v["start"]
    fan = ease((11-s.since)/3)
    go = max(s.drive,fan)
    fleet = bool(f.pad["fleet"].active or fan or (s.drops and s.storm>.62))
    last = v["visit"]>=3
    t = v["clock"]
    low = v["rumble"]
    if h.note or f.pad["beam up"].pressed or s.drop:
        v["grab"] = 0.
        v["spin"] += .26+.56*h.pitch
        v["tug"] = 1.
    if f.pad["beam up"].pressed:
        v["ride"] = 1.45
    v["tug"] *= exp(-b/.44)
    tug = v["tug"]
    v["spin"] += b*(.24+.46*go)
    k, snap = v["kick"], v["snap"]
    # The ride has a wait, a snatch, an inspection and a much faster fall.
    # Fleet manoeuvres alternate between crossing and passing belly to belly.
    old = v["ride"]
    v["ride"] = (old + b*f.knob["gravity"]*(.54+.46*go)*(1.5 if fleet and n//16%2 else 1.))%8
    r = v["ride"]
    if r<old:
        v["hand"] *= -1
    hand = v["hand"]
    up = ease((r-.94)/2.75)-ease((r-5.42)/1.55)
    if fan:
        up = .5-.5*cos((s.since+v["visit"]-1)*pi*.53)
    pilot = last and (n//8%4==3 or s.calm>5 or (f.track is not None and f.track.phrase is not None and f.track.phrase.kind=='outro'))
    if pilot:
        up = max(up,ease((r-.8)/2))
    hover = sin(3*t)*.065*f.knob["wobble"]
    height = -.85+(1.56+.35*pilot)*up+hover+.18*tug
    x,y,z = v["x"],v["y"],v["z"]

    # A domed cockpit on the upper strip, a wide disc underneath.
    # A snare ejects a bright pair of outriders along the rim.
    i = v["roof"]
    u = v["flat"][i]
    main = v["main"]
    saucer = main | fleet
    wobble = (.17*sin(t*2.4)+.085*sin(t*5))*f.knob["wobble"]
    steer = hand*(.4+.29*sin(t*.77)) if not fleet else .3*cos(t*1.62)
    centre = np.where(main,steer+wobble,-steer*np.sign(x[i])+.16*sin(t*2))
    d = u-centre
    upper = y[i]>1.15
    radius = .58+.16*low+.19*e.crack+.15*fan
    width = np.where(upper,radius*.49,radius)
    disc = (abs(d)<width)&saucer
    port = abs((d*3.35-.4*v["spin"])%1-.5)<.13
    power = np.where(main,1.,.55+.25*fan)
    shine(rgb,i,c["hull"],disc*(~port)*power*(.63+.32*go))
    shine(rgb,i,c["milk"],disc*port*upper*power*(.42+.51*ch.level))
    exhaust = abs(abs(d)-(.12+1.47*snap))<.185
    shine(rgb,i,c["beam"],exhaust*max(0.,1-snap)*power*(.25+.75*go))
    # Telescope the tractor beams. The fields broaden to include the
    # outside strips at the hoof end, with rings moving towards the ship.
    i = v["post"]
    near = z[i]>0
    # The beams swap sides at the crossover. Only one rear pilot answers.
    swap = hand if up<.5 else -hand
    lit = ((np.sign(x[i])==hand)&near) | (near & fleet) | ((~near)&(fan>.3)&(x[i]*swap>0))
    altitude = y[i]
    reach = min(2., .64+1.16*low+.76*tug+.47*up+.55*fan)
    aperture = (abs(x[i])<1.15) | (altitude<-.17+.44*low)
    flow = np.sign(x[i])*swap if fleet else 1.
    coils = (altitude*1.84-flow*v["spin"]*.74+.32*(z[i]>1.15))%1
    beam = lit & aperture & (altitude>1-reach) & (coils<.36+.23*tug+.14*fan)
    shine(rgb,i,c["beam"],beam*np.where(near,1.,.46)*(.45+.42*low+.25*tug))
    ring = abs(altitude-1+min(2.,v["grab"]*3.25))<.21
    shine(rgb,i,c["hull"],ring*lit*max(0.,1-v["grab"])*go)
    # A crop circle kicked into the field, with a second expanding
    # ring of flattened grass. Footprints shuffle along the front.
    i = v["floor"]
    u = v["flat"][i]
    field = np.where(z[i]>.74,1.,np.where(z[i]<-.74,.09,.58))
    radial = abs(u-.22*hand*sin(t*.8))
    gap = radial-min(1.22,1.57*k)
    ring = (abs(gap)<.17+.09*low)*max(0.,1.2-k)
    grass = ((u*3.1+.28*sin(t*2)+.36*(y[i]<-1.15))%1<.27)
    shine(rgb,i,c["grass"],grass*field*(.26+.52*go+.19*low))
    shine(rgb,i,c["hull"],ring*field*go)
    if not fleet:
        toe = abs(u-hand*(.29+.38*cos(pi*r/4)))
        shine(rgb,i,c["milk"],(toe<.22)*(toe>.085)*(z[i]>.74)*(1-up)*.8)
    # Landing lights, alternating sides on hats. During a swap the
    # upper and lower crossings flip together at the sound of the bell.
    i = v["trim"]
    cross = v["diag"][i]
    front = z[i]>0
    high = y[i]>0
    wink = (x[i]*hand>0)^high
    select = (wink | (fan>.25))&front
    shine(rgb,i,c["hull"],select*(~cross)*(.19+.45*go+.29*fan))
    shine(rgb,i,c["beam"],front*cross*(wink==bool(n%2))*(.25+.68*e.air+.32*fan))
    if fan:
        shine(rgb,i,c["grass"],(~front)*high*cross*fan*.6)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # White body, revolving black patches, two pairs of sticking-out feet.
    # Carve through the beam to keep the silhouette even in full flight.
    i = v["route"]
    lane = v["lane"]
    for number in range(2 if fleet else 1):
        sign = hand*(1-2*number)
        other = (n//8+v["visit"])%2
        mid = height
        if number:
            mid = -.09-height if other else -.8+1.6*ease(1.-up)-hover
            if last and fan:
                mid = .74*sin(s.since*pi*1.06) - .06
        if pilot and number==0:
            mid += .58*up
        flip = -1 if (n//8+number)%2 else 1
        along = (v["height"]-mid)*flip
        roll = v["spin"]*(1-2*number)
        body = (along>-.43)&(along<.33)
        spot = np.cos(along*13+roll*3.1+lane*1.65)>.44
        feet = (along<-.41)&(along>-.66)&((lane==0)|(lane==1))
        head = (along>.34)&(along<.54)
        side = x[i]*sign>0
        cut = side & (abs(along)<.68)
        rgb[i[cut]] *= .035
        bell = abs(along-.26-.11*sin(v["bell"]*13)*v["tilt"])<.122
        white = ((body&~spot)|head|feet)&~bell
        shine(rgb,i,c["milk"],white*side*s.hero_light*(.73+.23*tug+.18*fan))
        shine(rgb,i,c["bell"],bell*side*s.hero_light*(.55+.93*exp(-v["bell"]/.45)))
    rgb *= min(1.,.19+3*f.energy)
