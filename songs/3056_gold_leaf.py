"""Millionaire's shortbread. The kick beds down the crumb, bass squeezes
caramel up the sides, and each syllable pulls a gloss across dark chocolate.
Claps stick squares of gold leaf to the corners. A silver knife drops through
the stack. The pieces slip on the offbeat, leaving threads, then only crumbs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Millionaire", "artist": "Kelis, André 3000", "bpm": 176.0, "seconds": 225}
SWATCHES = {"sand":"#ffbd64", "toffee":"#ff5903", "cocoa":"#9e1841",
            "foil":"#ffe226", "steel":"#e4edff", "glaze":"#ff98ab"}
KNOBS = {"caramel":Knob(1,.35,1.6), "slice":Knob(1,.5,1.52)}
PADS = {"cut":Pad("fire","steel"), "gild":Pad("hold","foil")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    cross = abs(x)<abs(z)
    rails = np.flatnonzero(cube.rails)
    w = np.where(cross,x,z)[rails]
    count = np.where(cross[rails],5,4)
    cell = (w+.84)*count/1.68
    post = np.flatnonzero(cube.posts)
    crumb = cube.rng.random(cube.n).astype(np.float32)
    return dict(hero=Hero("voice",275,910), score=Score(), x=x,y=y,z=z, grain=crumb,
                rails=rails,w=w,top=y[rails]>0,front=cross[rails]&(z[rails]>0),
                side=~cross[rails],cell=cell.astype(np.float32),post=post,
                thread=(abs(x[post])>.98)&(abs(z[post])>.98),
                corners=np.flatnonzero(cube.corners),diag=cube.diagonals,
                t=0.,age=99.,strike=9.,clap=9.,call=9.,tile=2,start=0,layer=0.,
                knife=9.,serving=0,turn=1,foil=np.zeros(8),pin=0,weight=0.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",275,910),age=99.,strike=9.,clap=9.,call=9.,tile=2,
                 start=0,knife=9.,serving=0,turn=1,layer=0.,weight=0.)
        v["foil"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["age"] += b
    v["strike"] = 0. if e.kick or s.drop else v["strike"]+b
    v["call"] += b
    v["clap"] += b
    if s.drop or f.pad["cut"].pressed:
        v.update(age=0.,start=e.beats,serving=s.drops)
        if f.track and f.track.phrase:
            v["serving"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12)
    n = e.beats-v["start"]
    t,a = v["t"],v["age"]
    odd = v["serving"]%2
    double = v['serving']>=3
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=='intro')
    act = (n//32+v["serving"])%3
    mirror = 1-2*(n//8%2)
    fan = min(1.,max(0.,(12-a)/4))
    eaten = (s.calm>7 and s.drops>0 and not fan) or bool(f.track and f.track.phrase and f.track.phrase.kind=='outro')
    go = max(fan,s.drive)
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-b/.16))
    low = v["weight"]
    v["layer"] = min(1.,v["layer"]+b/16)
    if h.note:
        v.update(call=0.,tile=(v["tile"]+(2 if h.pitch>.32 else 3))%5)
    if e.snap:
        v["turn"] *= -1
        v["clap"] = 0.
        v["pin"] = (v["pin"]+1)%4
        v["foil"][(3,5,7,1)[v["pin"]]] = 1.
    v["foil"] *= np.exp(-b/1.75)
    if s.drop or f.pad["gild"].held:
        v["foil"][[1,3,5,7]] = 1.
    if s.drop or f.pad["cut"].pressed or (e.beat and a<15 and n%4==0):
        v["knife"] = 0.
    else:
        v["knife"] += b
    # Three strata on the upright cut face. A kick compresses the crumb
    # and the syrup bulges until the next knock. A single filament joins them.
    i = v["post"]
    x,y,z = v["x"],v["y"],v["z"]
    front = z[i]>0
    side = np.sign(x[i])
    k = v["strike"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else t%1
    slip = max(0.,1-abs(phase-.59)*2.5)**.7*fan
    stagger = side*mirror if odd else np.sign(z[i])
    lift = .23*slip*stagger
    u = y[i]-lift
    reach = np.where(front,1.,.46*(side==mirror)*(not intro))
    if eaten:
        reach *= .21
    floor = -.58-.14*e.thump+.09*np.sin(1.2*t+side)
    biscuit = (u<floor)&(u>floor-.24-.08*go)
    add(rgb,i,c["sand"],biscuit*reach*(.42+.46*e.thump)*(.55+.45*v["grain"][i]))
    syrup = floor+.245+.48*low+.12*side*np.sin(t*.74)
    thickness = (.09+.135*low)*f.knob["caramel"]
    belly = abs(u-syrup)<thickness
    thread = (u<syrup)&(u>floor)&v["thread"]
    add(rgb,i,c["toffee"],(belly | thread)*reach*(.4+.58*low)*v["layer"])
    choco = (u>.54+.10*side*np.sin(.5*t)) & (u<.8)
    add(rgb,i,c["cocoa"],choco*reach*(.47+.4*go)*v["layer"])
    # Silver blade bites all the way down, straight then scissoring.
    knife = v["knife"]
    if knife<1.35:
        edge = .83-1.86*min(1.,knife)**1.55
        d = abs(abs(u)-.82*abs(edge)) if double else abs((u if odd else u*side)-edge)
        add(rgb,i,c["steel"],(d<.155*f.knob["slice"])*reach*min(1.,(1.35-knife)*3))
    # The front rail is a row of five squares. Alternate pieces peel away
    # from their neighbours. A kick scatters the crumbs the other way.
    i,cell,top = v["rails"],v["cell"],v["top"]
    w,front = v["w"],v["front"]
    travel = v["side"] & (x[i]*mirror>0)
    show = np.where(front,1.,np.where(travel,.54,.32*fan*top))
    centre = np.floor(cell)+.5
    bias = np.where(centre.astype(int)%2==0,1.,-1.)
    unit = cell-centre
    cut = abs(unit-.19*bias*slip)
    piece = cut<.282-.084*slip
    if fan and double:
        piece = piece & ((bias==mirror) | (top==(w>0)))
    tray = (~top)*piece
    fleck = v["grain"][i]
    press = (abs(w)<.12+1.02*min(1.,k*1.6)) if k<1 else (bias==mirror)
    crumbs = .30+.58*fleck+.29*e.thump
    if eaten:
        tray = tray & (fleck>.57)
    add(rgb,i,c["sand"],tray*show*crumbs*(.44+.49*press))
    if k<.92:
        add(rgb,i,c["toffee"],(~top)*(abs(abs(w)-.92*k)<.22)*show*(1-k)*go)
    # Chocolate slides across the tray and sets in a different direction
    # each phrase. Vocal attacks polish individual squares from edge to edge.
    glaze = (w*mirror<1.84*v["layer"]-.86)
    if intro:
        glaze = glaze & (abs(w)<.25+.49*v['layer'])
    if act==1 and not fan:
        glaze = glaze & (bias==v["turn"])
    cap = piece*top*glaze
    add(rgb,i,c["cocoa"],cap*show*(.42+.55*go)*(.22 if eaten else 1.))
    if fan:
        line = (abs(unit)>.36)&(abs(y[i])>.98)
        add(rgb,i,c["toffee"],line*show*fan*(.55+.43*slip))
        add(rgb,i,c["foil"],piece*show*(bias==mirror)*fan*.71)
        if knife<1.2:
            add(rgb,i,c["steel"],(abs(unit)>.405)*show*(top==(knife<.57))*.83)
    j = v["corners"]
    corner = (x[j]>0)*4+(y[j]>0)*2+(z[j]>0)*1
    gild = v["foil"][corner]*(.15 if eaten else 1.)
    add(rgb,j,c["foil"],gild*(.38+.62*v["diag"][j]))
    if v["clap"]<.86:
        swipe = abs(w*v["turn"]-.9+1.97*v["clap"])
        add(rgb,i,c["foil"],top*(swipe<.27)*show*(1-v["clap"])*(.45+.5*go))
    if fan:
        # Clear a dark channel ahead of the blade so even a gold square
        # visibly parts in two. The last batch gets two cuts from the outside.
        notch = abs(abs(w)-(.63 if double else .0))
        channel = front & (notch < .19*f.knob["slice"])
        rgb[i[channel]] *= .08
        add(rgb,i,c["steel"],channel*(notch<.063)*(top==(knife<.69))*fan)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    voice = max(h.level,np.exp(-v["call"]/.57))
    chosen = (abs(cell-v["tile"]-.5)<.43) & top & front
    if fan:
        chosen &= ~channel
    shine = abs(unit+.34-.68*min(1.,v["call"]*1.45))<.12
    add(rgb,i,c["glaze"],chosen*(.39+.55*voice)*s.hero_light)
    add(rgb,i,c["steel"],chosen*shine*voice*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
