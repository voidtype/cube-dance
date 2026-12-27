"""A fire piston. The clap rams a brass head down a glass cylinder. Air
contracts to a violet wafer and the singer heats it rose. The downbeat
ignites the lint and spits the piston across the ceiling. Each syllable
throws fresh flame into its wake. The other tube catches, then both fire
inwards, and the last chorus carries the flame right over the roof."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Firestarter","artist":"Samantha Jade","bpm":129.0,"seconds":197}
SWATCHES = {"air":"#6010ff","heat":"#ff0065","fire":"#ff3700","brass":"#ffab20","spark":"#fff2bc"}
KNOBS = {"stroke":Knob(1,.4,1.25), "draught":Knob(1,.55,1.6)}
PADS = {"strike":Pad("fire","spark"), "bellows":Pad("hold","fire")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Distance a lick travels from the wick, over the top bend and
    # across the lintel. Split at the bend to send some along a rafter.
    paths = []
    for sign in (-1,1):
        side = sign*x
        post = (z>.73) & (side>.73)
        roof = (y>.73) & ((z>.73) | (side>.73))
        i = np.flatnonzero(post | roof)
        run = np.where(post,y+1,2.68-np.minimum(side,z))
        elbow = cube.corners & post
        run[elbow] = 1+y[elbow]+.4*(1.8-side[elbow]-z[elbow])
        paths.append((i,run[i],(z[i]>.73),g.lane[i].astype('f'),g.grain[i]))
    bed = np.flatnonzero((y<-.74) & ((abs(x)<.76) | (abs(z)<.76)))
    bar = np.flatnonzero((y>.74) & (z>.74) & (abs(x)<.76))
    return dict(h=Hero("voice",300,1090),s=Score(),paths=paths,bed=bed,bar=bar,x=x[bar],
                ash=np.where(abs(x)<.76,x,z)[bed],near=z[bed]>.76,grain=g.grain[bed],
                back=np.flatnonzero(cube.posts & (z<0)),y=y[cube.posts & (z<0)],
                kick=9.,clap=9.,syllable=9.,pitch=.4,hand=0,blow=9.,low=0.,t=0.,burn=0.,
                start=0,which=0,wind=0.,shots=[])


def add(rgb,i,c,w):
    k = np.flatnonzero(w>.009)
    if k.size:
        where = i[k]
        value = w[k].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[where,ch] += c[ch]*value


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",300,1090),kick=9.,clap=9.,syllable=9.,blow=9.,low=0.,
                 burn=0.,start=0,which=0,wind=0.,t=0.,shots=[],hand=0)
    h = v['h']
    s = v['s'].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,which=s.drops,shots=[])
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v['which'] = max(1,sum(p.kind=='chorus' and (not k or ph[k-1].kind!='chorus')
                                            for k,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12))
    n,d = e.beats-v['start'],v['which']
    swap,duet,act = n//8%2,n//16%2,n//32%3
    v['t'] += b
    t = v['t']
    v['kick'] = 0. if e.kick else v['kick']+b
    v['clap'] = 0. if e.snap else v['clap']+b
    v['blow'] = 0. if f.pad['strike'].pressed else v['blow']+b
    age = min(s.since,v['blow'])
    flash = np.clip((10-age)/2,0.,1.)
    go = max(s.drive,flash)
    v['low'] += (e.rumble-v['low'])*(1-np.exp(-b/.16))
    low = v['low']
    v['wind'] += b*(.75+.87*go+.47*e.air)*f.knob['draught']
    v['syllable'] += b
    if h.note or (h.on and abs(h.pitch-v['pitch'])>.2 and v['syllable']>.33):
        v.update(hand=1-v['hand'],pitch=h.pitch,syllable=0.)
        v['shots'] = v['shots'][-3:]+[[0.,v['hand'],h.pitch]]
    for jet in v['shots']:
        jet[0] += b
    v['shots'] = [j for j in v['shots'] if j[0]<1.68]
    word = max(h.level,np.exp(-v['syllable']/.52))
    coming = np.clip(1-s.togo/12,0,1)
    on = max(float(f.pad['bellows'].held),float(s.storm>.64 and d>0)*go,flash)
    v['burn'] += (on-v['burn'])*(1-np.exp(-b/(.16 if on else 1.25)))
    burn = max(v['burn'],flash)*(1-coming)
    front = (int(d==2)+swap+int(act==1))%2
    both = (d>=3 or duet or act==2) and burn>.36

    # The compressed air returns through the floor. The kick splits a
    # hot coal, bass pressure widens the two travelling edges of the bed.
    i,u = v['bed'],v['ash']
    wave = np.abs(u)-1.48*v['kick']
    depth = np.where(v['near'],1.,.03+.095*go+.28*flash)
    dross = np.sin(u*6+.9*t+.42*np.sin(u*14-3*t))
    coal = (dross> .68-.64*low) & (v['grain']>.38-.27*burn)
    add(rgb,i,c['fire'] if burn>.4 else c['heat'],coal*depth*(.32+.52*low+.31*flash))
    add(rgb,i,c['brass'],(abs(wave)<.155+.06*go)*depth*(.26+.66*go))
    i = v['back']
    gap = np.abs(v['y']+.75-2.17*v['kick'])
    add(rgb,i,c['heat'],(gap<.14+.14*low)*(.055+.06*go+.33*flash))
    # The displaced head skims the roof on a slap, and races right
    # across it on ignition. The two pistons meet in the last chorus.
    i = v['bar']
    u = v['x']*(1-2*front)
    stroke = min(v['clap'],age)
    ran = min(stroke*1.64,1.)
    dist = abs((abs(u) if both else u)-(.75-1.5*ran if both else -.75+1.5*ran))
    add(rgb,i,c['brass'],(dist<.23)*max(0.,1-stroke)*(.5+.6*go))
    add(rgb,i,c['air'],(abs(u)<.10+.39*low)*(.18+.39*go)*(1-burn))

    for j,(i,r,face,lane,grain) in enumerate(v['paths']):
        main = j==front
        lit = burn if (main or both) else .0
        hit = v['clap'] if main else v['kick']
        # Air trapped between plunger and wick. Short attack, elastic rebound.
        phase = min(1.,hit/.92)
        push = min(1.,phase*6)*np.cos(max(0.,phase-.16)*1.87)**2
        base = .18
        head = 1.67-min(1.39,(1.08+.29*low+.17*coming)*push*f.knob['stroke'])
        if age<1.38 and lit>.35:
            head = .21+3.65*min(1.,age/.98)**.72
        pressure = (1-lit)*(.94 if main else .42+.41*go)
        if pressure>.04 or age<1.38:
            air = (r>base) & (r<head-.13) & (lane<.31) & (r<1.66)
            add(rgb,i,c['air'],air*pressure*(.34+.39*low))
            disc = abs(r-(base+.27*(head-base)))<.065+.22*(1-push)
            add(rgb,i,c['air']*(1-word)+c['heat']*word,disc*pressure*(.68+.47*push))
            piston = abs(r-head)
            power = 1. if age<1.38 and lit>.35 else pressure
            add(rgb,i,c['brass'],(piston<.16)*power)
            add(rgb,i,c['spark'],(piston<.049)*power*(.65+.44*push))
            add(rgb,i,c['brass'],((r>head+.25)&(r<1.93)&(lane<.31))*pressure*.55)
        # A glowing wick catches each new syllable even with the piston idle.
        wick = (abs(r-.17)<.105+.14*word) & (grain<.28+.48*word)
        add(rgb,i,c['heat'],wick*(.34+.62*word))
        if lit>.04:
            # Independent tongues roll over the elbow of each strip. Their
            # dark hollows move more slowly than the burning edges.
            q = v['wind']+j*3.4
            curl = np.sin(5*r-4*q+lane*9)+.46*np.sin(12*r-6*q+lane*17)
            length = 1.06+.76*low+.48*word+.35*flash+.45*(d>=4)+.37*curl
            length += .48*e.thump if j else .48*e.crack
            if age<1.25:
                length = np.minimum(length+.58,.41+4.45*age)
            flame = np.clip((length-r)*4,0,1)*np.where(face,np.float32(1.),np.float32(.53))
            gas = np.clip(.51+.45*curl+.28*grain,0,1)
            hollow = curl + .42*grain-.2
            flame *= np.clip((hollow+.61+.35*flash)*4,0,1)
            add(rgb,i,c['heat'],flame*(hollow<-.1)*.62*lit)
            add(rgb,i,c['fire'],flame*(.61+.48*gas)*lit)
            add(rgb,i,c['brass'],flame*np.clip(gas-.67,0,1)*lit)
            add(rgb,i,c['heat'],(abs(length-r)<.23)*(grain>.48)*lit*.79)
            if age<.78:
                add(rgb,i,c['spark'],(abs(r-.26-3.65*age)<.24)*lit)
    rgb *= s.light*(1-.78*coming)*(1-.17*word)
    # A bright knot with a rose tail for each vocal onset, still visible
    # through the build as a spark confined to the trapped air.
    for age0,hand,pitch in v['shots']:
        j = front if burn>.38 and not both else hand
        i,r,face,lane,grain = v['paths'][j]
        m = .31+(1.18+pitch)*age0*(.53+.67*burn)
        gap = m-r-.12*lane
        glow = max(0.,1-age0/1.62)*s.hero_light
        add(rgb,i,c['heat'],((gap>0)&(gap<.30))*glow*.88)
        add(rgb,i,c['spark'],(abs(gap)<.12)*glow*.91)
    rgb *= min(1.,.19+3.7*f.energy)
