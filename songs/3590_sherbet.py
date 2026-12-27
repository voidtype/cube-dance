"""Ecstasy. A necklace of pistachio and tangerine sweets slung round the front.
The bass stretches the cord and each syllable bites into one disc, showing its
sugary middle. The knot breaks on the drop. The sweets ricochet down both posts,
spill down the sides and bounce in time. The next break turns gravity over."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ecstasy (feat. Bambie)", "artist": "Fabich, Pastel, Jafunk", "bpm": 120.0, "seconds": 147}
SWATCHES = {"lime": "#8bef27", "mint": "#02e8a0", "orange": "#ff5903",
            "sugar": "#fff9c9", "cord": "#098665"}
KNOBS = {"stretch": Knob(1.,.35,1.65), "bounce": Knob(1.,.4,1.55)}
PADS = {"snap": Pad("fire","orange"), "float": Pad("hold","mint")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    depth = cube.rails & (np.abs(z)<np.abs(x))
    # On either half of the necklace measure from the clasp under the chin
    # to the knot at the nape. Force both endpoints to meet in the middle.
    u = np.where(cube.posts,2+y,np.where(y<0,np.abs(x),4-np.abs(x)))
    faces = []
    for sign in (-1,1):
        i = np.flatnonzero((x*sign>=0) & ~depth & (z>0))
        i = i[np.argsort(u[i])]
        faces.append((i,u[i],z[i]>.96))
    j = np.flatnonzero(depth)
    a = np.arange(7,dtype=np.float32)
    return dict(hero=Hero("voice",295,750),score=Score(),faces=faces,rail=j,
                z=1-z[j],high=y[j]>0,right=x[j]>0,a=a,base=(a+.5)*4/7,
                time=0.,start=0,throw=99.,count=0,up=False,k=9.,clap=9.,
                bite=9.,focus=3,mouth=0,low=0.,pitch=.5)


def rim(d,w):
    return np.clip((w-np.abs(d))*52+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,750),time=0.,start=0,throw=99.,count=0,up=False,
                 k=9.,clap=9.,bite=9.,focus=3,mouth=0,low=0.,pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["snap"].pressed:
        v.update(throw=0.,start=e.beats,up=not v["up"] if v["count"] else False,count=v["count"]+1)
        if s.drop and f.track and f.track.phrase:
            strikes = sum(ph.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                          for k,ph in enumerate(f.track.phrases) if ph.time<=(f.track.elapsed or 0)+.2*s.span)
            v["up"] = strikes in (3,4)
    else:
        v["throw"] += dt
    age = v["throw"]
    n = e.beats-v["start"]
    loose = min(1.,max(0.,(16-age)*.25))
    lift = max(0.,min(1.,(10-age)/2))
    drive = max(s.drive,lift)
    v["time"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["bite"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.115))
    t,low,k,clap = v["time"],v["low"],v["k"],v["clap"]
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.26 and v["bite"]>.34):
        v.update(focus=1+int(round(4*h.pitch)),bite=0.,mouth=1-v["mouth"],pitch=h.pitch)
    bite = max(.74*h.level,np.exp(-v["bite"]/.54))
    flick = np.exp(-k/.43)*np.cos(8*k)
    a = v["a"]
    upside = v["up"] or f.pad["float"].held
    for hand,(i,u,outside) in enumerate(v["faces"]):
        sign = 1 if hand else -1
        # A standing wave in the elastic. Every eight beats change
        # the fixed end. The two hands pull together, then in opposition.
        phase = (.5 if n//8%2 else 0.) + .55*a
        if s.scene%2:
            phase = phase[::-1]
        pull = (.28*low+.31*flick)*f.knob["stretch"]*drive
        tug = np.sin(phase)*pull*(sign if n//16%2 else 1.)
        sway = .24*np.sin(t*.92+hand*2.1+a*.54)
        loc = v["base"]+tug+sway-.31*(1-drive)
        if loose:
            # Each disc falls freely until it reaches the pile below.
            # It rebounds to a smaller height, then the kick launches it anew.
            delay = .08*(6-a)+hand*.18
            fall = np.maximum(0.,age-delay)
            pile = .17+.36*a
            hit = np.sqrt(np.maximum(.02,v["base"]-pile)/1.65)
            after = np.maximum(0.,fall-hit)
            hop = (after/(.76+.15*a))%1
            recoil = 4*hop*(1-hop)*np.exp(-after*.29)
            drum = np.clip((k-.043*a-.095*hand)*1.62,0,1)
            bounce = (.56+.19*a)*recoil+4*drum*(1-drum)*(.41+.105*a)
            dropped = np.where(fall<hit,v["base"]-1.65*fall**2,pile+bounce*f.knob["bounce"])
            loc = loc*(1-loose)+loose*(4-dropped if upside else dropped)
        if f.pad["float"].held:
            loc = 2+.72*(loc-2)+.44*np.sin(1.7*t+a)
        loc = np.clip(loc,.09,3.91)
        # Draw each sweet as a solid coloured rim around a chalky centre.
        # Search the sorted LEDs only once per end, even in a tangled pile.
        width = .115+.037*drive+.014*low-.029*loose+.008*lift
        radius = width+.029*np.cos(phase+1.6*t)
        if n//16%2 and not loose:
            radius[(hand+n//8)%2::2] *= .61
        if hand==v["mouth"]:
            radius[v["focus"]] += .17*bite
        if drive<=.42:
            radius[::3] *= .55
        left = np.searchsorted(u,loc-radius)
        right = np.searchsorted(u,loc+radius)
        cord = outside & (u<loc.max()) & (u>loc.min())
        paint = c["cord"]*(cord*(1-loose)*(.205+.082*low))[:,None]
        # Save the sweet being sung until last, so it never gets buried.
        for step in range(1,8):
            m = (step+v["focus"])%7
            active = m==v["focus"] and hand==v["mouth"]
            section = slice(left[m],right[m])
            r = (u[section]-loc[m])/radius[m]
            tint = c["orange"] if (m+hand+n//8)%2 else c["mint"] if m%3 else c["lime"]
            strength = .61+.19*drive+.19*lift+.15*low
            sweet = tint*((1-.34*r*r)*strength)[:,None]
            sugar = (np.abs(r+.54)<.15)*(.42+.36*e.air)
            if active:
                sugar = np.maximum(sugar,(np.abs(r)<.87)*(.46+.96*bite))
                sweet[(r>.43) & (r<.86) & (bite>.52)] = 0.
                sugar[r>.43] *= .08
            paint[section] = sweet+c["sugar"]*sugar[:,None]
            if active:
                paint[section][r<-.81] = 0.
        # The clap pulls both loose ends of the knot outwards.
        if clap<.84:
            cut = rim((u if upside else 4-u)-clap*2.45,.19+.09*low)
            paint += c["sugar"]*(cut*(1-clap)*drive)[:,None]
        rgb[i] = paint
    i,z = v["rail"],v["z"]
    bottom = v["high"]==upside
    lag = .2*v["right"] if n//8%2 else 0.
    out = z-2.6*k+lag
    scuff = rim(out,.26+.21*low)*bottom*max(0.,1-k)
    slingshot = rim(z-2.35*clap,.27)*(~bottom)*max(0.,1-clap)
    rgb[i] = (c["orange"]*scuff[:,None]+c["mint"]*slingshot[:,None])*drive
    if loose:
        spill = (z*1.6-1.9*age+.37*v["right"])%1.
        rgb[i] += c["lime"]*((spill<.49)*bottom*loose)[:,None]
        rgb[i] += c["sugar"]*((spill<.14)*bottom*loose)[:,None]
    rgb *= min(1.,.2+3*f.energy)*s.hero_light*(.19+.81*min(1.,max(0.,s.togo/8)))
