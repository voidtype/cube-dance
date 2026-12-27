"""The last palm on the seafront. The voice combs a crown of green fronds
over the roof. Wind drives the trunk down on its roots until it lies across
the front sill, chalk white at the break. It recoils in two bounces. The next
squall folds it twice, then the hurricane tears the crown free and sends it
cartwheeling ahead of the tide. Tin skips across the waves on each snare.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hurricane (feat. Eyes That Lie)", "artist": "Mat Zo", "bpm": 130.0, "seconds": 315}
SWATCHES = {"leaf": "#00f576", "tip": "#c6ff76", "trunk": "#a4aa32",
            "deep": "#006e80", "surf": "#00d6bf", "tin": "#eaffff"}
KNOBS = {"gust": Knob(1,.25,1.8), "fronds": Knob(1,.55,1.4)}
PADS = {"flatten": Pad("fire","leaf"), "high tide": Pad("hold","surf")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    front = np.flatnonzero((cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))) & (z>0))
    # From the root at bottom left, positive distance climbs the trunk and
    # crosses the roof. Negative distance follows the beach to the right.
    u = np.where(cube.posts | cube.corners,
                 np.where(x<0,(1+y)/2,2+(1-y)/2), np.where(y>0,1.5+x/2,-.5-x/2))
    coast = np.flatnonzero(cube.rails & (y<0))
    tops = np.flatnonzero(cube.rails & (abs(z)<abs(x)) & (y>0))
    back = np.flatnonzero((cube.posts | cube.corners) & (z<0))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    shore = np.where(abs(x)<abs(z),x,z)[coast]
    return dict(score=Score(), hero=Hero("voice",335,1290), front=front, u=u[front],
                lane=lane[front], tops=tops, along=(1-z[tops])/2, left=x[tops]<0,
                coast=coast, shore=shore, near=z[coast]>.75, wav=lane[coast],
                back=back, up=y[back], clock=0., wind=0., note=9., kick=9., tin=9.,
                gust=99., bend=0., pitch=.5, voice=0., low=0., count=0, storm=0, landed=False,
                memory=np.zeros((cube.n,3),np.float32))


def light(rgb, i, tone, a):
    k = np.flatnonzero(a>.008)
    ix, w = i[k], a[k].astype(np.float32)
    for ch in range(3):
        rgb[ix,ch] += tone[ch]*w


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",335,1290), clock=0., wind=0., note=9., kick=9.,
                 tin=9., gust=99., bend=0., voice=0., low=0., count=0, storm=0, landed=False)
        v["memory"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    # A quiet passage can end a full phrase before the hurricane.
    known = f.track and f.track.phrase
    chorus = known and known.kind=="chorus"
    if not chorus:
        v["landed"] = False
    fall = (not v["landed"] and (e.beat or e.kick or s.drop) and f.energy>.1) if chorus else (s.drop and not known)
    if fall:
        v["landed"] = True
        v["storm"] = s.drops
        if f.track and f.track.phrase:
            v["storm"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2)
    v["gust"] = 0. if fall or f.pad["flatten"].pressed else v["gust"]+b
    age, storm = v["gust"], v["storm"]
    surge = np.clip((10-age)/2,0,1)
    go = max(s.drive, surge)
    v["clock"] += b
    v["note"] += b
    if h.note:
        v.update(note=0., count=v["count"]+1, pitch=h.pitch)
    v["kick"] = 0. if e.kick or fall else v["kick"]+b
    v["tin"] = 0. if e.snap else v["tin"]+b
    v["voice"] += (h.level-v["voice"])*(1-np.exp(-b/.25))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    voice, low, k, sn = v["voice"], v["low"], v["kick"], v["tin"]
    t, pulse = v["clock"], np.exp(-v["note"]/.57)
    wind = f.knob["gust"]*(.19+.66*go+.58*low+.3*voice)
    v["wind"] += b*wind
    w = v["wind"]
    block = e.beats//8
    act = (s.scene+storm)%3
    tension = np.clip(1-s.togo/12,0,1)
    # A rooted hinge. The cut across the black centre reads as a bend:
    # length lost vertically reappears horizontally at the same speed.
    target = min(.46, wind*(.08+.055*np.sin(w)+.13*e.thump+.08*voice))
    target = target*(1-tension)
    v["bend"] += (target-v["bend"])*(1-np.exp(-b/.22))
    bend = v["bend"]
    if age<9:
        p = age%4 if storm==2 and age<8 else age
        hold = 1.85 if storm==2 else 3.3 if storm==1 else 4.5
        if p<hold:
            bend = min(1.,.46+2.9*p)
        else:
            a = p-hold
            bend += (1-bend)*np.exp(-a*1.04)*np.cos(a*2.4)**2
    i, u, lane = v["front"], v["u"], v["lane"]
    crown = 1-bend if bend<.5 else -bend
    # Bark segments open wider as the bass lifts the tree off the ground.
    wood = (u>=-bend)&(u<=1-bend)
    notch = np.sin(41*u+1.5*lane+.6*np.sin(w))
    sap = np.abs(u+bend-min(k*1.7,1.3))
    light(rgb,i,c["trunk"],wood*(notch>-.11-.29*low)*(.48+.29*low+.2*surge))
    light(rgb,i,c["tip"],wood*(sap<.13)*max(0.,1-k)*go)
    roots = abs(u)<.063+.05*low+.275*surge
    light(rgb,i,c["tin"],roots*(.24+.33*e.thump+.59*surge))
    # The fronds trail downwind in separate strips. A new syllable lights
    # one from stem to tip, high notes sending it further over the roof.
    flying = storm>=3 and .4<age<8
    if flying:
        crown = -1-((age-.4)*.53)%4
    d = crown-u if bend>=.5 and not flying else u-crown
    d -= 4*np.floor((d+.42)/4)
    reach = (.43+.18*voice+.18*go+.24*surge)*f.knob["fronds"]
    r = d + .16*lane*np.sin(w*2.7+3*d) + .05*np.sin(6*d-w)
    blade = (r>-.12)&(r<reach)
    rib = np.sin((19+4*(block%2))*r+lane*2.5-w*2.4)
    light(rgb,i,c["leaf"],blade*(rib<.33+.32*surge)*(.54+.34*go+.17*voice))
    light(rgb,i,c["tip"],blade*(rib<-.57)*(.36+.5*voice))
    j, q = v["tops"], v["along"]
    stream = np.sin(19*q-3*w+np.sin(5*q-w))
    light(rgb,j,c["leaf"],(v["left"] | (act==2 and go>.55))*(q<reach*(1-bend))*
          (stream<.05)*(.34+.36*go))
    # A broken black tide. Bass sets the width and the kick throws a curl
    # of foam across it. The snare skips a sheet of tin over the roof.
    j, x = v["coast"], v["shore"]
    wave = np.sin(x*(5+act)+1.16*w+v["wav"]*.66)
    water = max(low, float(f.pad["high tide"].held))
    breaking = wave>.82-.48*water-.25*surge
    weight = np.where(v["near"],.71,.13+.13*go)
    light(rgb,j,c["deep"],breaking*weight*(.49+.51*go))
    light(rgb,j,c["surf"],(wave>.96-.19*water)*weight*(.37+.62*go))
    curl = abs(abs(x)-1.22*k)<.18
    light(rgb,j,c["surf"],curl*go*max(0.,1-k)*np.where(v["near"],.84,.5))
    sweep = 1 if block%4<2 else -1
    tin = abs(u-1.5+sweep*(.77-1.8*sn)+.07*lane)
    light(rgb,i,c["tin"],(tin<.085+.044*go)*max(0.,1-sn)*(.38+.59*go))
    if go>.38:
        z = v["up"]
        foam = abs(z+1-.68*water-1.32*min(k,1.1))
        light(rgb,v["back"],c["surf"],(foam<.135+.17*surge)*go*(.38+.36*surge))
    if surge:
        # Flying spray erupts from the far end of the fallen trunk.
        spray = abs(u-2.91+abs(np.sin(age*1.38))-.09*lane)
        light(rgb,i,c["surf"],(spray<.295)*surge)
        light(rgb,i,c["tin"],(spray<.074)*surge)
    rgb *= max(s.light,surge)*(1-.91*tension)*(.98-.19*pulse)
    tip = .25+.59*v["pitch"]+.12*np.sin(w+lane*2)
    shout = abs(r-tip+.31*pulse)
    light(rgb,i,c["tip"],(shout<.085+.055*voice)*(.55+.6*pulse)*s.hero_light)
    light(rgb,i,c["tin"],(shout<.039)*max(voice,pulse)*s.hero_light)
    rgb *= min(1.,.24+3.7*f.energy)
    v["memory"] *= np.exp(-b/.095)
    np.maximum(rgb,v["memory"],out=rgb)
    v["memory"][:] = rgb
