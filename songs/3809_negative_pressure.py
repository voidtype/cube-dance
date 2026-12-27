"""Breathe, seen from inside a gas mask. The two eyepieces steam from
below. In the sulphur outside, something gets closer with each inhalation.
Every cut of the riff changes the setting of the slotted valve. The kick
sucks it shut and the snare yanks the straps. At the drop a second pair of
lenses presses against ours. Then it tilts, blinks, and starts breathing
out of time with us. The last visitor has one eye right over the other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Breathe", "artist": "The Prodigy", "bpm": 130.07, "seconds": 335}
SWATCHES = {"gas": "#acff00", "sulphur": "#ffa600", "glass": "#e3ffbc", "mist": "#91a9aa", "moss": "#719000"}
KNOBS = {"breath": Knob(1,.4,1.75), "focus": Knob(1,.72,1.28)}
PADS = {"visitor": Pad("fire","gas"), "seal": Pad("hold","mist")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Two cameras facing out, each with its own scratched glass. Only
    # the closest three chords and the front of the lacing see through.
    i = np.flatnonzero((z>.96)&(y>-.97))
    u,v = abs(x[i]),y[i]
    side = np.sign(x[i])
    scratch = (np.sin(43*u+11*v)>.88) & (np.sin(12*v-3*u)>.1)
    scratch |= abs(u+.16*v-1.21)<.018
    fog = (.14*np.sin(8.5*u-3*v)+.057*np.sin(28*u+5*v)+.08*cube.rng.standard_normal(len(i))).astype(np.float32)
    j = np.flatnonzero((y<-.96)&(z>.96))
    bands = np.flatnonzero(cube.rails & (abs(x)>.99) & (abs(z)<1.01))
    return dict(score=Score(),hero=Hero("lead",336,1040), lens=i,u=u,y=v,side=side,outer=z[i]>1.2,
                scratches=scratch,fog=fog,cross=cube.diagonals[i], valve=j, flat=x[j], rim=y[j]<-1.17,
                buckle=cube.diagonals[j], bands=bands,strap=1-z[bands],upper=y[bands]>0,
                left=x[bands]<0, back=np.flatnonzero(cube.posts & (z<0)), height=y,
                t=0.,breath=0.,pitch=.5,note=9.,valve_no=0,kick=9.,snap=9.,yank=1,
                test=0,start=0,contact=99.,bass=0.,shift=0.,air=0.,close=0.)


def ink(rgb,i,colour,value):
    j = np.flatnonzero(value>.008)
    rgb[i[j]] += colour*value[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",336,1040),t=0.,breath=0.,note=9.,kick=9.,snap=9.,
                  test=0,start=0,contact=99.,bass=0.,shift=0.,air=0.,close=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    st["contact"] += dt
    if s.drop or f.pad["visitor"].pressed:
        st.update(test=max(1,s.drops),start=e.beats,contact=0.,breath=0.)
        if s.drop and f.track and f.track.phrase:
            st["test"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    n = max(0,e.beats-st["start"])
    age,t = st["contact"],st["t"]
    impact = max(0.,min(1.,(10-age)/2))
    go = max(impact,s.drive)
    look = (st["test"]-1+s.scene)%4
    swap = n//8%2
    tilt = n//16%2
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["yank"] *= -1
    k,snap = st["kick"],st["snap"]
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.145 and st["note"]>.21):
        st.update(note=0.,pitch=h.pitch,valve_no=(st["valve_no"]+1+int(h.pitch*3))%5)
    cut = max(h.level*.71,np.exp(-st["note"]/.39))
    st["bass"] += (min(1.,max(e.rumble,f.audio.bass))-st["bass"])*(1-np.exp(-dt/.15))
    low = st["bass"]
    # Each breath has a long draw and a sharp release. In a break the
    # stranger recedes. Pressure gathers again as the glass clears.
    st["breath"] += dt*(.083+.09*go+.066*e.lift+.065*tilt*go)*f.knob["breath"]
    wave = np.cos(6.283*st["breath"])
    st["air"] += ((.5+.5*wave)-st["air"])*(1-np.exp(-dt/(.17 if wave<0 else .48)))
    air = st["air"]
    if f.pad["seal"].held:
        air = 0.
    near = max(impact,s.storm if st["test"] else 0.)
    goal = max(near, min(.73,.08+.054*(int(st["breath"])%12)+.33*e.lift)*(.48+.52*go))
    st["close"] += (goal-st["close"])*(1-np.exp(-dt/(.055 if impact else 1.7)))
    close = st["close"]
    st["shift"] += ((st["pitch"]-.5)-st["shift"])*(1-np.exp(-dt/.14))
    # Front view. The rubber bridge stays black. The rims flex under
    # suction and the witness on the other side looks from lens to lens.
    i,u,y,side = st["lens"],st["u"],st["y"],st["side"]
    roll = side*(.11*np.sin(t*.62)+.16*e.crack*st["yank"])*(.4+.6*go)
    height = .46+roll+.28*air-.27*low
    dx,dy = u-.78,(y-height)*.74
    radius = .57+.14*low-.09*e.thump
    d = np.sqrt(dx*dx+dy*dy)
    gap = radius-d
    ring = np.clip(1.42-abs(gap)*17,0,1)
    inside = (gap>.07) & (u>.115)
    damp = np.clip((height+.62-1.62*air-y+st["fog"])*9,0,1)
    thread = st["outer"] | st["scratches"]
    ink(rgb,i,c["mist"],inside*damp*thread*(.65+.27*e.voice))
    ink(rgb,i,c["moss"],inside*(1-damp)*(.18+.33*air)*(.42+.58*go)*(~st["cross"])*~st["outer"])
    ink(rgb,i,c["sulphur"],ring*(.47+.34*go+.14*e.thump)*(1-.77*near))
    ink(rgb,i,c["glass"],st["scratches"]*inside*(.27+.63*cut))
    # Two intruding eyepieces. One rolls in its socket, the next pair
    # shear vertically, then blink in turn and finally close to slits.
    drift = (.23+.18*near)*np.sin(t*1.53)*go
    a = u-(.94+.27*st["shift"]*side+.14*side*np.sin(t*.7))
    b = y-(.47+.2*air+drift*(side if tilt else 1.))
    if look==1:
        b += side*.37*np.sin(1.47*age)*near
    if look==2:
        a += .24*near*side*np.cos(t*2.1)
        b *= 1+near*(side==st["yank"])*1.6*e.crack
    if look==3:
        b += .47*near*side
        a *= 1+.58*near*low
    visitor = np.sqrt(a*a+.53*b*b)-(.14+.43*close+.13*low)*f.knob["focus"]
    visible = (u>.09)*(st["outer"] | inside | (near>.6))
    lens = np.clip((.092+.087*close-abs(visitor))*18,0,1)*visible
    pupil = visible & (visitor<-.13)
    brightness = max(impact,.24+.7*air+.25*cut)
    rgb[i[pupil]] *= .045
    ink(rgb,i,c["gas"],lens*brightness*(.26+.94*close))
    glint = pupil & (abs(b-.39*side*st["shift"])<.058+.14*cut+.055*impact)
    ink(rgb,i,c["glass"],glint*brightness*(.57+.45*cut))
    # Black bridge and a wiper. The crack drags a blade over the
    # selected eyepiece, wiping a clean crescent out of the condensation.
    bridge = (u<.195+.17*low) & (y>.93)
    rgb[i[bridge]] *= .035
    wipe = y+.43*side*u-1.44+2.6*min(1.,snap*1.38)
    blade = (side==st["yank"]) & (gap>-.1) & (abs(wipe)<.31)
    rgb[i[blade]] *= min(1.,snap)
    ink(rgb,i,c["mist"],blade*(abs(wipe)<.102)*max(0.,1-snap)*go)
    if near>.36:
        # The second set of lenses has two white reflections straddling
        # a horizontal slit, cut deep into the sulphur-green glass.
        slit = abs(y-.31-drift-.23*side*st["shift"])
        glass = (slit<.39) & (u>.96) & st["outer"]
        rgb[i[glass]] *= 1-.92*near
        ink(rgb,i,c["glass"],glass*(slit>.19)*near*(.6+.48*cut))
    # A slotted voice valve in the rubber muzzle. A different slot is
    # punched wide on every riff attack. Kick squeezes both end stops in.
    j,x = st["valve"],st["flat"]
    pos = x*2.55+.21*st["shift"]
    gaps = abs(pos-np.rint(pos))
    selected = abs(pos-(st["valve_no"]-2)*(-1 if swap else 1))<.48
    intake = (abs(x)<1.) & (gaps<.135+.16*low)
    ink(rgb,j,c["moss"],intake*(.35+.45*go))
    ink(rgb,j,c["glass"],selected*(.38+.72*cut))
    stop = abs(abs(x)-(1.15-.96*min(1.,k*1.75)))<.18+.14*low
    ink(rgb,j,c["sulphur"],stop*max(0.,1-k)*(.62+.61*go))
    ink(rgb,j,c["gas"],st["buckle"]*(.075+.78*e.thump)*(.5+.5*go))
    # Each crack pulls an opposed pair of straps towards the back clasp.
    j,u = st["bands"],st["strap"]
    pair = (st["left"] ^ st["upper"]) == (st["yank"]>0)
    buckle = abs(u-.14-2.45*min(.72,snap))<.28
    belt = abs(u-1.-.58*np.sin(t*2.4))<.3+.21*low
    ink(rgb,j,c["mist"],pair*buckle*max(0.,1.18-snap)*(.37+.58*go))
    ink(rgb,j,c["gas"],~pair*belt*(.14+.46*go+.24*impact))
    if near>.3:
        j = st["back"]
        catch = abs(st["height"][j]-.61*st["yank"]*e.crack)<.13+.26*impact
        ink(rgb,j,c["sulphur"],catch*near*.56)
    build = min(1.,max(.16,s.togo/8)) if s.since>14 else 1.
    rgb *= s.light*build*(.26+.74*min(1.,3*f.energy))*(.76+.28*impact)
