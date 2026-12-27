"""Oh Dear. A machine tries to switch itself off. High notes ratchet an
ivory finger past two safety guards towards a vermilion stop. Each snare
tests the brakes, each kick advances the belts. Press it and the four red
crosses lock, the brakes bite and the belts run backwards. Next the floor
switch takes over. On the last press opposing brakes tear the belts apart."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Oh Dear", "artist": "Phace/Subtension", "bpm": 172.0, "seconds": 228}
SWATCHES = {"stop": "#ff0900", "oxide": "#ab0010", "guard": "#ffba00", "ivory": "#fff5c6"}
KNOBS = {"gearing": Knob(1.,.45,1.75), "brakes": Knob(1.,.6,1.45)}
PADS = {"press": Pad("fire","stop"), "reverse": Pad("toggle","guard")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rails = cube.rails & (abs(x)<abs(z))
    face = np.flatnonzero(rails&(z>0))
    shaft = np.flatnonzero(cube.posts)
    deep = np.flatnonzero(cube.rails&~rails)
    corner = np.flatnonzero(cube.corners)
    sign = np.sign(x)
    return dict(score=Score(), hero=Hero("lead",490,1260),
                face=face,x=x[face],top=y[face]>0,outer=abs(y[face])>.91,
                shaft=shaft,y=y[shaft],lane=a.lane[shaft].astype(np.float32),
                side=sign[shaft],front=z[shaft]>0,deep=deep,z=z[deep],upper=y[deep]>0,
                motor=sign[deep],corner=corner, cross=cube.diagonals[corner],
                diagonal=(x*y>0)[corner],near=z[corner]>0,
                age=99., kick=9., snap=9., note=9., pitch=.5, taps=0, press=0,
                first=0, feed=0., travel=0., side_hit=1, sub=0., clock=0., index=0.,
                finger=.66, target=.66, hand=1)


def cut(d,w):
    return np.clip((w-np.abs(d))*48+.5,0.,1.)


def paint(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    bright = amount[j].astype(np.float32,copy=False)
    idx = i[j]
    for k in range(3):
        rgb[idx,k] += tone[k]*bright


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",490,1260), age=99.,kick=9.,snap=9.,note=9.,pitch=.5,
                 taps=0,press=0,first=0,feed=0.,travel=0.,side_hit=1,sub=0.,
                 clock=0.,index=0.,finger=.66,target=.66,hand=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop or f.pad["press"].pressed:
        v.update(press=v["press"]+1,age=0.,first=e.beats,feed=0.,travel=0.,index=0.,taps=0,
                 finger=0.,target=.66,side_hit=1)
        # Keep the appropriate mechanism if the DJ cues into a later chorus.
        if s.drop and f.track and getattr(f.track,"phrases",None):
            entries = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                          for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
            # The beat detector can lead the phrase marker by a few frames.
            upcoming = f.track.next_phrase
            if (upcoming and upcoming.kind=="chorus" and f.track.next_phrase_in is not None
                    and f.track.next_phrase_in<.35*s.span
                    and (not f.track.phrase or f.track.phrase.kind!="chorus")):
                entries += 1
            v["press"] = max(v["press"],entries)
    age,number = v["age"],v["press"]
    n = e.beats-v["first"]
    act = (n//32+number)%4
    back = n//8%2
    mirror = n//16%2
    surge = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,surge)
    engaged = max(surge,s.storm if number else 0.)
    warning = max(0.,min(1.,1-s.togo/24))
    last = number>=3
    inverted = number==2
    if e.snap:
        v["side_hit"] *= -1
    v["sub"] += (e.rumble-v["sub"])*(1-np.exp(-b/.094))
    low = v["sub"]
    # A positive escapement. Each kick moves a belt by a fraction of
    # a tooth. The locking bar travels across it in the opposite direction.
    if e.kick:
        v["feed"] += .54+.18*low
    v["index"] += (v["feed"]-v["index"])*(1-np.exp(-b/.11))
    reverse = -1 if bool(number%2)^f.pad["reverse"].active else 1
    v["travel"] += b*reverse*f.knob["gearing"]*(.08+.37*go+.38*low*go)
    travel = v["travel"]+reverse*v["index"]
    kick,snap = v["kick"],v["snap"]
    pulse = np.exp(-kick/.37)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["note"]>.27):
        v.update(taps=v["taps"]+1,pitch=h.pitch,note=0.)
        if v["taps"]%4==1:
            v["hand"] *= -1
        v["target"] = .72-.127*(v["taps"]%4)-.13*h.pitch
    hit = np.exp(-v["note"]/.34)
    v["finger"] += (v["target"]-v["finger"])*(1-np.exp(-b/.058))
    # Hazard bands on two independent drive belts. A snare closes a
    # solid red shoe from both ends, leaving a black slot around it.
    i,y,side = v["shaft"],v["y"],v["side"]
    front = v["front"]
    u = y*side if mirror else y
    if act==2:
        u = abs(y)*1.3-.5
    elif act==3:
        u = y+.19*side*np.sin(travel*2.4)
    slot = u*(1.55+.47*back)+v["lane"]*.30+travel
    belt = cut(slot-np.rint(slot),.093+.073*low+.035*pulse)
    weight = np.where(front,1.,.36*go*(side==v["side_hit"])*engaged).astype(np.float32)
    level = weight*(.53+.37*go)
    close = 1.05-min(1.,snap*1.6)
    move = abs(y)-close
    if age<8:
        stroke = 1-2*(age/2%1)
        move = abs(y)-abs(stroke) if last else y+stroke if inverted else y-stroke
    elif act==1:
        move = y-side*close
    pressure = f.knob["brakes"]*(.115+.106*low+.144*surge)
    force = max(surge,min(1.,max(0.,1.3-snap)))
    jaw = cut(move,pressure)*force
    free = belt*(1-cut(move,pressure+.115)*force)
    paint(rgb,i,c["guard"],free*level*(1-.82*engaged))
    paint(rgb,i,c["stop"],free*level*engaged)
    paint(rgb,i,c["stop"],jaw*weight*(.68+.37*go))
    paint(rgb,i,c["ivory"],jaw*cut(move,.04)*weight*.76)
    if last:
        tear = cut(abs(y)-.78*np.sin(2.4*travel),.19)
        paint(rgb,i,c["guard"],tear*front*engaged*.68)
    # Kick punches four plungers into the cube. The bass pushes the
    # heads back out. Sharp hats catch the little gaps in their teeth.
    i,z = v["deep"],v["z"]
    d = 1-z-min(2.3,2.8*kick)
    kickbar = cut(d,.21+.12*pulse)*max(0.,min(1.,1.4-kick))
    pair = v["upper"]==(v["motor"]>0)
    hot = np.where(pair==bool(back),1.,.43).astype(np.float32)
    paint(rgb,i,c["guard"],kickbar*hot*go)
    seal = cut(z-.96+low*1.42,.12+.11*low)
    paint(rgb,i,c["stop"],seal*go*hot*(.54+.43*low))
    hatches = cut(3*z-np.rint(3*z),.092)
    paint(rgb,i,c["ivory"],hatches*hot*min(.46,e.air)*go*pair)
    # Four illuminated X locks. A snapped catch trades diagonals.
    i = v["corner"]
    chosen = v["diagonal"]==(v["side_hit"]>0)
    active = v["near"]|(chosen&(surge>.25))
    paint(rgb,i,c["stop"],v["cross"]*active*(.068+.41*chosen+.31*chosen*go+.75*surge))
    paint(rgb,i,c["oxide"],(~v["cross"])*chosen*active*(.18+.49*low))
    if age<8:
        paint(rgb,i,c["guard"],(~v["cross"])*~chosen*v["near"]*.57)
    # One rail measures the sub. The other carries the switch.
    # The amber guard brackets slide apart on approach to the chorus.
    i,x = v["face"],v["x"]
    switch = v["top"]!=inverted
    if last and age<16:
        switch = np.ones_like(switch)
    reach = abs(x)
    meter = cut(reach-.72+.52*low,.076+.079*low)
    paint(rgb,i,c["stop"],~switch*meter*(.61+.38*go))
    teeth = cut(4*x-np.rint(4*x),.153)
    paint(rgb,i,c["guard"],~switch*teeth*(reach<.22+.58*low)*(.31+.32*pulse))
    cap = .17+.036*low+.15*surge
    button = cut(x,cap)*switch
    guard = cut(reach-cap-.125-.18*warning,.052+.027*pulse)*switch
    paint(rgb,i,c["guard"],guard*(.7+.23*hit))
    paint(rgb,i,c["stop"],button*(.78+.22*h.level))
    paint(rgb,i,c["ivory"],button*v["outer"]*(.09+.14*surge))
    rgb *= s.light*(1-.78*max(0.,1-s.togo/8))
    # The finger changes side every four squeals. It recoils after the
    # press. Then the same bright head stamps the moving fault on the belts.
    hand = x*v["hand"]
    if last and age<16:
        hand = np.where(v["top"],hand,-hand)
    position = v["finger"]*(1-.69*warning)*min(1.,age/1.25)
    if engaged>.62 and age>1.25:
        position = .24+.44*v["pitch"]
    gap = hand-position
    tip = cut(gap,.107+.065*hit)*switch
    knuckle = cut(gap-.23,.069)*switch
    paint(rgb,i,c["ivory"],(tip+.52*knuckle)*(.43+.55*hit+.22*h.level)*s.hero_light)
    if number and (hit>.04 or h.on):
        where = (2*v["pitch"]-1)*.68
        mark = cut(y-side*where,.19)*front*(side==v["hand"])
        paint(rgb,v["shaft"],c["ivory"],mark*max(hit,h.level*.65)*s.hero_light)
    np.minimum(rgb,.88,out=rgb)
    rgb *= .14+.86*min(1.,3*f.energy)
