"""Hou Yi takes aim. Ten apricot suns jostle overhead, the singer picking out
one lemon heart at a time. A gap in the bow along the floor marks his hand.
Each kick bends it, a phrase sends an arrow up and a three-toed shadow
falls through the heat. On the drop eight shafts fly together. One sun
escapes behind a post, still reflected in front. The next volley splits
into two flights that cross in midair and the last one comes down as rain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shoot Me Down feat. Robert Manos", "artist": "Nu:Logic", "bpm": 173.0, "seconds": 297}
SWATCHES = {"sun": "#ff8122", "heart": "#fff788", "cinder": "#df3010",
            "flight": "#b2faff", "wing": "#4730c6"}
KNOBS = {"draw": Knob(1, .45, 1.4), "wind": Knob(1, 0, 2.5)}
PADS = {"loose": Pad("fire", "flight"), "eclipse": Pad("hold", "wing")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = np.maximum(abs(x),abs(z))
    a,b = x/side,z/side
    arc = np.where(b>=abs(a),1+a,np.where(a>=abs(b),3-b,np.where(b<=-abs(a),5-a,7+b)))*.5
    roof = np.flatnonzero(~cube.posts & (y>0))
    floor = np.flatnonzero(~cube.posts & (y<0))
    poles = np.flatnonzero(cube.posts)
    post = (x[poles]>0).astype(int)+2*(z[poles]<0)
    lane = ((abs(x[poles])>abs(z[poles]))*1.).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",265,750), roof=roof, floor=floor, poles=poles,
                sky=arc[roof], ground=arc[floor], height=cube.xyz01[poles,1], post=post,
                lane=lane, face=np.where(z>.69,1.,.12).astype(np.float32), wind=0., actno=0,
                aim=1, sung=9., phrase=9., shot=np.full(4,99.), fall=np.full(4,99.),
                kick=9., snap=9., start=0, turn=0, volley=99., hand=0., heat=0., gone=9.)


def ink(rgb,i,col,v):
    j = np.flatnonzero(v>.012)
    a = v[j].astype(np.float32)
    idx = i[j]
    for channel in range(3):
        rgb[idx,channel] += col[channel]*a


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("voice",265,750),sung=9.,phrase=9.,kick=9.,snap=9.,volley=99.,
                 start=0,turn=0,actno=0,gone=9.,heat=0.)
        w["shot"][:]=w["fall"][:]=99.
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("shot","fall","sung","phrase","kick","snap","volley","gone"):
        w[key] += dt
    if s.drop:
        w["actno"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            w["actno"] = max(s.drops,sum(p.kind=="chorus" and (not m or phrases[m-1].kind!="chorus")
                            for m,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.15*s.span))
    if s.drop or f.pad["loose"].pressed:
        w.update(volley=0.,start=e.beats)
    n = e.beats-w["start"]
    act = (s.scene+w["actno"])%3
    v = w["volley"]
    open_ = min(1.,max(0.,(10-v)/2))
    drive = max(s.drive,open_)
    w["wind"] += dt*f.knob["wind"]*(.17+.29*drive)
    w["heat"] += (e.rumble-w["heat"])*(1-np.exp(-dt/.24))
    bass = w["heat"]
    if e.kick or s.drop:
        w["kick"] = 0.
    if e.snap:
        w["snap"] = 0.
        w["turn"] += 1
    # The singer chooses between the three low front suns. Every long breath
    # releases the drawn string. The wings fan out from the impact point.
    if h.note:
        pick = int(np.clip(3*h.pitch,0,2))
        w["aim"] = pick if pick != w["aim"] else (pick+1)%3
        w["sung"] = 0.
        if w["phrase"]>3.6 and v>3:
            which = int(w["aim"]==2 or (w["aim"]==1 and n//4%2))
            w["shot"][which] = 0.
            w["fall"][which] = -.85
            w["gone"],w["phrase"] = -.85,0.
    if e.kick and drive>.4 and v>2:
        j = (n//2 if n//8%2 else n)%2
        w["shot"][[j,3-j]] = 0.
    if e.snap and drive>.4 and v>2:
        j = w["turn"]%2
        w["fall"][[j,3-j]] = 0.
    if v<.1:
        w["shot"][:] = v
        w["fall"][:] = -.8+v
    voice = max(h.level,np.exp(-w["sung"]/.48))
    weight = min(1.,.32+3*f.energy)
    build = np.clip(s.togo/8,0,1)
    t = w["wind"]

    # Bow, seen edge on. Its black grip follows the note. The low end pulls
    # the recurved tips out along the two returns, with a second string behind.
    i,u = w["floor"],w["ground"]
    w["hand"] += ((w["aim"]-1)*.18-w["hand"])*(1-np.exp(-dt/.48))
    d = abs((u-.5-w["hand"]+2)%4-2)
    r = abs(2-d) if act==2 else abs(d-1)
    draw = (.26+.5*bass+.22*e.thump)*f.knob["draw"]
    span = np.minimum(1.32,.13+.48*draw)
    bow = (d>.065)&(d<span)&((d>span-.24)|(abs(w["ground"]-.5)<.19))
    ink(rgb,i,c["cinder"],bow*(.48+.45*bass)*w["face"][i])
    ink(rgb,i,c["sun"],(abs(d-span+.045)<.042)*(.47+.52*e.thump))
    ink(rgb,i,c["wing"],(r<.045+.11*bass)*drive*.56*(d>span)*(u<2))
    kick = abs(d-1.38*w["kick"]-.07)
    ink(rgb,i,c["heart"],(kick<.085)*(d<.62)*(d>.06)*max(0.,1-w["kick"])*.91)
    if open_:
        ink(rgb,i,c["sun"],(d>.09)*(abs(d-1.45)<.19)*open_*.8)

    # Eight shafts, two per truss. The feathers trail behind the bright head.
    i,y,j = w["poles"],w["height"],w["post"]
    age = w["shot"][j]
    lane = w["lane"]
    if v<2:
        age = v-lane*(.29 if w["actno"]==2 else .09)
        if w["actno"]==2:
            y = np.where(lane>0,1-y,y)
    up = 1-y if (w["actno"]>=3 and v<2) else y
    gap = 1.29*age-up
    arrow = ((gap>0)&(gap<.39+.18*open_))*(.36+.64*(lane==0)) + (abs(gap)<.081)*.69
    ink(rgb,i,c["flight"],arrow*np.maximum(w["face"][i],.72*open_))
    # A bird is a hole torn in a falling patch of fire, with three slits
    # cut into the bottom edge. The two wings beat slightly out of time.
    a = w["fall"][j]
    lift = .095*np.sin(a*8+lane*2.3)
    shadow = y-1.05+.49*np.maximum(a,0)**1.6+lift
    wings = (a>=0)&(abs(shadow)<.29+.12*open_)
    claws = (shadow<-.06)&(shadow>-.32)&((shadow*12+lane*.45)%1<.51)
    hole = (abs(shadow)<.079)|claws
    ink(rgb,i,c["sun"],wings*(~hole)*w["face"][i]*(.66+.34*drive))
    ink(rgb,i,c["wing"],wings*hole*w["face"][i]*.065)
    # Turbulent air. Bass drives two broad thermals up the front uprights.
    level = .44+.29*np.sin(t*1.46+j*(np.pi if n//16%2 else .8))+.18*bass
    thermal = (abs(y-level)<.055+.082*bass+.11*open_)&~wings
    ink(rgb,i,c["cinder"],thermal*(.19+.64*drive)*w["face"][i])
    if open_:
        ember = (y*2.4+t+lane*.28)%1
        ink(rgb,i,c["sun"],(ember<.3)*open_*.7*~wings)
    rgb *= s.light*(.24+.76*build)

    # Ten suns. The deep corners on the far side carry the only survivor.
    i,u = w["roof"],w["sky"]
    centre = .5+.12*np.sin(t)+.061*np.sin(t*.61)
    q = (u-centre+2)%4-2
    k = np.rint(q/.4)
    dist = abs(q-.4*k)
    target = k==w["aim"]-1
    struck = target & (0<=w["gone"]<1.65)
    if v<8:
        struck = (k!=4) & (v>.5)
    size = .055+.011*bass+.017*e.crack+.042*voice*target
    halo = (dist<size)&~struck
    sun = (dist<size*.54)&~struck
    bright = np.where(w["face"][i]>.5,1.,.23)*(.6+.27*drive)*(.46+.54*build)
    eclipse = f.pad["eclipse"].held
    ink(rgb,i,c["wing"] if eclipse else c["sun"],halo*bright)
    ink(rgb,i,c["heart"],sun*bright*(.32+target*voice)*(not eclipse))
    if v<8:
        ink(rgb,i,c["heart"],(abs(q-1.6)<.17)*.94)
        ink(rgb,i,c["sun"],(abs(q)<.17)*(.64+.32*voice))
    # Snare rips the sky away in two directions, exposing the blue underside.
    split = abs(abs(q)-.1-1.67*w["snap"])
    ink(rgb,i,c["wing"],(split<.16)*drive*.79*w["face"][i])
    ink(rgb,i,c["flight"],(split<.048)*drive*.75*w["face"][i])
    rgb *= weight*s.hero_light
