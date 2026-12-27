"""An empty rocker creaks in violet moonlight. Each syllable turns a green
face that sits a fraction out of step with the moving slats. When the chair
stops, the shadow stands up, shakes out a pleated skirt and takes a step
on each kick. Next time her mirror dances backwards. Finally they waltz
together, trailing the hem round the walls while the chair stays still."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Spooky - Quinten 909 Radio Mix", "artist": "Dusty Springfield/Quinten 909", "bpm": 123.0, "seconds": 161}
SWATCHES = {"ash": "#b29ac8", "moon": "#7624ee", "shade": "#00cd83", "lace": "#bcffce"}
KNOBS = {"rock": Knob(1, .1, 1.45), "skirt": Knob(1, .45, 1.65)}
PADS = {"stand": Pad("fire","shade"), "mirror": Pad("toggle","lace")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = np.abs(x) > np.abs(z)
    u = np.where(side,z,x)
    # Continuous distance round the floor from the middle of the front.
    floor = np.where(side,np.sign(x)*(2-z),np.where(z>0,x,4-x))
    return dict(score=Score(), hero=Hero("voice",310,910), x=x,y=y,z=z,u=u,
                side=side, floor=floor, diagonal=cube.diagonals,
                base=np.flatnonzero(cube.rails & (y<0)), roof=np.flatnonzero(cube.rails & (y>0)),
                posts=np.flatnonzero(cube.posts), trim=np.flatnonzero(cube.corners),
                phase=0., rock=0., step=0, turn=0, kick=9., creak=9., note=9., pitch=.45,
                stand=99., start=0, dance=0., act=0, low=0.)


def paint(rgb,i,c,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += c*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,910), phase=0., rock=0., step=0, turn=0,
                 kick=9., creak=9., note=9., stand=99., start=0, dance=0., act=0, low=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["stand"].pressed:
        v.update(stand=0., start=e.beats, step=0, act=v["act"]%3+1, dance=1.)
    age=v["stand"]
    v["stand"]+=b
    n=e.beats-v["start"]
    if e.kick or s.drop:
        v["step"]+=1
        v["kick"]=0.
    else:
        v["kick"]+=b
    v["creak"]=0. if e.snap else v["creak"]+b
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.38):
        v.update(note=0.,turn=v["turn"]+1,pitch=h.pitch)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.16))
    low=v["low"]
    active=age<12 or (age<96 and s.storm>.55 and s.drive>.4)
    v["dance"]+=(active-v["dance"])*(1-np.exp(-b/1.7))
    dance=v["dance"]
    go=max(s.drive,dance)
    mirror=f.pad["mirror"].active or v["act"]==2 or (n//16%2 and dance>.4)
    # Let the music push the rocker. A long pause in the voice arrests it.
    v["phase"]+=b*(.78+.79*go)*min(1.,.17+2*h.shine+.62*go)
    v["rock"]+=(np.sin(v["phase"])*(1-dance)-v["rock"])*(1-np.exp(-b/.21))
    rock=v["rock"]*f.knob["rock"]
    k=v["kick"]
    kick=max(0.,1-k/.78)
    snap=max(0.,1-v["creak"]/.78)
    call=max(h.level,np.exp(-v["note"]/.45))
    lead=1 if (v["turn"]+n//8)%2 else -1
    foot=1 if v["step"]%2 else -1
    stand=min(1.,age/1.6)
    spin=v["act"]==3 or s.scene%3==1
    # The two curved runners touch on the bottom strip, curling up at both ends.
    i=v["base"]
    z,x=v["z"][i],v["x"][i]
    d=z-.39*rock
    arc=(np.abs(d)<.66)&v["side"][i]&((v["y"][i]<-.91)==(np.abs(d)<.4))
    paint(rgb,i,c["ash"],arc*(.31+.22*go)*(1-.47*dance))
    contact=v["side"][i] & (abs(d)<.12+.19*low)
    paint(rgb,i,c["moon"],contact*(.5+.5*low))
    # A heel stamp forks down the runners. The skirt sweeps through the front.
    heel=abs(abs(v["u"][i])-.84*min(1.,k*1.44))
    paint(rgb,i,c["moon"],(heel<.22)*kick*(.4+.8*go)*(z>-.58))
    centre=foot*(.68-.52*kick) if not spin else 1.36*np.sin(age*1.57)
    cloth=abs(v["floor"][i]-centre)
    if mirror:
        cloth=np.minimum(cloth,abs(v["floor"][i]+centre))
    hem=(.29+.34*low+.16*kick)*f.knob["skirt"]
    paint(rgb,i,c["shade"],(cloth<hem)*(.52+.47*kick)*dance)
    paint(rgb,i,c["lace"],(abs(cloth-hem)<.073)*dance*.9)
    # Alternating creaks travel in from each upper corner to the crown.
    i=v["roof"]
    u,z=v["u"][i],v["z"][i]
    gap=abs(u-.29*rock)
    crown=(~v["side"][i]) & (z>0) & (gap<.60)
    paint(rgb,i,c["moon"],crown*(.33+.35*go)*(gap>.22))
    creak=abs(abs(u)-.8*snap)<.19
    paint(rgb,i,c["ash"],creak*(z>-.1)*snap*(.27+.46*go))
    glint=(abs(u*lead-.48+.32*h.pitch)<.16)&(z>0)
    paint(rgb,i,c["lace"],glint*call*.84)
    # Back slats move as one. The figure lags them, then unfolds from the seat.
    i=v["posts"]
    y,x,z=v["y"][i],np.sign(v["x"][i]),v["z"][i]
    front=z>0
    slat=abs((y-.27*rock+.075*x*rock)*2.27)
    wood=(abs(slat-np.rint(slat))<.14+.06*low)&(y>-.64+.16*rock)
    paint(rgb,i,c["moon"],wood*front*.87*(.6+.4*go)*(1-.92*dance))
    lift=dance*stand
    pair=np.where(x==foot,1.,.48+.38*mirror)
    sway=np.sin(age*(1.57 if spin else .79))*dance
    waist=-.47+.49*lift+.10*x*sway+.15*kick*lift+.15*rock
    trail=np.where(front,1.,dance*(.19+.24*spin)*(x==-foot))
    depth=(waist-y)/(.26+lift*(.33+.21*low))
    skirt=(depth>.06)&(depth<1.)&(abs((depth*3+.2*x*sway)%1-.5)<.37)
    paint(rgb,i,c["shade"],skirt*pair*trail*(.24+.7*dance))
    paint(rgb,i,c["lace"],(abs(depth-.97)<.085)*pair*trail*dance)
    # A gesture for each clap. One arm rises, the other sweeps back down.
    arm=waist+.19+.38*snap*np.where(x==lead,1.,-.56)
    paint(rgb,i,c["shade"],(abs(y-arm)<.09+.09*snap)*trail*(.3+.64*snap)*dance)
    j=v["trim"]
    bright=(v["z"][j]>0)&(v["y"][j]*foot*v["x"][j]<0)
    paint(rgb,j,c["moon"],v["diagonal"][j]*bright*(.26+.61*low)*go*max(dance,.8*snap))
    paint(rgb,j,c["shade"],(~v["diagonal"][j])*(~bright)*(v["z"][j]>0)*dance*(.4+.46*kick))
    rgb*=s.light*(.25+.75*np.clip(s.togo/8,0,1))*(1-.26*call)
    # Face with a black gap under the chin. The sax bends the profile upwards.
    face=.02+.47*lift+.23*v["pitch"]+.12*rock+.09*x*sway
    lit=np.where(x==lead,1.,.18+.54*lift)*front*s.hero_light
    gap=abs(y-face)
    paint(rgb,i,c["shade"],(gap<.19+.06*call)*lit*.76)
    paint(rgb,i,c["lace"],(gap<.04+.048*call)*lit*(.42+.56*call))
    rgb*=min(1.,.16+3.4*f.energy)
