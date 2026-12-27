"""Loudener keeps blowing the big cartridge fuse above the crowd. A thin wire
heats in patches with the growl. Each attack throws a white knot into it.
The drop breaks it in two and the hot torn ends whip down opposite jambs,
spraying copper back through the cabinet. The next fuse goes in across the
floor, then a pair up the sides. In the quiet only the test current runs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Loudener - Original Mix", "artist": "Audio", "bpm": 176.0, "seconds": 392}
SWATCHES = {"ceramic": "#f32208", "wire": "#ff7305", "arc": "#ffe6b4", "char": "#a40902"}
KNOBS = {"tension": Knob(1, .45, 1.7), "copper": Knob(1, .45, 1.45)}
PADS = {"blow": Pad("fire", "arc"), "bridge": Pad("hold", "wire")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T.astype(np.float32)
    flat = np.maximum(abs(x),abs(y))
    u,v = x/flat,y/flat
    # Length around the front, in half beams from the middle of the header.
    q = np.where(abs(v)>=abs(u), np.where(v>0,u,4-u),np.where(u>0,2-v,6+v)) % 8
    deep = cube.rails & (abs(z)<.79) & (abs(x)>.76)
    i = np.flatnonzero(~deep & ((z>0) | cube.posts))
    j = np.flatnonzero(deep)
    return dict(score=Score(), hero=Hero("bass",55,245), i=i, j=j, q=q[i],
                front=z[i]>0, trim=cube.corners[i], cross=cube.diagonals[i],
                glass=(flat[i]>.96), depth=z[j], side=np.sign(x[j]*y[j]),
                phase=0., heat=.0, strike=9., clap=9., kick=9., split=99.,
                slot=0, pole=1, start=0, pitch=.35, spare=0)


def bar(d, width):
    return np.clip((width-abs(d))*27+.5,0,1)


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("bass",55,245), heat=0., strike=9., clap=9., kick=9.,
                 split=99., slot=0, start=0, spare=0)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    a["phase"]+=b
    for name in ("clap","kick","strike","split"):
        a[name]+=b
    if e.kick or s.drop:
        a["kick"]=0.
    if e.snap:
        a.update(clap=0.,pole=-a["pole"])
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["strike"]>.29):
        a.update(strike=0.,pitch=h.pitch)
    a["heat"]+=(max(h.level,e.rumble)-a["heat"])*(1-np.exp(-b/.26))
    if s.drop:
        a.update(start=e.beats,spare=s.drops-1)
        if f.track and f.track.phrase:
            a["spare"]=sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                           for k,p in enumerate(f.track.phrases) if p.time<f.track.phrase.time)
    n=e.beats-a["start"]
    act=(s.scene+a["spare"])%4
    live=s.drive
    burst=min(1.,max(0.,(10-s.since)/2))
    go=max(live,burst)
    # First break from above, then below, then two vertical cartridges.
    if s.drop or f.pad["blow"].pressed or (s.togo>12 and e.beat and n%8==0 and go>.55 and s.since>6):
        a.update(split=0.,slot=((0,1,2,3,2)[a["spare"]%5]+n//8)%4 if s.drops else 0)
    if s.calm>5 and a["split"]>4:
        a["slot"]=0
    slot=a["slot"]
    twin=slot>=2
    i,j=a["i"],a["j"]
    q=a["q"]
    r=(q-(2 if twin else 4*slot)+4)%8-4
    if twin:
        r=(r+2)%4-2
        if slot==3:
            r=-r
    d=abs(r)
    age=a["split"]*f.knob["tension"]
    heat=a["heat"]
    hit=np.exp(-a["strike"]/.37)
    # A short circuit followed by a long recoil. At the far ends, the
    # lugs wait for current to drag them back to the centre.
    reach=1.36 if twin else 3.07
    recoil=reach*(1-(1-min(1.,age/2.4))**2)*min(1.,max(0.,(5.8-age)/2.1))
    if f.pad["bridge"].held:
        recoil=0.
    if twin and slot==3:
        recoil=recoil*np.where(q>4,.62,1.)
    test=.23*np.sin(a["phase"]*.82)
    knot=(a["pitch"]-.45)*.94 if go>.4 else test
    end=recoil+.035+np.sign(r)*float(knot)*np.maximum(0,1-recoil*3)
    gap=d-end
    front=a["front"]
    power=np.where(front,1.,.04+.08*go+.29*burst).astype(np.float32)
    face=np.zeros((len(i),3),np.float32)
    # Red ferrules with black grooves, a thin element inside the glass.
    size=f.knob["copper"]
    lug=d-recoil
    cap=(bar(lug-.66,.185*size)+.72*bar(lug-.403,.037))*power
    core=(gap>0)*(lug<.35)*np.where(a["glass"],1.,.33).astype(np.float32)
    current=bar(gap-.07,.068+.08*heat+.105*hit)*power
    face+=c["ceramic"]*(cap*(.63+.28*heat+.28*burst))[:,None]
    face+=c["wire"]*(core*power*(.47+.48*heat))[:,None]
    # A kick squeezes the heavy feed from the bottom centre round both
    # sides. Bass lengthens the exposed copper behind its insulation.
    k=a["kick"]
    feed=abs(4-q)
    if act%2:
        feed=abs(feed-2)
    tip=min(1.96,k*2.45)
    boot=bar(feed-tip,.32+.15*e.thump)*max(0.,1-k*.86)
    cable=bar(feed-(.53+.66*heat),(.105+.19*heat)*size)
    seam=bar(feed-(.19+.34*heat),.063)
    face+=c["char"]*((cable+.65*seam)*power*(.38+go*.82))[:,None]
    face+=c["wire"]*(boot*(.32+.78*go)*power)[:,None]
    # The snare flings the two diagonal fuse clips out across the truss.
    snap=a["clap"]
    plus=np.sign(4-q)*a["pole"]
    corner=abs(q%2-1)
    clip=bar(corner-.83*min(1.,snap*1.6),.22)*(plus>0)*(1-min(1.,snap))
    brace=a["trim"]*(a["cross"]==(plus>0))*((plus>0)|(burst>.1))
    face+=c["ceramic"]*((clip+brace*(.45+.45*e.crack))*power*(.24+.76*go))[:,None]
    z=a["depth"]
    spray=bar(z-(.87-1.95*snap)*a["side"]*a["pole"],.25)
    slag=bar(np.sin(z*7.8+a["phase"]*3*a["side"]),.315+.12*heat)
    rgb[j]+=c["wire"]*((spray*.85+slag*(.25+.45*burst))*(.1+.9*go))[:,None]
    if age<5.8:
        # Serrations in the broken wire run backwards from the hot tips.
        teeth=bar(np.sin(10*gap+3*age),.62)*(gap<-.14)*(gap>-.98)
        face+=c["wire"]*(teeth*.86*power)[:,None]
    hold=.24+.76*np.clip(s.togo/8,0,1)
    face*=s.light*hold*(.78+.32*burst)*(1-.19*hit)
    rgb[j]*=s.light*hold
    face+=c["arc"]*(current*(.34+.68*hit+.39*burst)*s.hero_light*(.42+.58*hold))[:,None]
    rgb[i]=face
    rgb*=min(1.,.16+3*f.energy)
