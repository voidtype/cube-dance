"""Sheltered Life. Silver rain blows past a lemon square at the left kerb.
A little figure hops between its seat and its roof on each sung syllable.
Bass floods the gutter, the kick sends concentric rings through the puddles
and claps shake water off the awning. The bus roars past without stopping.
Its bow wave climbs the other post and curls over the roof. The return bus
comes from the other side, then two pass each other. The dancer stays dry."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Sheltered Life", "artist":"Erlend Øye", "bpm":119.98, "seconds":260}
SWATCHES = {"sodium":"#ffcc17", "shirt":"#fffecc", "bus":"#ef0825",
            "rain":"#80ccff", "asphalt":"#1456ce", "foam":"#e7fcff"}
KNOBS = {"wind":Knob(1.,.2,2.), "stride":Knob(1.,.5,1.45)}
PADS = {"bus":Pad("fire","bus"), "deluge":Pad("hold","rain")}


def setup(cube):
    g=Place(cube)
    x,y,z=cube.xyz01.T
    # Unroll the short lengths of pavement and the upright under the lamp
    # into one continuous L. Exclude them from every wet layer.
    cross=cube.rails & (abs(z-.5)>abs(x-.5))
    depth=cube.rails & ~cross
    hut=(g.near==1)&(g.arm<.83)
    seat=np.flatnonzero(hut & (cube.posts|cross))
    trim=np.flatnonzero(hut & cube.corners)
    rain=np.flatnonzero(~hut & ~cube.corners)
    pool=np.flatnonzero(~hut & cube.rails & (y<.5))
    roof=np.flatnonzero(cube.rails & (y>.5))
    wet=np.flatnonzero(~hut & (z>.4))
    outer=(np.abs(cube.xyz)>1.25).sum(axis=1)>=2
    # Measure the splash continuously from the right kerb up the post,
    # across the roof and down the shelter side.
    arch=np.where(cube.posts,np.where(x>.5,y,3-y),2-x)
    arch=np.where(cube.corners,np.round(arch),arch)
    ridge=np.flatnonzero(~hut & (z>.82) & (cube.posts | (y>.5)))
    return dict(score=Score(),hero=Hero("voice",285,890),x=x,y=y,z=z,diag=cube.diagonals,
                seat=seat,trim=trim,u=np.where(cube.posts,y,-x)[seat],outer=outer,
                rain=rain, lane=g.lane[rain].astype(np.float32), pool=pool, roof=roof,
                gutter=np.where(depth,1-z,x)[pool],awning=np.where(depth,z,x)[roof],
                ridge=ridge, arch=arch[ridge], wet=wet, cross=cross,
                depth=depth,clock=0.,fall=0.,kick=9.,clap=9.,note=9.,hop=0,
                start=0,ride=99.,trip=0,frompos=-.22,pos=-.22,target=-.22,low=0.)


def light(rgb,idx,tone,v):
    on=np.flatnonzero(v>.009)
    rgb[idx[on]]+=tone*v[on,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",285,890),clock=0.,fall=0.,kick=9.,clap=9.,note=9.,
                 start=0,ride=99.,hop=0,trip=0,low=0.,frompos=-.22,pos=-.22,target=-.22)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    x,y,z=a["x"],a["y"],a["z"]
    if s.drop:
        a.update(start=e.beats,trip=s.drops)
        if f.track and f.track.phrase:
            seq=f.track.phrases
            a["trip"]=max(s.drops,sum(q.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                                     for k,q in enumerate(seq) if q.time<=(f.track.elapsed or 0)+.2*s.span))
    a["ride"]=0. if s.drop or f.pad["bus"].pressed else a["ride"]+b
    a["clock"]+=b
    a["kick"]=0. if e.kick else a["kick"]+b
    a["clap"]=0. if e.snap else a["clap"]+b
    a["low"]+=(e.rumble-a["low"])*(1-np.exp(-b/.22))
    t,age,low=a["clock"],a["ride"],a["low"]
    wave=np.clip((10-age)/2,0,1)
    go=max(s.drive,wave,float(f.pad["deluge"].held))
    n=e.beats-a["start"]
    scene=(s.scene+a["trip"])%4
    wind=(1 if n//16%2 else -1)*f.knob["wind"]
    a["fall"]+=b*(.20+.36*go+.22*e.air)
    # Each strand of the truss gets its own rain, short glints at
    # the heads and a continuous blue tail, leaning into the wind.
    i=a["rain"]
    lane=a["lane"]
    q=(y[i]+wind*(.57*x[i]+.39*z[i])+.09*np.sin(t*.6+x[i]*3))
    p=q*(2.6,3.4,2.1,3.)[scene]+a["fall"]*(1.6+lane)+lane*7
    rain=p-np.floor(p)
    width=.11+.11*go+.01*wave+.07*f.pad["deluge"].held
    weight=(.25+.44*go+.11*e.air-.17*wave)*np.where(z[i]>.76,1.,.32)
    light(rgb,i,c["rain"],np.clip(1-rain/width,0,1)*weight)
    light(rgb,i,c["foam"],(rain<.039)*weight*(.27+.44*e.air))

    # Two drains. Their reflections reach towards one another on the bass.
    j=a["pool"]
    d=a["gutter"]-.5
    drain=abs(d-(.19 if n//8%2 else -.19))
    if scene in (1,3):
        drain=abs(abs(d)-.25)
    rim=abs(drain-.65*a["kick"])
    light(rgb,j,c["asphalt"],(drain<.055+.18*low)*(.26+.48*go+.19*low))
    light(rgb,j,c["rain"],np.clip((.086-rim)*25,0,1)*go*.74)
    j=a["roof"]
    drop=a["awning"]
    split=abs(drop-.5) if n//8%2 else abs(drop-.23)
    drip=np.clip((.105-abs(split-a["clap"]*.86))*27,0,1)
    light(rgb,j,c["rain"],drip*(.25+.49*go)*max(0.,1-a["clap"]))
    hat=max(0.,1-abs(f.audio.beat-.5)*6)*e.air
    light(rgb,j,c["foam"],(np.cos(41*drop)>.48)*hat)

    # A red body with window cutouts and a pale headlamp. It accelerates
    # past the front face, leaving red reflections under the water.
    if age<10:
        # Seen through glass, the red bus masks the rain behind it.
        i=a["wet"]
        for k in range(2 if a["trip"]>=3 else 1):
            elapsed=age-2.7*k
            if elapsed<0 or elapsed>5:
                continue
            right=(a["trip"]%2==0)^bool(k)
            along=(x[i] if right else 1-x[i])+.68*(1-z[i])
            nose=.27+.49*elapsed
            lag=nose-along
            window=(y[i]>.66)&(np.cos(35*lag)>.35)&(lag>.1)
            body=np.clip((.87-lag)*12,0,1)*np.clip(lag*17,0,1)
            rgb[i]*=(1-.85*body[:,None])
            light(rgb,i,c["bus"],body*(1-.97*window)*(.31+.50*z[i]))
            light(rgb,i,c["shirt"],body*(lag<.07)*.45)
        i=a["ridge"]
        length=a["arch"] if a["trip"]%2 else 3-a["arch"]
        crest=length-(.08+2.95*(1-np.exp(-max(0.,age-.3)/2.6)))
        spray=np.clip(1+crest/1.55,0,1)*(crest<0)
        light(rgb,i,c["asphalt"],spray*wave*.87)
        light(rgb,i,c["foam"],np.clip((.23-abs(crest))*8,0,1)*wave*.67)
        j=a["pool"]
        wake=np.clip(.27+.56*np.sin(22*a["gutter"]-4*age),0,1)
        light(rgb,j,c["bus"],wake*wave*.83)
    rgb*=s.light*(.19+.81*np.clip(s.togo/8,0,1))

    # Everything inside the shelter runs to the voice alone.
    a["note"]+=b
    if h.note:
        a["hop"]+=1
        step=(1 if a["hop"]%2 else -1)*(.21+.135*h.pitch)
        a.update(note=0.,frompos=a["pos"],target=step)
    p=min(1.,a["note"]/.54)
    a["pos"]=a["frompos"]+(a["target"]-a["frompos"])*p*(2-p)
    j=a["trim"]
    line=~a["diag"][j]
    glow=.62+.18*h.level+.20*wave
    light(rgb,j,c["sodium"],line*glow*s.hero_light)
    light(rgb,j,c["shirt"],(~line)*max(0.,1-abs(a["pos"])*7)*s.hero_light)
    i,u=a["seat"],a["u"]
    shoe=np.clip(a["pos"]*f.knob["stride"]+.034*np.sin(3*t),-.34,.34)
    light(rgb,i,c["sodium"],(a["outer"][i] | (abs(u)<.235))*glow*s.hero_light)
    dot=np.clip((.065+.038*(1-p)-abs(u-shoe))*50,0,1)
    light(rgb,i,c["shirt"],dot*(.81+.39*h.level)*s.hero_light)
    rgb*=min(1.,.18+3.5*f.energy)
