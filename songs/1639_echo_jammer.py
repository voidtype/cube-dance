"""LRAD at breakneck speed. The bat's calls expand in cold rings out of one
upper corner. Each horn note flips open the two lemon wings of the tiger
moth crossing the front. Its shadow swallows the incoming ping. When the
sub returns the moth fires back, driving serrated violet echoes up both
posts. On the second attack a decoy peels away in the opposite direction.
The break leaves only soft wingbeats and searching arcs of sound.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Knife Party - LRAD (The Prototypes Bootleg Remix)", "artist": "", "bpm": 174.0, "seconds": 222}
SWATCHES = {"sonar":"#83d7ff", "wing":"#ffb300", "eye":"#fff8af", "jam":"#a921ff", "tip":"#fa64ff"}
KNOBS = {"wingspan": Knob(1,.55,1.65), "echo speed": Knob(1,.45,1.7)}
PADS = {"jam": Pad("fire","jam"), "decoy": Pad("toggle","wing")}


def setup(cube):
    p = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero(z>.75)
    X,Y = x[front],y[front]
    # Unroll the front from the middle of the floor, going up the right post.
    rail = np.where(abs(X)>abs(Y), np.sign(X)*(2+Y), np.where(Y<0,X,4-X))
    bat = [np.hypot(X-side*.96,Y-.96) for side in (-1,1)]
    tunnel = np.flatnonzero(cube.rails & (abs(x) > abs(z)))
    return dict(hero=Hero("lead",275,985), score=Score(), front=front,
                rail=rail, bat=bat, grain=p.grain[front], tunnel=tunnel, z=z[tunnel],
                y=y[tunnel],  ceiling=np.flatnonzero(cube.rails & (z<-.8) & (y>0)),
                t=0., ping=0., moth=0., impulse=0., note=9., pitch=.5, wing=0.,
                kick=9., slap=9., side=1, thin=0., low=0., attack=999., count=0,
                fake=99., anchor=0., start=0, window=np.hanning(192))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,985), ping=0., impulse=0., wing=0., note=9.,
                 kick=9., slap=9., thin=0., low=0., attack=999., count=0, fake=99.,start=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e=s.ear
    bpm=f.audio.bpm or 174
    b=f.dt*(bpm*2 if bpm<110 else bpm)/60
    v["t"]+=b
    v["attack"]+=b
    v["fake"]+=b
    # No phrase marks on the bootleg. The roll has mid bass but loses its
    # sub for several beats. Listen below it for the first heavy hit back.
    w=f.audio.wave
    sub=e.rumble*.3
    if w is not None and len(w)==192:
        bins=np.fft.rfft(w.mean(axis=1)*v["window"])
        sub=float(np.linalg.norm(bins[1:4]))/96
    v["low"]+=(sub-v["low"])*(1-np.exp(-b/.55))
    hit=v["thin"]>3.6 and v["low"]>.185 and sub>.235 and f.energy>.12
    if v["low"]<.067:
        v["thin"]+=b
    elif v["low"]>.21:
        v["thin"]=0.
    if (hit or s.drop) and v["attack"]>65:
        v.update(attack=0.,count=v["count"]+1,anchor=v["moth"],start=e.beats,thin=0.)
    if f.pad["jam"].pressed:
        v.update(fake=0.,anchor=v["moth"])
    age=min(v["attack"],v["fake"])
    blast=np.clip((12-age)/3,0,1)
    power=min(1.,v["low"]*4.8)
    go=max(blast,s.drive*(.45+.55*power))
    jam=max(blast, min(1.,max(0.,(v["low"]-.14)*8))*s.drive)
    n=e.beats-v["start"]
    act=(n//32+v["count"])%3
    double=f.pad["decoy"].active or v["count"]>=2 and (age<16 or (jam>.55 and n//16%2))
    v["kick"]=0. if e.kick else v["kick"]+b
    v["slap"]=0. if e.snap else v["slap"]+b
    if e.snap:
        v["side"]*=-1
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.23):
        v.update(note=0.,pitch=h.pitch,impulse=.22+.22*h.pitch)
    voice=max(np.exp(-v["note"]/.38),h.level*.72)
    v["wing"]+=(voice-v["wing"])*(1-np.exp(-b/.12))
    jump=v["impulse"]*(1-np.exp(-b/.19))
    v["impulse"]-=jump
    direction=-1 if (n//16%2==1) ^ f.reverse else 1
    if not f.freeze:
        v["moth"]=(v["moth"]+direction*(b*(.069+.16*go+.09*jam)+jump))%8
        v["ping"]+=b*f.knob["echo speed"]*(.25+.36*go+.2*e.thump)
    # The four sound paths. Kick sends solid fronts towards the crowd,
    # snare cracks the upper ones backwards. Sub opens the space between.
    i=v["tunnel"]
    z,y=v["z"],v["y"]
    k=v["kick"]
    snap=v["slap"]
    d=z+1-2.42*k
    pulse=(abs(d)<.29+.13*power)*(.29+.51*(y<0))*go
    recoil=(abs(z-1+2.75*snap)<.42)*(y>0)*go
    spread=abs(abs(z)-(.13+.54*power))
    bars=(spread<.07+.085*power)*(.33+.45*power)*go
    rgb[i]+=c["jam"]*bars[:,None]+c["wing"]*pulse[:,None]+c["sonar"]*recoil[:,None]
    if snap<.9:
        rgb[v["ceiling"]]+=c["jam"]*(1-snap)*go*.75

    i,u=v["front"],v["rail"]
    face=np.zeros((len(i),3),np.float32)
    dist=v["bat"][n//8%2]
    gap=abs((u-v["moth"]+4)%8-4)
    if double:
        gap=np.minimum(gap,abs((u+v["moth"])%8-4))
    # Rings compress in the roll and fracture against the moth's shadow.
    pitch=.97-.22*min(1.,v["thin"]/5)-.13*(act==2)
    phase=(dist-v["ping"])/pitch
    arc=abs(phase-np.rint(phase))
    ring=np.clip((.11+.065*go+.04*e.crack-arc)*23,0,1)
    broken=(v["grain"]>.42)*.75
    attack=abs((u-v["anchor"]+4)%8-4)
    origin=attack if age<3 else gap
    back=(origin-1.38*age if age<3 else origin-v["ping"]*1.65)
    if act==2 and age>=3:
        back=dist+v["ping"]*1.5
    ret=abs(back-np.rint(back))
    teeth=(v["grain"]>.23)*(ret<.17+.065*power)
    edge=(ret<.078)
    crossed=np.clip((age*2.2+.7-attack)*4,0,1) if age<3 else 1.
    cut=np.clip((gap-.44)*5,0,1)
    face+=c["sonar"]*(ring*cut*(.42+.16*go)*(1-jam+jam*broken))[:,None]
    face+=c["jam"]*(teeth*jam*crossed*cut*1.12)[:,None]
    face+=c["tip"]*(edge*jam*crossed*cut*(.19+.32*blast))[:,None]
    # A missed strike from alternating sides, scissoring along the front.
    if snap<1:
        miss=abs((u*v["side"]-4+3.7*snap+4)%8-4)
        face+=c["sonar"]*((miss<.49)*(.64-.43*snap)*go)[:,None]
    # Each kick throws the lower pair of yellow eyes up the posts.
    if k<1:
        lift=abs(abs(u)-.84-1.98*k)
        face+=c["wing"]*((lift<.32)*(.74-.52*k)*go)[:,None]
    dim=1-.48*min(1.,v["thin"]/3)*(1-blast)
    rgb*=dim*s.light
    face*=dim*s.light
    # Two striped wings with a clean black outline. Open instantly on
    # a new call, then fold slowly over the warm body.
    span=f.knob["wingspan"]*(.44+.34*v["wing"]+.25*voice+.18*blast)
    g=gap/span
    wing=(g<1)&((g<.58)|(g>.70))
    eye=(g<.16)|((g>.79)&(g<.91))
    face*=np.clip((g-1.08)*11,0,1)[:,None]
    face+=((wing*(.50+.33*voice))[:,None]*c["wing"]+eye[:,None]*c["eye"]*(.45+.43*voice))*s.hero_light
    rgb[i]+=face
    rgb*=min(1.,.14+3*f.energy)
