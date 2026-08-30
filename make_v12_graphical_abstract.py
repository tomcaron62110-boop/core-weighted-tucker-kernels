from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
W,H=1698,680
im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
# fonts
reg='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
Ftitle=ImageFont.truetype(bold,38); Fbox=ImageFont.truetype(reg,24); Fhead=ImageFont.truetype(bold,25); Fbody=ImageFont.truetype(reg,18); Ftake=ImageFont.truetype(bold,22)
ink=(27,39,55); edge=(83,103,125); fill=(244,247,250)

def center_text(box,text,font,fillc=ink,spacing=6):
    x0,y0,x1,y1=box
    # multiline center
    lines=text.split('\n'); bbs=[d.textbbox((0,0),t,font=font) for t in lines]; hs=[b[3]-b[1] for b in bbs]; total=sum(hs)+spacing*(len(lines)-1); y=y0+(y1-y0-total)/2
    for t,b,h in zip(lines,bbs,hs):
        w=b[2]-b[0]; d.text((x0+(x1-x0-w)/2,y),t,font=font,fill=fillc); y+=h+spacing

def rounded(box,r=18): d.rounded_rectangle(box,radius=r,fill=fill,outline=edge,width=2)
def arrow(p1,p2):
    d.line([p1,p2],fill=edge,width=4)
    import math
    ang=math.atan2(p2[1]-p1[1],p2[0]-p1[0]); L=14
    for a in (ang+2.55,ang-2.55): d.line([p2,(p2[0]+L*math.cos(a),p2[1]+L*math.sin(a))],fill=edge,width=4)

title='Core-Weighted Tucker Kernels for Scalable Tensor Classification'
b=d.textbbox((0,0),title,font=Ftitle); d.text(((W-(b[2]-b[0]))/2,28),title,font=Ftitle,fill=ink)
boxes=[(90,165,315,285),(360,165,630,285),(675,165,965,285),(1040,120,1305,220),(1040,245,1305,345),(1370,165,1600,285)]
for b0 in boxes: rounded(b0)
labels=['Tensor input','Deterministic Tucker\ndecomposition','Signed core-weighted\nkernel','Exact contractions','Coupled random\nfeatures','Margin-based\nclassifier']
for b0,l in zip(boxes,labels): center_text(b0,l,Fbox)
arrow((315,225),(360,225)); arrow((630,225),(675,225)); arrow((965,205),(1040,170)); arrow((965,245),(1040,295)); arrow((1305,170),(1370,205)); arrow((1305,295),(1370,245))
# lower cards
cards=[(100,398,570,578),(615,398,1085,578),(1130,398,1600,578)]
heads=['Validity','Mechanism','Scaling']
body=[['Explicit feature map proves','positive semidefiniteness','Linear limit recovers truncated','Tucker geometry'],
      ['Signed/magnitude/energy ablation','isolates sign-sensitive regimes','Two spatially disjoint HSI scenes','test independent sensing contexts'],
      ['Exact end-to-end slope: 1.91','CRFF end-to-end slope: 0.97','15.6x speedup at n = 2000','32.0 MB Gram vs 4.096 MB features']]
for box,head,lines in zip(cards,heads,body):
    rounded(box,18); d.text((box[0]+25,box[1]+18),head,font=Fhead,fill=ink); y=box[1]+58
    for line in lines: d.text((box[0]+25,y),line,font=Fbody,fill=ink); y+=27

take='Take-home: a valid tensor kernel with directly tested sign sensitivity and scalable evaluation.'
b=d.textbbox((0,0),take,font=Ftake); d.text(((W-(b[2]-b[0]))/2,620),take,font=Ftake,fill=ink)
out=Path(__file__).resolve().parents[1]/'GRAPHICAL_ABSTRACT_ESWA_v12_COMPLIANT.png'
im.save(out,dpi=(300,300))
print(out)
