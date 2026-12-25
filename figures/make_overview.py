import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"pdf.fonttype":42})
W=3.3
ST=[("Input","#8e44ad","#f6eefa","#e2cdf0"),("Model setup","#2e78c7","#ecf3fb","#cfe1f6"),
    ("Prompt construction","#2e8b57","#eaf6ef","#c9ead5"),("Run and measure","#5f8f14","#f2f8e6","#dcefb8"),
    ("Post-processing","#d35400","#fdf2e8","#f8d7b8")]
# rows: list of items; item = str (single box) or list of str (parallel branches); weights = relative widths
ROWS=[
 ([ "Load\ndataset","Detect\ntask type","Map input\ncolumns","Apply task\nconfig","Select\nitems (all)"],[1,1,1,1,1]),
 ([ "Select GPU\n(L40S, H100)","Set dtype\n(bf16)","Load\ntokenizer","Load\nmodel","Apply prompt\ntemplate"],[1.15,0.9,0.95,0.85,1.1]),
 ([ "Build\ntask prompt",["Multiple choice (MMLU, PIQA, SIQA)","Closed-book QA (NQ-Open)","Article, first 1,500 chars (CNN/DM)","Code completion (HumanEval)"],"Wrap: chat\ntemplate\nor raw"],[0.75,2.1,0.75]),
 ([ "Measure\nidle power\n(10 s)","Tokenize\ninput",["Generate answer\n(generative)","Score options\n(log-likelihood)"],"CUDA sync,\nlatency","NVML\nenergy\n\u2212 idle"],[0.8,0.75,1.35,0.85,0.75]),
 ([ "Extract\nanswer",["Match answer\nor ROUGE","Run unit tests\n(HumanEval)"],"Per-item\nenergy,\nscore","Average\nover runs","CPE,\nbootstrap\nCIs"],[0.75,1.35,0.8,0.8,0.8]),
]
RH=[0.34,0.34,0.78,0.57,0.57]   # content height per row
HDR=0.17; PADY=0.06; GAPY=0.17; m=0.02; PX=0.07; AG=0.1
H=sum(r+HDR+2*PADY for r in RH)+GAPY*(len(RH)-1)+2*m
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
GREY="#4d4d4d"; LW=0.75
def line(xs,ys,c=GREY,lw=LW): ax.plot(xs,ys,color=c,lw=lw,solid_capstyle="butt",solid_joinstyle="miter")
def arr(p,q,c=GREY,lw=LW,ms=5.5): ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=ms,lw=lw,color=c,shrinkA=0,shrinkB=0))
def box(x,y,w,h,t,c,fs=6.4,bold=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.035",fc=c[3],ec=c[1],lw=0.65))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",color="#1a1a1a",linespacing=1.05)
    return (x,y,w,h)
y=H-m; firsts=[]; lasts=[]
for k,((name,ec,fc,cc),(items,wts),rh) in enumerate(zip(ST,ROWS,RH)):
    bh=rh+HDR+2*PADY; y0=y-bh
    ax.add_patch(FancyBboxPatch((m,y0),W-2*m,bh,boxstyle="round,pad=0,rounding_size=0.05",fc=fc,ec=ec,lw=1.0))
    ax.text(W-m-0.07,y-HDR/2-0.01,f"{k+1}. {name}",ha="right",va="center",fontsize=7.3,fontweight="bold",color=ec)
    cy0=y0+PADY; ch=rh
    avail=W-2*m-2*PX-AG*(len(items)-1); ws=[avail*w/sum(wts) for w in wts]
    x=m+PX; boxes=[]
    for it,w in zip(items,ws):
        c=(name,ec,fc,cc)
        if isinstance(it,str): boxes.append(("s",[box(x,cy0,w,ch,it,c)]))
        else:
            n=len(it); g=0.045; hh=(ch-(n-1)*g)/n
            fs=6.0 if n>2 else 6.1
            bb=[box(x,cy0+ch-(j+1)*hh-j*g,w,hh,t,c,fs,bold=(n<=2)) for j,t in enumerate(it)]
            boxes.append(("p",bb))
        x+=w+AG
    # arrows within row
    for (ta,A),(tb,B) in zip(boxes,boxes[1:]):
        if ta=="s" and tb=="s":
            a=A[0]; b=B[0]; yy=a[1]+a[3]/2; arr((a[0]+a[2],yy),(b[0],yy))
        elif ta=="s":   # fan out
            a=A[0]; xm=a[0]+a[2]+AG/2; yc=a[1]+a[3]/2
            line([a[0]+a[2],xm],[yc,yc]); ys=[b[1]+b[3]/2 for b in B]; line([xm,xm],[min(ys),max(ys)])
            for b in B: arr((xm,b[1]+b[3]/2),(b[0],b[1]+b[3]/2),ms=4.5)
        else:           # fan in
            b=B[0]; xm=A[0][0]+A[0][2]+AG/2; yc=b[1]+b[3]/2
            for a in A: line([a[0]+a[2],xm],[a[1]+a[3]/2]*2)
            ys=[a[1]+a[3]/2 for a in A]; line([xm,xm],[min(ys),max(ys)]); arr((xm,yc),(b[0],yc),ms=4.5)
    firsts.append(boxes[0][1][0]); lasts.append(boxes[-1][1][0]); y=y0-GAPY
# connectors between rows: bottom of last box -> down into gap -> left -> down into first box of next row
for k in range(len(RH)-1):
    a=lasts[k]; b=firsts[k+1]; xa=a[0]+a[2]/2; xb=b[0]+b[2]/2
    ybot=a[1]-PADY; ytop=b[1]+b[3]+HDR+PADY; ym=(ybot+ytop)/2
    line([xa,xa],[a[1],ym],"#333",1.1); line([xa,xb],[ym,ym],"#333",1.1); arr((xb,ym),(xb,b[1]+b[3]),"#333",1.1,7)
fig.savefig("overview.pdf"); fig.savefig("overview.png",dpi=260)
print(round(H,2))
