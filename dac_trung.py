"""dac_trung.py - TV2 (bản mới): tính các số đo màu của quả để nhận biết quả hỏng.
Gồm: tỷ lệ pixel nâu/xám/trắng/mốc, độ tối so với màu quả, vùng lệch hue... Tất cả tính trong mask đã co viền."""
import cv2, numpy as np
from skimage.color import rgb2lab

def tex(L,k=7):
    L=L.astype(np.float32);m=cv2.boxFilter(L,-1,(k,k));m2=cv2.boxFilter(L*L,-1,(k,k));return np.sqrt(np.maximum(m2-m*m,0))
def dac_trung(a, m):
    """a: ảnh RGB uint8 (đã thu về 800 px); m: mask TV1 (0/1 hoặc 0/255). Trả về dict các số đo màu."""
    er=max(3,int(0.04*np.sqrt((m>0).sum())))
    v=cv2.erode((m>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*er+1,)*2))>0
    if v.sum()<200: v=m>0
    lab=rgb2lab(a).astype(np.float32);L,A,B=lab[...,0],lab[...,1],lab[...,2];C=np.hypot(A,B)
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);H=hsv[...,0].astype(np.float32)*2;S=hsv[...,1]/255.;V=hsv[...,2]/255.
    t=tex(L);N=v.sum()
    c=C[v];sel=v&(C>=np.percentile(c,50));rL=np.median(L[sel]);rA=np.median(A[sel]);rB=np.median(B[sel]);rC=np.hypot(rA,rB)
    rH=np.degrees(np.arctan2(rB,rA))%360
    dh=np.abs((np.degrees(np.arctan2(B,A))%360-rH+180)%360-180)
    f={}
    f['rL']=rL;f['rC']=rC
    f['dark30']=(v&(L<30)).sum()/N
    f['dark20']=(v&(L<20)).sum()/N
    f['dark_rel']=(v&(L<rL-30)).sum()/N
    f['dark_rel2']=(v&(L<rL-45)).sum()/N
    f['lowC_dark']=(v&(L<rL-15)&(C<rC*0.5)).sum()/N
    f['brown']=(v&(L<45)&(H>10)&(H<50)&(S>0.25)).sum()/N
    f['mold']=(v&(L>60)&(C<22)&(t>5)).sum()/N
    f['white']=(v&(L>70)&(C<18)).sum()/N
    f['grey']=(v&(C<12)&(L>25)&(L<75)).sum()/N
    f['hue40']=(v&(dh>60)&(C>20)).sum()/N
    f['hue90']=(v&(dh>100)&(C>15)).sum()/N
    f['stdL']=L[v].std();f['stdC']=C[v].std()
    f['tex_hi']=(v&(t>9)).sum()/N
    f['stdA']=A[v].std();f['stdB']=B[v].std()
    bl=cv2.GaussianBlur(L,(0,0),max(6,0.12*np.sqrt(N)))
    f['spot']=(v&(L<bl-18)).sum()/N
    f['spot2']=(v&(L<bl-30)).sum()/N
    Am=cv2.medianBlur(np.clip(A+128,0,255).astype(np.uint8),5).astype(np.float32)-128
    Bm=cv2.medianBlur(np.clip(B+128,0,255).astype(np.uint8),5).astype(np.float32)-128
    Cm=np.hypot(Am,Bm);dh2=np.abs((np.degrees(np.arctan2(Bm,Am))%360-rH+180)%360-180)
    def blob(mk):
        mk=(mk&v).astype(np.uint8)
        if not mk.any(): return 0.0
        n,_,st,_=cv2.connectedComponentsWithStats(mk,connectivity=8);return st[1:,4].max()/N
    f['blob_hue45']=blob((dh2>45)&(Cm>6))
    f['blob_hue70']=blob((dh2>70)&(Cm>5))
    f['hue45']=(v&(dh2>45)&(Cm>6)).sum()/N
    f['green_on_warm']=(v&(Am<-3)).sum()/N if rA>5 else 0.0
    f['lowC_bright']=(v&(Cm<rC*0.5)&(L>rL-12)).sum()/N
    f['blob_lowC']=blob((Cm<rC*0.45)&(L>rL-25))
    f['blob_dark']=blob(L<bl-22)
    f['rA']=rA;f['rB']=rB
    f['L_p5']=np.percentile(L[v],5)-rL;f['L_p95']=np.percentile(L[v],95)-rL
    f['C_p5']=np.percentile(C[v],5)/(rC+1e-3)
    f['lap']=float(cv2.Laplacian(L,cv2.CV_32F)[v].var())
    f['solidity']=float((m>0).sum()/max(cv2.contourArea(cv2.convexHull(np.vstack(cv2.findContours((m>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]))),1))
    f.update(them(a,m))
    return f


def _dem(mk,min_a=6):
    n,_,st,_=cv2.connectedComponentsWithStats(mk.astype(np.uint8),connectivity=8)
    d=st[1:,4];d=d[d>=min_a]
    return len(d),(d.sum() if len(d) else 0)

def them(a,m):
    N=(m>0).sum();er=max(3,int(0.04*np.sqrt(N)))
    v=cv2.erode((m>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*er+1,)*2))>0
    if v.sum()<200: v=m>0
    n=v.sum();f={}
    lab=rgb2lab(a).astype(np.float32);L,A,B=lab[...,0],lab[...,1],lab[...,2];C=np.hypot(A,B)
    bl=cv2.GaussianBlur(L,(0,0),max(4,0.08*np.sqrt(n)))
    for t in (12,20):
        k,ar=_dem(v&(L<bl-t));f['nspot%d'%t]=k/np.sqrt(n)*10;f['aspot%d'%t]=ar/n
    f['mould_cool']=(v&(B<0)&(A<2)&(C<30)&(L>35)).sum()/n
    f['mould_grey']=(v&(C<14)&(L>40)&(L<85)).sum()/n
    H=(np.degrees(np.arctan2(B,A))%360)[v];hb=np.histogram(H,bins=12,range=(0,360))[0]/n
    f['hue_bins']=(hb>0.03).sum();p=hb[hb>0];f['hue_ent']=float(-(p*np.log(p)).sum())
    g=cv2.GaussianBlur(L,(0,0),1.0);gx=cv2.Sobel(g,cv2.CV_32F,1,0);gy=cv2.Sobel(g,cv2.CV_32F,0,1);gm=np.hypot(gx,gy)
    f['edge_mean']=gm[v].mean();f['edge_p90']=np.percentile(gm[v],90)
    ed=cv2.Canny(np.clip(L*2.55,0,255).astype(np.uint8),30,90)>0;f['canny']=(ed&v).sum()/n
    sp=(v&(L>np.percentile(L[v],97))&(C<25));k,ar=_dem(sp,3);f['gloss']=ar/n
    cs,_=cv2.findContours((m>0).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=max(cs,key=cv2.contourArea);per=cv2.arcLength(c,True);ar_=cv2.contourArea(c)
    f['circ']=4*np.pi*ar_/max(per*per,1)
    f['L_iqr']=np.percentile(L[v],75)-np.percentile(L[v],25)
    f['dark_p10']=np.percentile(L[v],10)-np.median(L[v])
    f['C_iqr']=np.percentile(C[v],75)-np.percentile(C[v],25)
    mL=np.median(L[v]);mC=np.median(C[v])
    f['dull_dark']=(v&(L<mL-15)&(C<mC*0.7)).sum()/n
    f['dull_dark2']=(v&(L<mL-25)).sum()/n
    k,ar=_dem(v&(L<mL-18),20);f['blob_dark2_n']=k;f['blob_dark2_a']=ar/n
    return f
