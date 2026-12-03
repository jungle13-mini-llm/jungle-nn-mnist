# 고장 실험실: README의 "고장 실험실" 그림과 표를 재현합니다.
# 사용법: python docs/failure_lab.py docs/failure-lab.png
# 같은 2층 신경망을 나선형 점 300개에 학습시키며, 코드 한 줄씩 틀린 6가지 변형을 비교합니다.
import numpy as np, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ['AppleGothic','Malgun Gothic','NanumGothic','Noto Sans CJK KR','Noto Sans CJK JP']:
    if any(f==x.name for x in fm.fontManager.ttflist): plt.rcParams['font.family']=f; break
plt.rcParams['axes.unicode_minus']=False
out=sys.argv[1]
rng=np.random.default_rng(7)
DX=[];DY=[]
for k in range(3):
    t=np.linspace(0,1,100); th=k*4+t*4+rng.normal(0,.2,100)
    DX.append(np.c_[t*np.sin(th),t*np.cos(th)]); DY.append(np.full(100,k))
DX=np.vstack(DX); DY=np.concatenate(DY)
def run(v,E=150,H=32,B=32):
    r=np.random.default_rng(11); lr=0.02 if v=='lowlr' else 0.5
    W1=np.zeros((2,H)) if v=='zero' else r.standard_normal((2,H))*np.sqrt(2/2); b1=np.zeros(H)
    W2=np.zeros((H,3)) if v=='zero' else r.standard_normal((H,3))*np.sqrt(2/H); b2=np.zeros(3)
    P=dict(W1=W1,b1=b1,W2=W2,b2=b2); hist=[]
    for ep in range(E):
        idx=r.permutation(len(DX)); ls=[]
        for s in range(0,len(DX),B):
            bi=idx[s:s+B]; x=DX[bi]; y=DY[bi]; n=len(bi)
            h=x@P['W1']+P['b1']; mask=h<=0; a=h if v=='linear' else np.where(mask,0,h)
            z=a@P['W2']+P['b2']; z=z-z.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
            L=-np.mean(np.log(np.clip(p[np.arange(n),y],1e-7,1)))
            if not np.isfinite(L): hist.append(np.nan); break
            ls.append(L)
            d=p.copy(); d[np.arange(n),y]-=1
            if v!='nob': d/=n
            g={'W2':a.T@d,'b2':d.sum(0)}; da=d@P['W2'].T
            dh=da if v=='linear' else np.where(mask,0,da)
            g['W1']=x.T@dh; g['b1']=dh.sum(0)
            for k in P:
                if v=='rebind':
                    P=dict(P); P[k]=P[k]-lr*g[k]   # dict only; "layer" keeps old arrays
                else: P[k]-=lr*g[k]
            if v=='rebind': P=dict(W1=W1,b1=b1,W2=W2,b2=b2)  # layers still see originals
        hist.append(np.mean(ls))
    def pred(pts):
        h=pts@P['W1']+P['b1']; h=h if v=='linear' else np.maximum(h,0)
        return (h@P['W2']+P['b2']).argmax(1)
    return np.array(hist), pred, (pred(DX)==DY).mean()
V=[('base','정상'),('linear','ReLU 제거'),('nob','/B 누락'),('rebind','새 배열 대입'),('zero','W를 0으로 초기화'),('lowlr','lr 0.02')]
R={k:run(k) for k,_ in V}
for k,n in V:
    h,_,acc=R[k]; print(f"{n:12s} ep1 {h[0]:.3f} ep10 {h[9]:.3f} ep50 {h[49]:.3f} ep150 {h[-1]:.3f} min {np.nanmin(h):.3f} max {np.nanmax(h):.3f} acc {acc*100:.0f}%")
INK='#13242e';FWD='#d6127e';BWD='#a8551b';NEG='#1f7aa0';LAND='#fbfbf2';SEA='#bfe3ee'
cols={'base':INK,'linear':NEG,'nob':FWD,'rebind':BWD,'zero':'#7a8a90','lowlr':'#5a9e6f'}
fig=plt.figure(figsize=(13,7.2),facecolor=LAND)
gs=fig.add_gridspec(2,4,width_ratios=[2.2,1,1,1],hspace=.35,wspace=.25)
ax=fig.add_subplot(gs[:,0]); ax.set_facecolor(LAND)
for k,n in V:
    h=R[k][0]; ax.plot(np.arange(1,len(h)+1),h,color=cols[k],lw=3 if k in('base','nob') else 1.8,label=f"{n}  (정확도 {R[k][2]*100:.0f}%)")
ax.axhline(np.log(3),ls='--',color='#4f626b',lw=1); ax.text(3,1.42,'점선: ln 3 = 1.099 (세 클래스 균등 확률)',ha='left',color='#4f626b',fontsize=10)
ax.set_yscale('log'); ax.set_ylim(0.05,8); ax.set_yticks([0.1,0.2,0.5,1,2,5]); ax.set_yticklabels(['0.1','0.2','0.5','1','2','5']); ax.set_xlim(1,150); ax.set_xlabel('epoch'); ax.set_ylabel('epoch 평균 loss (log 축)')
ax.set_title('고장별 loss 곡선',loc='left',fontsize=15,fontweight='bold',color=INK)
ax.legend(frameon=False,fontsize=10,loc='upper left',bbox_to_anchor=(0,-0.1),ncol=2); [ax.spines[s].set_visible(False) for s in ('top','right')]
gx,gy=np.meshgrid(np.linspace(-1.1,1.1,160),np.linspace(-1.1,1.1,160)); G=np.c_[gx.ravel(),gy.ravel()]
from matplotlib.colors import ListedColormap
cm=ListedColormap(['#f6c3dd','#ecd2bd','#c3dcea']); pc=[FWD,BWD,NEG]
for i,(k,n) in enumerate(V):
    a=fig.add_subplot(gs[i//3,1+i%3]); a.contourf(gx,gy,R[k][1](G).reshape(gx.shape),levels=[-.5,.5,1.5,2.5],cmap=cm)
    a.scatter(DX[:,0],DX[:,1],c=[pc[c] for c in DY],s=6); a.set_xticks([]);a.set_yticks([]); a.set_aspect('equal')
    a.set_title(f"{n}  {R[k][2]*100:.0f}%",fontsize=11,color=INK)
fig.suptitle('고장 실험실: 2층 신경망(은닉 32, B 32, lr 0.5)을 나선형 점 300개에 150 epoch',x=.06,ha='left',fontsize=13,color=INK)
fig.savefig(out,dpi=130,bbox_inches='tight',facecolor=LAND)
