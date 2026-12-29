"""Create a four-page brief and standalone vector figures. Run with analysis.py beside it."""
from analysis import *
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
import os
import zipfile
PDF=OUT/'pdf'
FIG=OUT/'figures'
for pth in (PDF,FIG):pth.mkdir(exist_ok=True,parents=True)
font_dir = Path(os.getenv('MUON_FONT_DIR') or Path(os.environ.get('WINDIR', '.')) / 'Fonts')
for tag,font in [('r','msyh.ttc'),('b','msyhbd.ttc'),('n','arial.ttf'),('nb','arialbd.ttf')]:
    fm.registerFont(TTFont(tag, str(font_dir / font)))
W,H=A4
L,R=39,W-39
U=R-L
INK='#142B40'; GREY='#516778'; DIM='#607484'; M='#154B97'; A='#C7471D'; TEAL='#087268'; LIGHT='#EFF4F8'
RULE='#D4DFE6'; WHITE='#FFFFFF'; GR='#C8D7E0'
C=canvas.Canvas(str(PDF/'Muon_vs_AdamW.pdf'),pagesize=A4,pageCompression=1)
C.setTitle('MIMIC-CXR | AdamW 与混合 Muon 五轮实验对比')
C.setAuthor('Muon')
def txt(x,y,s,size=10,f='r',color=INK,align='left',cap=0):
    s=str(s)
    width=fm.stringWidth(s,f,size)
    if cap and width>cap:print('WIDTH',round(width-cap,2),s)
    x-=width*{'left':0,'center':.5,'right':1}[align]
    if x<-1 or x+width>W+1:print('EDGE',x,x+width,s)
    C.setFillColor(HexColor(color));C.setFont(f,size);C.drawString(x,H-y,s)
def line(x1,y1,x2,y2,c=RULE,w=.6,dash=()):
    C.setStrokeColor(HexColor(c));C.setLineWidth(w);C.setDash(dash)
    C.line(x1,H-y1,x2,H-y2);C.setDash([])
def rect(x,y,w,h,col):
    C.setFillColor(HexColor(col));C.rect(x,H-y-h,w,h,stroke=0,fill=1)
def dot(x,y,r,c,hollow=False):
    C.setStrokeColor(HexColor(c));C.setFillColor(HexColor(WHITE if hollow else c))
    C.setLineWidth(1.25);C.circle(x,H-y,r,fill=1,stroke=1)
def curve(xx,yy,idx,lw=1.55):
    C.saveState();C.setLineWidth(lw);C.setLineJoin(1);C.setLineCap(1)
    C.setStrokeColor(HexColor((A,M)[idx]));C.setDash([4,2.7] if idx==0 else [])
    seg=C.beginPath();seg.moveTo(xx[0],H-yy[0])
    for u,v in zip(xx[1:],yy[1:]):seg.lineTo(u,H-v)
    C.drawPath(seg);C.restoreState()
def textblock(y,lines,size=10.1,gap=16.7,color=GREY):
    for j,t in enumerate(lines):txt(L,y+j*gap,t,size,'r',color,cap=U)
def heading(y,word):
    txt(L,y,word,13,'b',INK,cap=U)
def page(i,tag,title,lead):
    rect(L,26,17,4,M);rect(L+20,26,7,4,A)
    txt(L+35,32,'MIMIC-CXR    /    5 EPOCHS',9,'nb',M)
    txt(R,32,'AdamW + Muon     /     '+tag,9,'b',GREY,'right')
    line(L,45,R,45,GR,.75)
    txt(L,83,title,21.5,'b',INK,cap=U)
    textblock(109,lead,10.5,17.5)
    line(L,796,R,796,GR,.75)
    txt(L,814,'ViT-Base + DistilGPT2     /     AdamW + Muon',8.3,'r',GREY)
    txt(R,814,f'0{i}   /   04',9,'nb',M,'right')
def table(y,widths,cols,items,rowh=22,fs=9.45,em=(),idxcolors={},num=True):
    pad=7;xs=np.cumsum([0]+widths)*U/sum(widths)+L
    rect(L,y,U,rowh,LIGHT);line(L,y,R,y,INK,.8)
    for j,values in enumerate([cols]+items):
        yy=y+j*rowh
        if j in em:rect(L,yy,U,rowh,'#E9F5F2')
        for k,word in enumerate(values):
            left=(k==0)
            color=idxcolors.get(k,INK) if not j else (TEAL if j in em else INK)
            ff='b' if not j else ('nb' if j in em else 'n') if k and num else ('b' if j in em else 'r')
            if j and any(ord(z)>128 for z in str(word)):ff='b' if j in em else 'r'
            txt(xs[k]+pad if left else xs[k+1]-pad,yy+rowh*.5+3.35,word,fs-.6 if not j else fs,ff,color,
                'left' if left else 'right',xs[k+1]-xs[k]-2*pad+.2)
        if j:line(L,yy+rowh,R,yy+rowh,RULE,.55)
    return y+rowh*(1+len(items))
def key(x,y):
    for i,label in enumerate(['AdamW','混合 Muon']):
        xx=x+i*71
        line(xx,y-3,xx+16,y-3,(A,M)[i],1.65,[4,2] if i==0 else [])
        txt(xx+21,y,label,8.4,'b',(A,M)[i])
def independent(fn,name,height):
    global C,H,W
    cur=C;old=H,W;W=U+24;H=height+18
    C=canvas.Canvas(str(FIG/(name+'.pdf')),pagesize=(W,H))
    C.setTitle(name)
    fn(12,9)
    C.showPage();C.save();C=cur;H,W=old
def axis(x,y,w,h,xt,yt,xx,yy,ylab,xlab):
    txt(x,y-11,ylab,8.7,'b',INK)
    for v,label in yt:
        u=yy(v);line(x,u,x+w,u,RULE,.55);txt(x-7,u+2.7,label,8.2,'n',GREY,'right')
    for v,label in xt:
        u=xx(v);line(u,y+h,u,y+h+3,GR,.7);txt(u,y+h+14,label,8.1,'n',GREY,'center')
    line(x,y+h,x+w,y+h,GR,.9)
    txt(x+w/2,y+h+29,xlab,8.4,'r',GREY,'center')
def loss_chart(x,y):
    key(x+U-150,y+9)
    txt(x,y+9,'曲线为训练损失，圆点为每轮验证损失',8.5,'r',GREY)
    for side in [0,1]:
        left=x+25+side*265;top=y+39;w=217;h=121
        if side==0:
            xx=lambda a:left+a/21160*w
            yy=lambda a:top+h*(np.log(40)-np.log(a))/(np.log(40)-np.log(.82))
            axis(left,top,w,h,[(j*4232,f'{j*4232:,}') for j in range(6)],
                [(v,str(v)) for v in (1,2,5,10,20,40)],xx,yy,'交叉熵损失（对数刻度）','累计更新步数')
            for i in range(2):
                # 50-update token-weighted, non-overlapping windows within each epoch.
                ticks=[];avgs=[]
                for j in range(5):
                    for start in range(j*4232,(j+1)*4232,50):
                        end=min(start+50,(j+1)*4232)
                        sub=steps[i][start:end];ticks.append((start+1+end)/2)
                        avgs.append(sum(r['train_loss']*r['tokens'] for r in sub)/sum(r['tokens'] for r in sub))
                curve(xx(np.array(ticks)),yy(np.array(avgs)),i,1.35)
                for j,v in enumerate(ep('val_loss')[i]):dot(xx((j+1)*4232),yy(v),2.6 if not i else 1.1,(A,M)[i],not i)
            # Resolve the small separation between the two late-epoch means.
            ix=left+88;iy=top+21
            rect(ix-31,iy-17,165,79,WHITE)
            txt(ix-24,iy-6,'第 2 至 5 轮训练均值（线性刻度）',7.55,'b',GREY)
            scale=lambda v:iy+(1.115-v)/.205*43
            for v in (1.10,1.00,.92):
                yyv=scale(v)
                line(ix,yyv,ix+116,yyv,GR,.48)
                txt(ix-4,yyv+2.1,f'{v:.2f}',7.15,'n',GREY,'right')
            xxv=np.linspace(ix,ix+116,4)
            for i in [0,1]:
                vals=scale(ep('train_loss')[i,1:])
                curve(xxv,vals,i,1.2)
                for u,v in zip(xxv,vals):dot(u,v,1.75,(A,M)[i],not i)
            for q,u in enumerate(xxv):txt(u,iy+54,f'{q+2}',7.45,'n',GREY,'center')
        else:
            xx=lambda a:left+(a-4)/24*w
            yy=lambda a:top+h*(1.15-a)/.135
            axis(left,top,w,h,[(t,str(t)) for t in (4,8,12,16,20,24,28)],
                [(t,f'{t:.2f}') for t in (1.02,1.05,1.08,1.11,1.14)],xx,yy,'验证集交叉熵损失','累计挂钟时间（小时）')
            for i in range(2):
                xp=xx(ep('val_loss_wall_seconds')[i]/3600);yp=yy(ep('val_loss')[i])
                curve(xp,yp,i)
                for u,v in zip(xp,yp):dot(u,v,2.55,(A,M)[i],not i)
def spectrum_chart(x,y):
    key(x+U-150,y+9)
    txt(x,y+9,'纵轴为各奇异值与最大奇异值之比，使用对数刻度',8.5,'r',GREY)
    for side,k in enumerate(keys):
        left=x+33+side*265;top=y+42;w=210;h=113
        xx=lambda a:left+(a-1)/767*w
        yy=lambda a:top-h*np.log10(a)/5.12
        axis(left,top,w,h,[(t,str(t)) for t in (1,192,384,576,768)],
             [(10**(-t),('1' if not t else f'1e-{t}')) for t in range(6)],xx,yy,
             ('跨模态线性投影层','解码器第 6 层注意力输出投影')[side],'奇异值序号')
        for i in [1,0]:
            a=spec[k][i];ok=a>0
            curve(xx(np.arange(1,769)[ok]),yy(a[ok]),i,1.4)
        for i,col in enumerate((A,M)):
            txt(left+6,top+h-20+i*13,('AdamW' if i==0 else '混合组')+f"  H = {sv[names[i]][k]['h']:.5f}",8.6,'b',col)

def ci_chart(x,y):
    lo=-.006;hi=.006
    scale=lambda a:x+65+(a-lo)/(hi-lo)*296
    for v in [-.006,-.003,0,.003,.006]:
        u=scale(v)
        line(u,y+2,u,y+89,INK if not v else RULE,.75)
        txt(u,y+102,'0' if not v else f'{v:+.3f}',8.2,'n',GREY,'center')
    for i,(l,u) in enumerate(paired['delta_ci95']):
        c=M if i==3 else '#527996'
        oy=y+13+i*22
        txt(x,oy+3,'BLEU-'+str(i+1),9.4,'nb' if i==3 else 'n',c)
        line(scale(l),oy,scale(u),oy,c,1.8)
        for a in [l,u]:line(scale(a),oy-3,scale(a),oy+3,c,1.15)
        dot(scale(quality[5+i]['hybrid_minus_adamw']),oy,2.65,c)
        txt(x+U-5,oy+3,f'[{l:+.5f},  {u:+.5f}]',9.35,'nb' if i==3 else 'n',c,'right')
def time_chart(x,y):
    x0=x+77;w=398
    for col,legend,xs in [(M,'其余 90% 的步',x+125),('#AAC1DC','耗时最长的 10% 的步',x+235)]:
        rect(xs,y+1,12,7,col);txt(xs+18,y+8,legend,8.2,'r',GREY)
    for i,name in enumerate(['AdamW','混合 Muon']):
        yy=y+20+i*37
        txt(x,yy+15.5,name,9.9,'b',(A,M)[i])
        off=x0
        for j,val in enumerate([(d[i].sum()-slow[i])/3600,slow[i]/3600]):
            dx=w*val/28
            rect(off,yy,dx,24,[M,'#C5D7EF'][j])
            txt(off+dx/2,yy+15.5,f'{val:.2f} h',9.8,'nb',[WHITE,INK][j],'center')
            off+=dx
        txt(off+6,yy+15.5,f'{tt[i]/3600:.2f} h',9.3,'nb',INK)
    txt(x0,y+99,'每组各按步时排序，最慢的 10% 含 2,116 次更新。',8.5,'r',GREY)
def p1():
    page(1,'生成质量','混合组少用 4.63 小时，测试 BLEU-4 略低',[
        '两组均完成 5 轮训练，验证集 BLEU-4 均在第 4 轮达到最高。重载该轮权重后，混合组的测试',
        'BLEU-4 比 AdamW 低 0.00229。按患者重采样后，现有数据不足以确定哪组的总体表现更好。'])
    heading(164,'第 4 轮权重的评测结果')
    txt(R,164,'所有差值均为混合组减去 AdamW',8.7,'r',GREY,'right')
    labels=['验证损失','验证 PPL','验证 BLEU-4','测试损失','测试 PPL','测试 BLEU-1','测试 BLEU-2',
            '测试 BLEU-3','测试 BLEU-4','测试 METEOR','测试 ROUGE-L']
    items=[[label,f"{row['adamw']:.5f}",f"{row['hybrid_muon']:.5f}",f"{row['hybrid_minus_adamw']:+.5f}",f"{row['relative_percent']:+.2f}%"] for label,row in zip(labels,quality)]
    table(178,[136,87,97,93,92],['评测指标','AdamW','混合 Muon','差值','相对变化'],items,20.5,9.6,(9,),{1:A,2:M})
    txt(L,441,'BLEU、METEOR 和 ROUGE-L 使用 0 至 1 分制，越高越好。交叉熵损失与困惑度（PPL）越低越好。',8.7,'r',GREY,cap=U)
    heading(474,'测试集 BLEU 差值与 95% 置信区间')
    ci_chart(L,490)
    textblock(614,[
        '测试集含 289 位患者、2,347 次检查和 3,858 张图。以患者为单位配对抽样 20,000 次，每次保留',
        '所抽患者的全部图像，重算语料级 BLEU。四个区间均跨过零。区间仅反映测试患者抽样的不确定性，',
        '未涵盖重新训练时随机种子的影响，也不能据此认定两组等效。'],9.8,16)
    heading(684,'为什么 BLEU-1 微升，BLEU-4 却下降？')
    textblock(707,[
        '混合组平均每份报告生成 53.72 个词，略长于 AdamW 的 53.05 个词，更接近参考文本的 64.28 个词。',
        '因此长度惩罚系数从 0.8093 升至 0.8215，抵消了单词匹配精度的小幅下滑。四元词组的修正精度',
        '则从 5.51% 降至 5.19%，最终 BLEU-4 更低。这里的词数按评分器清洗后的空白分隔计算。'],9.8,16.3)
    txt(L,777,'评测协议    逐图生成，确定性 3 束搜索，生成 5 至 128 个新词元。每轮验证 2,130 张图，选优后仅测试一次。',8.55,'r',GREY,cap=U)
    C.showPage()
def p2():
    page(2,'收敛与选优','前 3 轮验证损失更低，第 5 轮出现反弹',[
        '混合组在第 4 轮达到自身最低验证损失 1.02951。与 AdamW 的最佳值 1.02328 相比，仍高出',
        '0.00623。五次验证均未达到该基线阈值，因此不能给出达到同一最优损失的加速比。'])
    heading(165,'训练与验证损失')
    loss_chart(L,178)
    textblock(387,[
        '左图按轮分段，每 50 步按有效目标词元数加权，轮末使用实际剩余步数。右图横轴截至该轮验证损失计算完成，',
        '包含此前各轮的验证、生成、评分与保存耗时。插图展示第 2 至 5 轮训练均值。'],8.6,14)
    heading(436,'逐轮损失与验证集 BLEU-4')
    txt(R,436,'A 为 AdamW，M 为混合 Muon',8.7,'r',GREY,'right')
    items=[]
    for j in range(5):
        items.append([str(j+1),f'{4232*(j+1):,}']+[f'{v:.5f}' for k in ['train_loss','val_loss','val_bleu_4'] for v in ep(k)[:,j]])
    table(450,[35,60,69,69,69,69,72,72],['轮次','累计步数','A 训练损失','M 训练损失','A 验证损失','M 验证损失','A BLEU-4','M BLEU-4'],items,22,9.45,(4,),{2:A,3:M,4:A,5:M,6:A,7:M})
    txt(L,599,'BLEU-4 取验证集得分。标色行是两组用于最终测试的轮次。每轮使用全量 270,790 张训练图像。',8.7,'r',GREY,cap=U)
    heading(636,'首轮均值掩盖了预热后的变化')
    textblock(659,[
        '前 1,058 步预热期间，混合组平均训练损失为 5.7379，AdamW 为 2.9677。预热结束至首轮结束，',
        '混合组降至 1.2455，略低于 AdamW 的 1.2616。这解释了首轮训练均值更高、轮末验证损失却更低的现象。'],9.7,16.2)
    heading(713,'第 5 轮已出现过拟合迹象')
    textblock(736,[
        '混合组训练损失从 0.95462 降至 0.92838，验证损失却从 1.02951 升至 1.03636，验证 BLEU-4',
        '也从 0.13415 降至 0.13153。使用第 4 轮权重符合预设选优规则，避免了按训练损失继续选取末轮模型。'],9.7,16.2)
    C.showPage()
def p3():
    page(3,'耗时与显存','耗时差距集中在最慢的 10% 更新',[
        '混合组从首轮开始到测试结束用时 23 小时 1 分 9 秒，较 AdamW 少 4 小时 37 分 36 秒。',
        '训练阶段共少用 4 小时 35 分 13 秒。两组各自最慢的 10% 更新占训练时间差的 96.6%。'])
    heading(164,'训练总时间的构成')
    time_chart(L,177)
    heading(312,'同样的训练量下，平均步时下降，中位步时上升')
    rows=[]
    for k,label,fmt in [('total_wall_s','全程耗时（时:分:秒）','time'),('total_train_s','纯训练耗时（时:分:秒）','time'),
            ('mean_step_ms','平均步时（毫秒）',',.1f'),('median_step_ms','步时中位数（毫秒）',',.1f'),
            ('p99_step_ms','第 99 百分位步时（秒）','sec'),('steps_ge_60s','至少 60 秒的更新次数',',d'),
            ('images_per_second','训练吞吐量（图/秒）','.2f'),('fp32_moments_gb','理论动量张量（GB）','.3f'),
            ('peak_allocated_gb','训练峰值分配显存（GB）','.3f'),('peak_reserved_gb','训练峰值预留显存（GB）','.3f')]:
        a,m=time_metrics[k]
        def val(x):
            if fmt=='time':return duration(x)
            if fmt=='sec':return f'{x/1000:.2f}'
            return format(x,fmt)
        rows.append([label,val(a),val(m),f'{diff(a,m):+.2f}%' if m!=a else '0.00%'])
    table(327,[192,104,107,98],['效率指标','AdamW','混合 Muon','相对变化'],rows,21.2,9.55,(4,),{1:A,2:M})
    txt(L,578,'纯训练耗时包含训练批次等待、前反向计算与参数更新。吞吐量按训练图像总数除以纯训练秒数计算。',8.65,'r',GREY,cap=U)
    heading(610,'如何解读节省的时间')
    textblock(633,[
        '按相同更新步配对，82.64% 的步次中混合组耗时更长。两组同为单张 A40，但物理卡和运行时段不同。',
        '日志未单独计量数据等待、计算和优化器更新，因此本次总耗时更短不能证明 Muon 的单步计算更快。',
        '如需验证算法速度，可在同一张卡上固定数据缓存和批次，交替运行并分别计时。'],9.65,16.2)
    heading(704,'动量张量减少 38%，实际峰值显存下降 2.35%')
    textblock(727,[
        '按 FP32 动量张量计算，混合组的优化器状态减少 38.02%。训练期间模型参数、梯度、激活和临时张量',
        '仍占用显存，实际峰值分配量减少 0.526 GB，降幅为 2.35%。分配器峰值预留量两组相同。',
        '显存按十进制 GB 计。预留量是分配器保留的内存，不能与已分配量相加。'],9.65,16.2)
    C.showPage()
def p4():
    page(4,'权重谱与文本重复','投影层能量更分散，生成文本的重复减少',[
        '两组均分析第 4 轮权重。混合组有 84 个矩阵的归一化谱熵更高，占 97 个候选矩阵的 86.6%。',
        '跨模态投影层的变化最值得关注，最大奇异方向占总能量的比例从 4.82% 降至 0.52%。'])
    heading(164,'两个代表性矩阵的归一化奇异值')
    spectrum_chart(L,177)
    textblock(377,[
        '每个矩阵按自身最大奇异值归一化。令 p 为各奇异值的平方除以奇异值平方和，谱熵 H 为 p 的信息熵除以',
        '矩阵较短边长度的自然对数。H 越大，能量越均匀。第 6 层注意力输出投影的 H 略低，两条曲线大部分重合。'],8.6,14.2)
    heading(427,'完整矩阵组的谱熵')
    rows=[]
    for match,label in [('vision','ViT 编码器'),('decoder','DistilGPT2 解码器'),('projector','跨模态投影层'),('','全部矩阵')]:
        rr=[r for r in spec_rows if r['weight'].startswith(match)]
        ha,hm=[np.mean([r[k] for r in rr]) for k in ['entropy_adamw','entropy_hybrid_muon']]
        rows.append([label,str(len(rr)),f'{ha:.5f}',f'{hm:.5f}',f'{hm-ha:+.5f}',str(sum(r['delta']>0 for r in rr))])
    table(442,[135,56,77,90,76,88],['位置','矩阵数','AdamW','混合 Muon','均值差','混合组更高'],rows,20.5,9.4,(4,),{2:A,3:M})
    txt(L,562,'每个矩阵等权。混合组中 127,991,808 个参数由 Muon 更新，另外 40,311,552 个参数由 AdamW 更新。',8.6,'r',GREY,cap=U)
    heading(595,'重复最频繁的 10 种报告，覆盖比例从 18.38% 降至 12.23%')
    textblock(618,[
        '对 3,858 份预测按评分器规则清理空白与分隔符后，AdamW 有 2,042 种不同文本，混合组有 2,592 种。',
        '两组各自最常见的 10 种文本分别出现 709 次和 472 次。更少的完全重复也可能来自措辞或标点变化。',
        '本实验未计算临床 F1，无法据此判断诊断准确性，也无法证明谱熵改变导致了文本多样性的变化。'],9.5,16)
    line(L,677,R,677,GR,.75)
    txt(L,699,'复核范围与运行记录',10.2,'b',INK)
    textblock(717,[
        '训练代码及评测协议校验和相同，运行配置仅优化器名不同。随机种子 42，批量 64，BF16，峰值学习率 0.0001。',
        '两组均为 12 层 ViT、线性投影及 6 层 DistilGPT2。已逐步核对批量、有效词元数和学习率，并复算逐轮损失。'],8.65,14.4)
    C.showPage()

if __name__=='__main__':
    p1();p2();p3();p4();C.save()
    independent(loss_chart,'loss_steps_wall',202)
    independent(spectrum_chart,'singular_spectra',196)
    with zipfile.ZipFile(OUT/'Muon_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        tables = ('test_and_selected_validation', 'efficiency', 'epochs', 'loss_intervals',
                  'generation', 'entropy_97', 'singular_values')
        for name in tables:
            z.write(TABLES / f'{name}.csv', f'tables/{name}.csv')
        for name in ('loss_steps_wall', 'singular_spectra'):
            z.write(FIG / f'{name}.pdf', f'figures/{name}.pdf')
