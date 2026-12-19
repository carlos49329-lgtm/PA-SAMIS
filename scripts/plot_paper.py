"""PA-SAMIS course paper. Rebuild the nine figures with python scripts/plot_paper.py.

Coordinates are in mm from the top left of the final page-width plot.
The standalone entry point reads archived results and does not run a detector.
"""
from pathlib import Path
import argparse
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results' / 'raw'
INPUT = ROOT / 'plot_inputs'
OUT = ROOT / 'paper' / 'figures'
NAMES = ('fig0_workflow', 'fig1_failure_gallery', 'fig2_exp1_convergence',
         'fig3_exp1_pareto_front', 'fig4_exp2_risk_estimation',
         'fig5_exp3_cross_arch_sobol', 'fig6_exp4_ablation',
         'fig7_exp5_sensitivity_scaling', 'fig8_exp6_hardening')
WIDTH = 178
DPI = 600
FONT = next(f for f in ('Liberation Sans', 'Arial', 'DejaVu Sans')
            if any(x.name == f for x in font_manager.fontManager.ttflist))
INK, LINE, GRAY = '#202123', '#c8cbd0', '#617080'
RED, BLUE, GOLD = '#CD493F', '#365FA6', '#BB7518'
ROSE, SKY, SAND = '#FC8176', '#7396D7', '#FFBB56'
PA = 'PA-SAMIS (HD-SA-MOEA)'
SE = 'SE-GP-MOEA'
RF = "RF-BO-DE (T-ITS'25)"
NS = 'NSGA-II'
# Display label, line and marker colors, shape, dash sequence.
METHOD = {
    PA: ('PA-SAMIS', RED, ROSE, 'o', '-'),
    SE: ('SE-GP-MOEA', BLUE, SKY, 's', (0, (4, 1.6))),
    RF: ('RF-BO-DE*', GOLD, SAND, '^', (0, (4, 1.4, 1, 1.4))),
    'Sobol-RS': ('Sobol-RS', '#79528B', '#B49AC9', 'v', (0, (1.2, 1.5))),
    NS: ('NSGA-II', '#49566A', '#98A4B5', 'D', (0, (5, 2.3))),
    'MOEA/D': ('MOEA/D', '#478294', '#81BDCD', 'P', (0, (1, 1))),
}
STYLE = {
    'font.cursive':[FONT], 'font.family':'sans-serif', 'font.sans-serif':[FONT], 'font.size':8.5,
    'mathtext.fontset':'custom', 'mathtext.rm':FONT, 'mathtext.it':FONT+':italic',
    'mathtext.bf':FONT+':bold', 'mathtext.sf':FONT, 'mathtext.default':'it',
    'axes.labelsize':8.8, 'axes.linewidth':.58, 'axes.edgecolor':INK, 'axes.grid':False,
    'axes.spines.right':False, 'axes.spines.top':False, 'axes.labelpad':2.8,
    'axes.labelcolor':INK, 'text.color':INK, 'xtick.color':INK, 'ytick.color':INK,
    'xtick.direction':'in', 'ytick.direction':'in', 'xtick.major.size':3,
    'ytick.major.size':3, 'xtick.major.width':.58, 'ytick.major.width':.58,
    'xtick.minor.size':1.65, 'ytick.minor.size':1.65, 'xtick.minor.width':.45,
    'ytick.minor.width':.45, 'xtick.major.pad':3.3, 'ytick.major.pad':3.3,
    'xtick.labelsize':8.25, 'ytick.labelsize':8.25, 'axes.axisbelow':True,
    'legend.fontsize':8.25, 'legend.frameon':False, 'legend.borderaxespad':0,
    'legend.borderpad':0, 'legend.handletextpad':.5, 'legend.columnspacing':1.65,
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'svg.hashsalt':'pa-samis', 'figure.facecolor':'white', 'savefig.facecolor':'white',
    'savefig.bbox':None, 'figure.autolayout':False, 'figure.constrained_layout.use':False,
    'image.composite_image':False, 'axes.unicode_minus':True,
}


def read(n):
    path, = RAW.glob(f'exp{n}_*.json')
    return json.loads(path.read_text(encoding='utf-8'))


def col(rows, field):
    return np.asarray([r[field] for r in rows], float)


class Plate:
    def __init__(self, height):
        self.h = height
        self.f = plt.figure(figsize=(WIDTH/25.4, height/25.4), dpi=144)

    def xy(self, x, y):
        return x/WIDTH, 1-y/self.h

    def ax(self, x, y, w, h):
        return self.f.add_axes([*self.xy(x,y+h), w/WIDTH, h/self.h])

    def text(self, x, y, s, fs=8.5, ha='left', bold=False, color=INK, **kw):
        return self.f.text(*self.xy(x,y), s, va='center', ha=ha, size=fs,
                           weight='bold' if bold else 'normal', color=color, **kw)

    def panel(self, x, letter, label='', y=2.6):
        self.text(x,y,letter,10.5,bold=True)
        if label:
            self.text(x+5.25,y,label,8.8,bold=True)

    def line(self, x, y, x2, y2, c=INK, lw=.7, **kw):
        self.f.add_artist(Line2D([x/WIDTH,x2/WIDTH], [1-y/self.h,1-y2/self.h],
                          lw=lw, color=c, transform=self.f.transFigure, **kw))

    def arrow(self, x, y, x2, y2, c=GRAY):
        self.f.add_artist(FancyArrowPatch(self.xy(x,y), self.xy(x2,y2),
                          transform=self.f.transFigure, shrinkA=0, shrinkB=0,
                          arrowstyle='-|>', color=c, mutation_scale=8, lw=.82))

    def photo(self, x, y, w, filename):
        im = plt.imread(INPUT / filename)
        h = w*im.shape[0]/im.shape[1]
        a = self.ax(x,y,w,h)
        a.imshow(im, interpolation='none')
        a.set_axis_off()
        return h

    def legend(self, handles, x, y, n=None, **kw):
        return self.f.legend(handles=handles, ncol=n or len(handles),
                       loc='center', bbox_to_anchor=self.xy(x,y), **kw)

    def save(self, i, formats, dpi):
        self.f.canvas.draw()
        w, h = self.f.bbox.width, self.f.bbox.height
        for label in self.f.findobj(mpl.text.Text):
            if label.get_visible() and label.get_text() and label.get_in_layout():
                x, y, r, u = label.get_window_extent().extents
                if x < -1 or y < -1 or r > w+1 or u > h+1:
                    raise ValueError(f'{NAMES[i]}: label outside canvas: {label.get_text()}')
        OUT.mkdir(parents=True, exist_ok=True)
        for ext in formats:
            self.f.savefig(OUT/(NAMES[i]+'.'+ext), dpi=dpi, format=ext)
        plt.close(self.f)
        print(f'{NAMES[i]}  {WIDTH} x {self.h} mm', flush=True)


def scale(ax, coord, ticks, label=None, minor=True, labels=None):
    ticks = np.asarray(ticks)
    axis = getattr(ax,coord+'axis')
    axis.set_ticks(ticks)
    if labels is not None:
        axis.set_ticklabels(labels)
    getattr(ax,'set_'+coord+'lim')(ticks[0],ticks[-1])
    if minor:
        axis.set_minor_locator(AutoMinorLocator(2))
    if label:
        getattr(ax,'set_'+coord+'label')(label)


def rows_axis(a, n, labels=None):
    a.set_ylim(n-.5,-.5)
    a.set_yticks(range(n), labels if labels else ['']*n)
    a.tick_params(axis='y',length=0, pad=5)
    a.spines['left'].set_visible(False)
    for i in range(1,n):
        a.axhline(i-.5,lw=.4,color=LINE,zorder=0)


def handle(style, pt=4, line=True):
    name, c, face, m, ls = style
    return Line2D([],[],label=name,ms=pt,marker=m,mec=c,mew=.8,mfc=face,
                  color=c,ls=ls if line else 'none',lw=1.15)


def workflow():
    p = Plate(43)
    exp = read(1)
    data = np.vstack([q['fail_Y'][:60] for q in exp['runs'][PA]])
    bank = np.load(RAW/'exp1_pareto_anchors.npy',allow_pickle=False)
    assert data.shape == (600,16) and bank.shape == (200,16)
    # One coordinate system for archived failure vectors and cluster centers.
    mu = data.mean(axis=0)
    _,_,v = np.linalg.svd(data-mu,full_matrices=False)
    V = v[:2].T
    V *= np.sign(V[np.abs(V).argmax(axis=0),range(2)])
    pts, ctr = (data-mu)@V, (bank-mu)@V
    for x1,x2,ttl in [(1,28,'KITTI input'), (36,76,'1   Scenario search'),(84,117,'Failure bank')]:
        p.text((x1+x2)/2,2.7,ttl,9,'center',True)
        p.line(x1,5.6,x2,5.6,INK,.6)
    for i,name in enumerate(exp['ensemble_frame_ids']):
        p.photo(1,7.3+9.5*i,27,name+'.jpg')
    p.text(14.5,38.6,'3 fixed frames',8.25,'center')
    p.arrow(29,20.8,35,20.8)
    # The feedback arrow connects evaluated batches to the next GP fit.
    for y, s in [(9.5,'28 Sobol designs'), (17.1,'Fit GP models'),
                 (24.7,'Select 4 by c-EHVI'),(32.3,'Evaluate batch')]:
        p.text(54.5,y,s,8.4,'center')
    for y in (9.5,17.1,24.7):
        p.arrow(54.5,y+2.2,54.5,y+5.3)
    p.line(66.4,32.3,73.5,32.3,BLUE,.78)
    p.line(73.5,32.3,73.5,17.1,BLUE,.78)
    p.arrow(73.5,17.1,66.4,17.1,BLUE)
    p.text(56,38.6,'10 runs × 180 calls',8.25,'center')
    p.arrow(76.8,20.8,83.1,20.8)
    a = p.ax(84,12,33,21.7)
    a.scatter(*pts.T,s=2,facecolors='#9CACBA',edgecolors='none',alpha=.65)
    a.scatter(*ctr.T,s=4.6,facecolors='none',edgecolors=RED,linewidths=.48)
    a.margins(.04)
    a.set_axis_off()
    p.text(100.5,9.5,'600 valid failures',8.25,'center')
    p.text(100.5,38.6,'200 centers',8.25,'center',True,RED)
    p.line(117.7,20.8,121,20.8,GRAY,.82)
    p.line(121,10.8,121,32.4,GRAY,.82)
    for y in (10.8,32.4):
        p.arrow(121,y,125.1,y)
    p.text(126.5,2.7,'2   Failure probability',9,bold=True)
    p.text(177,2.7,'Exp. 2',8.25,'right',color=GRAY)
    p.text(126.5,24.3,'3   Detector fine-tuning',9,bold=True)
    p.text(177,24.3,'Exp. 6',8.25,'right',color=GRAY)
    def split(y,counts,cols):
        x = 126.5
        for c,k in zip(cols,counts):
            w = 50.5*k/sum(counts)
            p.line(x,y,x+w,y,c,4,solid_capstyle='butt')
            x += w
    split(7.5,[120,200],[SKY,ROSE])
    split(29.1,[100,15,35],[SKY,SAND,ROSE])
    p.text(126.5,12.1,'120 to fit',8.1)
    p.text(177,12.1,'200 to estimate',8.1,'right')
    p.text(126.5,17.5,r'Weight fresh i.i.d. draws by $p_0/q_{\rm def}$.',8.3)
    p.text(126.5,33.7,'100 train',8.1)
    p.text(156.8,33.7,'15 val.',8.1,'center')
    p.text(177,33.7,'35 test',8.1,'right')
    p.text(126.5,39.1,'Train with perturbed cluster centers.',8.3)
    return p


def gallery():
    p = Plate(65)
    meta = json.loads((INPUT/'gallery_values.json').read_text(encoding='utf-8'))
    for k,(x,y,label) in enumerate([(1,2.55,'YOLO11m, clean frame'),
                  (91,2.55,'Estimated depth'),(1,35.6,'YOLO11m, stress test'),
                  (91,35.6,'RT-DETR-L, stress test')]):
        tag = 'abcd'[k]
        p.panel(x,tag,label,y)
        p.photo(x,y+2.9,86,f'x{13+k}.png')
        if k>1:
            d = meta[tag]
            val = (r'$\beta$ = '+f"{d['fog_beta']:.3f} "+r'm$^{-1}$'+
                    f"     Visibility = {d['visibility_score']:.3f}")
            p.text(x+86,y,val,8.15,'right')
    # The input detector images are untouched raster outputs. The depth legend
    # reproduces the original turbo normalization, in metres.
    d = meta['depth_m']
    p.text(131,2.55,'3 m',8.1,'right')
    cb = mpl.colorbar.ColorbarBase(p.ax(132.5,1.55,35,2.1),
              cmap=mpl.colormaps[d['cmap']],norm=Normalize(d['vmin'],d['vmax']),
              orientation='horizontal',ticks=[])
    cb.outline.set_linewidth(.38)
    cb.solids.set_rasterized(True)
    p.text(177,2.55,'65 m',8.1,'right')
    return p


def convergence():
    p = Plate(64)
    a, b = p.ax(14.8,7.2,88.2,39.5), p.ax(125,7.2,49.6,39.5)
    p.panel(1,'a','Feasible hypervolume')
    p.panel(109.4,'b','Paired differences at 180 evaluations')
    runs = read(1)['runs']
    for i,key in enumerate(reversed(METHOD)):
        label,c,fill,sym,ls = METHOD[key]
        rr = runs[key]
        x = np.asarray(rr[0]['eval_steps'])
        assert all(np.array_equal(x,row['eval_steps']) for row in rr)
        m = col(rr,'hv_history')
        y = m.mean(0)
        band = t.ppf(.975,len(rr)-1)*m.std(0,ddof=1)/np.sqrt(len(rr))
        if key in (PA,SE):
            a.fill_between(x,y-band,y+band,color=fill,alpha=.22,linewidth=0)
        # Identical early observations: alternate marker locations along the curves.
        a.plot(x,y,color=c,ls=ls,lw=1.38 if key in (PA,SE) else 1.02,
               marker=sym,ms=3.85,mfc=fill,mec=c,mew=.65,markevery=(2+i%3,3),
               clip_on=False,zorder=2+.1*i)
    scale(a,'x',np.arange(0,181,30),'Scenario evaluations')
    scale(a,'y',np.arange(1.2,3.61,.4),'Mean feasible HV')
    by_id = lambda k:{r['seed']:r['hv_final'] for r in runs[k]}
    u,v = by_id(PA),by_id(SE)
    assert u.keys()==v.keys()
    ids = sorted(u)
    dif = np.array([u[s]-v[s] for s in ids])
    b.axvline(0,color=INK,lw=.65,zorder=1)
    for j,g in enumerate(dif):
        co,fc,mark = (RED,ROSE,'o') if g>0 else (BLUE,SKY,'s')
        b.hlines(j,0,g,colors=co,linewidth=1.2)
        b.plot(g,j,marker=mark,color=co,mfc=fc,ms=4,mew=.75)
    b.set_yticks(np.arange(len(ids)),ids)
    b.set_ylim(len(ids)-.5,-.5)
    b.set_ylabel('Seed')
    b.tick_params(axis='y',length=0,pad=2.5)
    b.spines['left'].set_visible(False)
    scale(b,'x',np.linspace(-.2,.4,7),'Final HV difference',minor=False,
          labels=['−0.2','−0.1','0','0.1','0.2','0.3','0.4'])
    p.legend([handle(style,3.75) for style in METHOD.values()],89,61.3,handlelength=2.2)
    return p


def strip(a, row, vals, c, fill, span=False):
    """Place coincident markers in different vertical slots in physical space.

    The horizontal position is the original measurement. A diamond is reserved
    for the mean. Draw at most one marker in any slot of a local neighborhood.
    """
    x = np.asarray(vals)
    dx = abs(np.diff(a.get_xlim())[0])/(a.bbox.width/a.figure.dpi*72)
    dy = abs(np.diff(a.get_ylim())[0])/(a.bbox.height/a.figure.dpi*72)
    mid = x.mean()
    if span:
        a.hlines(row, x.min(), x.max(), colors=c, lw=.95,zorder=1)
    pitch = 3.65 if span else 4.25
    radius = 1.45 if span else 1.65
    used = [(mid,0.)]
    for i in np.argsort(abs(x-mid),kind='stable'):
        t = x[i]
        best = None
        for j in (0,-1,1,-1.35,1.35,-2,2,-2.35,2.35,-3,3,-3.35,3.35):
            if all(((u-t)/dx)**2 + ((k-j)*pitch)**2 >= (1.32*pitch if m==0 else .99*pitch)**2
                   for m,(u,k) in enumerate(used)):
                best = j
                break
        assert best is not None and abs(best*pitch*dy)<.46, (best,t,used)
        used.append((t,best))
        a.plot(t,row+best*pitch*dy,'o',mfc='white',mew=.72,mec=c,ms=radius*2,zorder=3)
    a.plot(mid,row,'D',ms=4.7,mew=.62,mec=c,mfc=fill,zorder=4)


def ablation():
    p = Plate(46)
    data=read(4)['stage1_ablation']
    order = ['PA-SAMIS (Full)','w/o Matérn ARD Prior','w/o Uncertainty Acq.','w/o SOTIF Constraint']
    names = ['Full model',r'SE-GP, learned $f_2$','Mean-only objectives','No search constraints']
    for i,(x,ttl,k,m,ticks) in enumerate([
        (35,'Feasible HV','hv_sotif',1,np.linspace(3.1,3.5,5)),
        (84,'Feasible scenarios (%)','sotif_feas_rate',100,[0,25,50,75,100]),
        (133,'Valid failures (%)','sotif_fdr',100,[0,25,50,75,100])]):
        a = p.ax(x,6,41.4,33.4)
        p.panel(x-1,'abc'[i],ttl)
        rows_axis(a,4,names if not i else None)
        scale(a,'x',ticks)
        for j,key in enumerate(order):
            c,f = (RED,ROSE) if j==0 else (BLUE,SKY)
            strip(a,j,col(data[key],k)*m,c,f,span=True)
    return p


def risk():
    p = Plate(60)
    exp = read(2)
    runs = exp['runs']
    methods = ['Crude MC','Single-Gaussian CE-IS','Vanilla MM-CE-IS','PA-MM-CE-AIS (Ours)']
    labels = ['Crude MC','Single CE-IS','Mixture CE-IS','PA-MM-CE-AIS']
    p.panel(26,'a','Failure probability')
    p.panel(96,'b','Variance ratio')
    p.panel(137,'c','Effective sample size')
    a,b,d = p.ax(26,6.8,63.5,41.4),p.ax(96,6.8,34.1,41.4),p.ax(137,6.8,37.6,41.4)
    for q in (a,b,d):
        rows_axis(q,4,labels if q==a else None)
    scale(a,'x',[0,1,2,3,4],'Estimate (%)')
    scale(b,'x',[0,1,2,3,4],r'Ratio $R$')
    scale(d,'x',[0,5,10,15,20,25],r'Median $\mathrm{ESS}_{\rm fail}$')
    r = exp['ref_cmc']
    mid,err = 100*r['p_fail_hat'],196*r['std_err']
    a.axvspan(mid-err,mid+err,facecolor='#E8ECF3',zorder=-1)
    a.axvline(mid,lw=.82,color=GRAY,ls=(0,(3,2)),zorder=1)
    b.axvline(1,lw=.65,color=GRAY,ls=(0,(3,2)),zorder=1)
    med_mc = np.median(col(runs[methods[0]],'std_err')**2)
    for j,key in enumerate(methods):
        rr = runs[key]
        c,fc = (RED,ROSE) if j==3 else (BLUE,SKY)
        strip(a,j,col(rr,'p_fail_hat')*100,c,fc)
        ratio = med_mc/np.median(col(rr,'std_err')**2)
        ess = np.median(col(rr,'ess_fail'))
        for ax,val,label in ((b,ratio,f'{ratio:.2f}'),(d,ess,f'{ess:.1f}')):
            ax.barh(j,val,height=.46,fc=fc,ec=c,lw=.7,zorder=2)
            ax.annotate(label,(val,j),xytext=(3,0),textcoords='offset points',
                        va='center',size=8.1)
    return p


def detector():
    p=Plate(61.5)
    data = read(6)
    d = data['_protocol']['guided_minus_random_bootstrap']
    styles = {'Clean Pretrained': ('Pretrained','#536176','#A9B4C7','o','-'),
              'Uniform-Robo Fine-Tune': ('Single-axis',GOLD,SAND,'^','-'),
              'Random-Aug Fine-Tune': ('Random',BLUE,SKY,'s','-'),
              'PA-SAMIS Guided (Ours)': ('Guided',RED,ROSE,'D','-')}
    conditions = ['clean','stress','unused_pooled']
    p.panel(17.5,'a','Localization on 35 frames')
    p.panel(75,'b','Guided minus random')
    p.panel(129,'c','Risk on 3 test frames')
    a,b,c = p.ax(17.5,7,50,36.5),p.ax(75,7,45,36.5),p.ax(131,7,44,36.5)
    rows_axis(a,3,['Clean','Replay','Unused\ncenters'])
    rows_axis(b,3)
    scale(a,'x',[20,35,50,65,80],'Localization F1 (%)')
    scale(b,'x',[-4,0,4,8,12],'F1 difference (pp)')
    b.axvline(0,ls=(0,(3,2)),color=GRAY,lw=.7,zorder=1)
    for j,k in enumerate(conditions):
        g = d[k]['diff_pp']
        lo,hi = d[k]['ci95_low_pp'],d[k]['ci95_high_pp']
        b.errorbar(g,j+.095,xerr=[[g-lo],[hi-g]],fmt='D',ms=4.55,
                   mfc=ROSE,mec=RED,mew=.9,color=RED,lw=1.15,capsize=2.5,clip_on=False)
        b.annotate(f'{g:+.2f}',(g,j+.095),xytext=(0,5.3),textcoords='offset points',
                   size=8.2,ha='center',color=INK,bbox=dict(ec='none',fc='white',pad=.2))
    scale(c,'x',[0,8,16,24,32],'Failure probability (%)')
    c.set_ylim(3.5,-.5)
    c.set_yticks([])
    c.spines['left'].set_visible(False)
    for i,(key,(name,colr,face,mkr,_)) in enumerate(styles.items()):
        rr = data[key]
        vals = [100*rr[k]['f1'] for k in conditions]
        a.plot(vals,np.arange(3)+(i-1.5)*.19,ls='none',marker=mkr,mfc=face,
               mec=colr,mew=.8,ms=4.1,clip_on=False)
        y = rr['p_fail_mean']*100
        e = rr['p_fail_se_pooled']*196
        c.barh(i,y,height=.40,fc=face,ec=colr,lw=.7)
        c.errorbar(y,i,xerr=e,color=INK,fmt='none',lw=.9,capsize=2,mew=.8)
        c.text(.18,i-.26,name,ha='left',va='bottom',fontsize=7.95)
        c.text(31.9,i-.26,f'{y:.2f}',ha='right',va='bottom',fontsize=7.95)
    p.legend([handle(s,4.3,False) for s in styles.values()],89,58.5,handlelength=1.1)
    return p


def sobol():
    p = Plate(82)
    data = read(3)
    models = [k for k in data if not k.startswith('_')]
    names = [a.split(' (')[0] for a in models]
    labels = ['Fog density', 'Airlight', 'Rain density', 'Rain angle',
              r'Illumination $\gamma$', 'Glare x', 'Glare y', 'Glare intensity',
              'Motion blur', 'Sensor noise','Occluder x offset','Occluder y offset',
              'Occlusion fraction','Contrast shift','Ego speed','Target deceleration']
    cm = LinearSegmentedColormap.from_list('effect', ['#F5F8FE','#C0D3F2','#7B9FD6','#335BA4','#1F3A76'])
    norm = Normalize(0,.9)
    for i,(field,title) in enumerate([('swpf_ST','Perception loss (SWPF)'),
                                      ('picr_ST','Braking-risk proxy (PICR)')]):
        x0 = 31.2 + i*65.6
        p.panel(x0,'ab'[i],title)
        a = p.ax(x0,11,62.6,70.1)
        mat = np.column_stack([data[k]['sobol'][field] for k in models])
        assert mat.shape==(16,3) and mat.min()>=0 and mat.max()<=.9
        # Draw individual vector cells. Use a single normalization in both panels.
        for r,j in np.ndindex(mat.shape):
            v = mat[r,j]
            a.add_patch(Rectangle((j,r),1,1,fc=cm(norm(v)),ec='white',lw=.52))
            a.text(j+.5,r+.5,f'{v:.2f}',ha='center',va='center',size=8.2,
                   color='white' if v>.54 else '#0C1322',weight='bold' if r in (8,14) else 'normal')
        a.set(xlim=(0,3),ylim=(16,0))
        a.set_axis_off()
        for j,lab in enumerate(names):
            p.text(x0+(j+.5)*62.6/3,8.05,lab,8.25,'center')
        if not i:
            for j,lab in enumerate(labels):
                p.text(x0-1.85,11+(j+.5)*70.1/16, lab,8.2,'right',j in (8,14))
        for sep in [4,10,14]:
            a.axhline(sep,lw=.55,color='#9AABBF')
    p.text(166.7,7.8,r'$S_{Ti}$',9.2,'center')
    cb = mpl.colorbar.ColorbarBase(p.ax(163.7,12.4,3.9,67.2),norm=norm,cmap=cm,
                        ticks=np.linspace(0,.9,7),format='%.2f')
    cb.outline.set_linewidth(.48)
    cb.ax.tick_params(length=2.5, width=.54, direction='in',labelsize=8.05,pad=2.2)
    return p


def pareto():
    p = Plate(61)
    runs = read(1)['runs']
    a,b = p.ax(13,8.5,71,36),p.ax(103,8.5,71,36)
    p.panel(1,'a','Departure from the prior')
    p.panel(91,'b','Perception and braking')
    keys = [PA,SE,RF,NS]
    markers = []
    for key in reversed(keys):
        name,co,face,mk,_ = METHOD[key]
        pts = np.vstack([r['pareto_F'] for r in runs[key][:3]])
        swpf,f2,picr = -pts[:,0],pts[:,1],-pts[:,2]
        # Draw larger hollow comparators before the small filled circles.
        fill = face if key==PA else 'none'
        size = {PA:3.6,SE:4.9,NS:4.0,RF:5.1}[key]
        markers.append(handle((name,co,fill,mk,'-'),size,False))
        for ax,x,y in ((a,f2,swpf),(b,swpf,picr)):
            ax.scatter(x,y,marker=mk,s=size**2,lw=.74,edgecolors=co,
                       facecolors=fill,alpha=.88,clip_on=False)
    scale(a,'x',[0,.8,1.6,2.4,3.2],r'Prior departure $f_2$')
    scale(a,'y',np.arange(.4,1.01,.15),'SWPF')
    scale(b,'x',np.arange(.4,1.01,.15),'Perception loss (SWPF)')
    scale(b,'y',np.arange(.6,1.01,.1),'PICR')
    p.legend(markers[::-1],89,58.3,handlelength=1.2)
    return p


def sensitivity():
    p = Plate(57)
    data=read(5)
    a,b,c,d = [p.ax(x,7.8,w,32.6) for x,w in [(9,30),(50,30),(90,28),(130,44.3)]]
    for x,lab,ttl in [(1,'a',r'Mean SE ($\times 10^{-3}$)'),(43,'b',r'Mean $W_{\max}$'),
                       (84,'c',r'Mean SE ($\times 10^{-3}$)'),(123,'d','Feasible HV')]:
        p.panel(x,lab,ttl)
    sweep = data['alpha_sweep']
    keys = sorted(sweep,key=float)
    alpha = np.array(keys,float)
    means = np.asarray([col(sweep[k],'std_err').mean() for k in keys])*1000
    maxima = [col(sweep[k],'max_weight').mean() for k in keys]
    for ax,vals,co,face,sym,style in [(a,means,RED,ROSE,'o','-'),(b,maxima,BLUE,SKY,'s','--')]:
        ax.plot(alpha,vals,marker=sym,mfc=face,mec=co,color=co,ls=style,ms=4,
                lw=1.15,mew=.8,clip_on=False)
        scale(ax,'x',[0,.1,.2,.3,.4],r'Defensive weight $\alpha_0$',labels=['0','0.1','0.2','0.3','0.4'])
    scale(a,'y',range(0,9,2))
    scale(b,'y',range(0,81,20))
    sweep=data['m_sweep']
    keys=sorted(sweep,key=int)
    m = np.array(keys,int)
    vals = np.array([col(sweep[k],'std_err') for k in keys])*1000
    c.errorbar(m,vals.mean(1),yerr=vals.std(1,ddof=1),fmt='o-',ms=4,
                mfc=ROSE,mec=RED,color=RED,capsize=2.4,lw=1.12,mew=.8,clip_on=False)
    scale(c,'x',[0,1,2,3,4,5,6],r'Components $M$',minor=False)
    scale(c,'y',range(0,9,2))
    sweep=data['dim_scaling']
    keys=sorted(sweep,key=int)
    n = np.arange(len(keys))
    lines=[]
    for j,k in enumerate([PA,SE,NS]):
        name,co,fc,sym,ls = METHOD[k]
        v = np.array([sweep[dim][k] for dim in keys])
        d.errorbar(n+(j-1)*.116,v.mean(1),yerr=v.std(1,ddof=1),ls=ls,marker=sym,
                   ms=3.9,mec=co,mfc=fc,color=co,capsize=2.2,elinewidth=.8,lw=1.05,mew=.8)
        lines.append(handle(METHOD[k],3.7))
    d.set(xlim=(-.33,2.33),xticks=n,xticklabels=keys,xlabel=r'Active dimensions $d$')
    scale(d,'y',[1.5,2.0,2.5,3.0,3.5,4.0])
    p.legend(lines,121,54.3,handlelength=2)
    return p


# Manuscript numbers 1...9 are independent of the legacy filenames.
ORDER = [(0,workflow),(1,gallery),(2,convergence),(6,ablation),(8,detector),
         (4,risk),(5,sobol),(3,pareto),(7,sensitivity)]


def plot_all(numbers=None, formats=('pdf','svg','png'), dpi=DPI):
    with mpl.rc_context(STYLE):
        for number,(file_no,fn) in enumerate(ORDER,1):
            if not numbers or number in numbers:
                fn().save(file_no,formats,dpi)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fig',nargs='+',type=int,choices=range(1,10),help='Paper figure numbers, 1 to 9')
    parser.add_argument('--format',nargs='+',choices=('pdf','png','svg'),default=['pdf','svg','png'])
    parser.add_argument('--dpi',type=int,default=DPI)
    args=parser.parse_args()
    plot_all(args.fig,args.format,args.dpi)

