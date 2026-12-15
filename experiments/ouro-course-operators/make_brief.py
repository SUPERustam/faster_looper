"""Build the two-page report from the actual paired comparisons and vector chart.
Requires reportlab and pypdf. No external files or images are fetched.
"""
import csv
import io
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader, PdfWriter, Transformation

ROOT=Path(__file__).resolve().parent
W,H=A4
L=(W-486)/2
R=W-L
ink='#142D3A'; muted='#445C68'; blue='#075B87'; teal='#006758'; pale='#E7F5F0';rule='#CBD9DD'
paper='#FFFFFF'
buf=io.BytesIO()
c=canvas.Canvas(buf,pagesize=A4,invariant=1)
normal='Helvetica'
bold='Helvetica-Bold'
for fontroot,plain,heavy in [
 ('/System/Library/Fonts/Supplemental','Arial.ttf','Arial Bold.ttf'),
 ('/usr/share/fonts/truetype/liberation2','LiberationSans-Regular.ttf','LiberationSans-Bold.ttf'),
 ('/usr/share/fonts/truetype/dejavu','DejaVuSans.ttf','DejaVuSans-Bold.ttf')]:
    p=Path(fontroot)
    if (p/plain).is_file() and (p/heavy).is_file():
        pdfmetrics.registerFont(TTFont('StudySans',str(p/plain)))
        pdfmetrics.registerFont(TTFont('StudyBold',str(p/heavy)))
        normal,bold='StudySans','StudyBold'
        break

def read(name):
    with open(ROOT/name,encoding='utf-8') as f:
        return list(csv.DictReader(f))

rank=read('Ranking.csv')
effects=read('Five-methods.csv')
quality=read('Quality.csv')
impl=read('Implementations.csv')
labels={'margin':'LDL rounding','isotropic':'Rank-128 residual','rivals':'Two-sided gap projection',
        'direct':'Prefix kernel ridge','leverage':'Vocabulary leverage'}
ctrl={'nearest':'Nearest INT8','full':'Full ridge','isotropic':'Rank-128 residual','vote':'Kernel vote','mass':'Probability mass'}
assert len(rank)==5 and len(effects)==90
assert sum(int(x['fallbacks'])+int(x['step_fallbacks']) for x in impl)==0
for q in quality:
    if q['arm']!='native':
        for mode in ('teacher','greedy'):
            assert all(int(q[mode+'_'+k])==0 for k in ('id_changes','kv_word_changes','logit_word_changes','fallback_count'))
pooled=next(x for x in quality if x['arm']=='native' and x['batch']=='all')
def txt(x,y,s,size=10,font=normal,color=ink,align='left',limit=0):
    width=pdfmetrics.stringWidth(s,font,size)
    if limit:assert width<=limit+.5,(s,width,limit)
    start=x-width if align=='right' else x
    assert start>=15 and start+width<=W-15 and 8<=y<H,(x,y,s)
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(start,H-y,s)
    return width
def para(y,s,size=10.4,height=14,x=L,width=486,color=muted,lines=3):
    current=''
    rows=[]
    for item in s.split():
        trial=(current+' '+item).strip()
        if pdfmetrics.stringWidth(trial,normal,size)>width:
            rows.append(current)
            current=item
        else:
            current=trial
    if current:rows.append(current)
    assert len(rows)<=lines,(rows,lines)
    for i,line in enumerate(rows):
        txt(x,y+i*height,line,size,normal,color,limit=width)
    return y+(len(rows)-1)*height
def line(y,col=rule,w=.6,x=L,to=R):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w);c.line(x,H-y,to,H-y)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color)); c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def href(x,y,label,url,sz=9):
    w=txt(x,y,label,sz,bold,blue)
    line(y+1.6,blue,.45,x,x+w)
    c.linkURL(url,(x,H-y-3,x+w,H-y+sz),relative=0,thickness=0)
    return x+w
def header(n,topic):
    box(L,34,11,11,teal)
    txt(L+18,43,'OURO-1.4B    /    '+topic,8.5,bold,teal)
    txt(R,43,'NLA 2026     /     15 DEC 2026',8.5,bold,muted,'right')
    line(57)
    line(792)
    txt(L,810,'Four-pass inference     /     JH H100     /     32 generated tokens per row',8.5,normal,muted)
    txt(R,810,str(n)+'  /  2',8.6,bold,ink,'right')
def pct(x,signed=False):
    return (f'{float(x):+.2f}' if signed else f'{float(x):.2f}')+'%'

header(1,'DECODE LATENCY')
txt(L,93,'Four passes, five numerical ideas',26,bold,ink,limit=486)
best=rank[0]
head=labels[best['arm']]
lo=float(best['request_vs_original_low']); hi=float(best['request_vs_original_high'])
assert min(float(x['request_vs_original_pct']) for x in rank)>0
paired=[r for r in effects if r['contrast']=='ablation' and r['endpoint']=='full_request']
assert len(paired)==15 and all(float(x['pct_low'])<=0<=float(x['pct_high']) for x in paired)
para(117,f"{head} led with {pct(best['request_vs_original_pct'])} less request time than original Ouro "
    f"(95% interval {lo:.2f}% to {hi:.2f}%). "
    f"Its saving versus {ctrl[best['control']]} was {pct(best['request_vs_ablation_pct'],True)} "
    f"({pct(best['request_vs_ablation_low'])} to {pct(best['request_vs_ablation_high'])}). "
    "All 15 intervals against matched controls included zero. Most of the gain appears to come from the shared decoder.",10.7,14.4,lines=3)
line(163,ink,.9)
txt(L,182,'REQUEST TIME SAVED',9,bold,teal)
txt(R,182,'Positive values mean faster',9,normal,muted,'right')
# The chart is merged as a vector PDF at its original 6.75 inch width.
charttop=196
para(461,'Whiskers show pointwise 95% intervals for paired medians from 20,000 prompt-group resamples. Short singleton prompts cover only three articles. Panel scales differ.',9.3,12.5,lines=2)
line(490)
txt(L,509,'DECODE TIME PER STEP IN MS',9,bold,teal)
txt(R,509,'Ranked by mean request saving',9,normal,muted,'right')
col=[L,L+160,L+310,L+397,R]
for i,t in enumerate(('Numerical method','Matched control','1 × 512','1 × 8192','4 × 512')):
    txt(col[i],530,t,9.3,bold,muted,'left' if i<=1 else 'right')
line(537)
for i,r in enumerate(rank):
    y=553+i*22
    if i==0:box(L-3,y-13,492,20,pale)
    txt(L,y,str(i+1)+'.  '+labels[r['arm']],9.8,bold if i==0 else normal,ink,limit=155)
    txt(col[1],y,ctrl[r['control']],9.5,normal,muted,limit=102)
    for j,(b,ctx) in enumerate(((1,512),(1,8192),(4,512))):
        val=next(float(item['step_ms']) for item in impl if item['arm']==r['arm']
                 and int(item['batch'])==b and int(item['context'])==ctx)
        txt(col[j+2],y,f"{val:.3f}",10,bold if i==0 else normal,teal if i==0 else ink,'right',63)
line(651)
para(667,'A step advances the whole batch. The separate step measurement synchronizes after prefill. Rankings weight the three workloads equally. Both cohorts include original Ouro and Fused. Close ranks are descriptive.',9.3,12.6,lines=2)
box(L-3,699,492,69,'#F0F5F7')
txt(L+9,717,'QUALITY ON HELD-OUT WIKITEXT-2',8.9,bold,teal)
para(735,f"All five matched the original on {int(pooled['positions']):,} scored positions and all greedy outputs. "
     f"Accuracy was {100*float(pooled['accuracy']):.2f}% and perplexity was {float(pooled['perplexity']):.4f}. "
     "Logits and live KV matched. No timed request fell back.",9.6,12.5,L+9,465,ink,3)
c.showPage()

header(2,'PRIOR ART')
txt(L,93,'Where originality is plausible',26,bold,ink,limit=486)
para(118,"The numerical algorithms are established. What might be new is how they use repeated Ouro states for provisional token choices. The literature check cannot establish priority.",10.7,14.4,lines=3)
txt(L,166,'NUMERICAL CHOICE AND CLOSEST PRECEDENT',9,bold,teal)
txt(R,166,'Links open primary sources',8.8,normal,muted,'right')
blocks={
 'margin':("Use depth and small early score gaps to weight the Gram matrix for INT8 draft rounding. Feedback rounding and acceptance-sensitive quantization both have prior art. The calibration rule may be distinctive.",
           [('QuIP','2307.13304'),('LoopQuant','2610.16368'),('OPQSpec','2612.16478')]),
 'isotropic':("Estimate the pass-three to pass-four state change using reduced-rank ridge regression. Add half of it to provisional predictions. Earlier Ouro experiments already used related regression drafts, so originality is limited.",
           [('Reduced rank ridge','https://doi.org/10.1002/sam.10138'),('Tuned Lens','2303.08112')]),
 'rivals':("Give more weight to directions that separate the two leading final tokens. Two-sided weighting by decision margins already exists. The distinction here is forecasting recurrent state changes for a draft.",
           [('Fisher-weighted SVD','2207.00112'),('OQER','2612.20204')]),
 'direct':("Fit a regularized kernel on 64 pairs of early and final states from each prompt. The use of these exact pairs for a local depth correction is potentially distinctive. The solve and prefix reuse are established.",
           [('Kernel Ridge Attention','2611.23896'),('HyFlash','2611.07263'),('LoopAhead','2610.21594')]),
 'leverage':("Keep half the vocabulary by leverage in the singular space of square-root early probabilities. The specific selection statistic could distinguish the application. Reducing the draft vocabulary is established.",
           [('Leverage scores','https://jmlr.csail.mit.edu/papers/v13/drineas12a.html'),
            ('FR-Spec','https://aclanthology.org/2025.acl-long.198/'),('SlimSpec','2605.10453')])}
for i,r in enumerate(rank):
    top=179+i*90
    line(top)
    txt(L,top+18,f"{i+1:02d}",10.5,bold,teal)
    txt(L+23,top+18,labels[r['arm']],12,bold,ink)
    msg,refs=blocks[r['arm']]
    para(top+35,msg,9.8,12.5,L+23,463,muted,3)
    x=L+23
    for label,link in refs:
        x=href(x,top+77,label,link if link.startswith('https') else 'https://arxiv.org/abs/'+link,8.8)+15
        assert x<=R+16
line(633,ink,.9)
txt(L,655,'WHAT THE COMPARISON ADDS',9,bold,teal)
para(674,"Earlier work already speculates from intermediate passes and reuses shared weights. Here one verifier tests five interventions with paired mathematical controls, both reference decoders and cache checks. A speedup against original Ouro alone cannot establish that the mathematics saved time.",10.2,13.4,lines=4)
x=href(L,727,'LoopSpec','https://arxiv.org/abs/2609.17184')
x=href(x+14,727,'WaveFront Decoding','https://arxiv.org/abs/2609.23033')
href(x+14,727,'NLA course','https://github.com/G-Ryzhakov/NLA2026/tree/f3d007405743c90ece9bf6791bcd01d41f379190/lectures')
para(752,"The accompanying Results, Costs and Novelty notes give workload intervals, setup costs, fallback tests, links to earlier experiments and the limits of this search. The BF16 agreement applies to these inputs and this stack.",9.3,12.5,lines=3)
c.showPage()
c.save()
buf.seek(0)
pages=PdfReader(buf)
fig=PdfReader(ROOT/'figs'/'request-savings.pdf').pages[0]
assert abs(float(fig.mediabox.width)-486)<.25
bottom=H-charttop-float(fig.mediabox.height)
assert bottom>H-450
pdf=PdfWriter()
pdf.add_metadata({'/Title':'Ouro-1.4B | Five numerical ideas for verified decoding',
                  '/Subject':'Paired H100 measurements and provisional novelty assessment'})
for page in pages.pages:
    pdf.add_page(page)
pdf.pages[0].merge_transformed_page(fig,Transformation().translate(L,bottom))
pdf.add_outline_item(title='Paired H100 comparisons',page_number=0)
pdf.add_outline_item(title='Prior art and interpretation',page_number=1)
p=ROOT/'Ouro-five-ideas.pdf'
with p.open('wb') as fobj:pdf.write(fobj)
r=PdfReader(p)
assert len(r.pages)==2
assert all(labels[x['arm']] in r.pages[1].extract_text() for x in rank)
assert len(r.pages[1]['/Annots'])>=13
print('Verified',p.name,len(r.pages),'pages,',len(r.pages[1]['/Annots']),'source links.')
