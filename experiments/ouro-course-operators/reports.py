"""Regenerate the paired results and cost reports from the frozen evidence.
Usage from a working copy of the study directory: python3 -B reports.py .
Requires the CSV tables from generate_tables.py and analyze_final.py.
"""
from pathlib import Path
import math,csv,sys,json,statistics,collections
P=Path(sys.argv[1])
def read(name):
    with open(P/name,encoding='utf-8') as f:return list(csv.DictReader(f))
def md(row):
    return '| '+' | '.join(str(c) for c in row)+' |'
def tab(cols,rows,fix=1):
    return '\n'.join([md(cols),md([':---']*fix+['---:']*(len(cols)-fix))]+[md(r) for r in rows])
names={'native':'Original four passes','incumbent':'Fused','nearest':'Nearest INT8',
       'margin':'LDL rounding','isotropic':'Rank-128 residual','rivals':'Two-sided gap projection',
       'direct':'Prefix kernel ridge','leverage':'Vocabulary leverage','full':'Full ridge',
       'mass':'Probability mass','frequency':'Frequency','vote':'Kernel vote'}
titles={'A':'LDL and rank methods','B':'Vocabulary and prefix methods'}
rank=read('Ranking.csv')
effects=read('Five-methods.csv')
impl=read('Implementations.csv')
setup=read('Setup.csv')
work=read('Ablation-work.csv')
qa=read('Quality.csv')
reg=json.loads((P/'Registry.json').read_text())
def result(key):
    return json.loads((P/'evidence'/reg[key]['run']/'result.json').read_text())
def run(key):
    return 'evidence/'+reg[key]['run']+'/result.json'
def shape(x):return x['batch']+'×'+x['context']
shapes=('1×512','1×8192','4×512')
def select(arm,coh,work,rows=impl):
    return next(x for x in rows if x['arm']==arm and x['cohort']==coh and shape(x)==work)
fx={(x['arm'],x['contrast'],x['endpoint'],shape(x)):x for x in effects}
req='full_request'
step='decode_step'
def effect(arm,contrast,work,target=req):
    return fx[arm,contrast,target,work]
def f(v,n=2):
    if v in ('',None):return '—'
    return f'{float(v):.{n}f}'.replace('-','−')
def sign(v,n=3):
    return f'{float(v):+.{n}f}'.replace('-','−')
def ci(s,p='paired_pct_saved',a='pct_low',b='pct_high',digits=2):
    return f(s[p],digits)+' ['+f(s[a],digits)+', '+f(s[b],digits)+']'
def center(r,contrast):
    p='request_vs_'+contrast
    return ci(r,p+'_pct',p+'_low',p+'_high',3)
def record(s):
    return [names[s['arm']],*[f(s[col],precision) for col,precision in [('request_ms',2),('request_p95_ms',2),
        ('step_ms',3),('split_prefill_ms',2),('request_pct_vs_native',3),('request_pct_vs_incumbent',3)]]]
def summary():
    rows=[]
    for r in rank:
        m=r['arm']
        rows.append([r['rank'],names[m],names[r['control']],center(r,'original'),center(r,'ablation'),center(r,'optimized')])
    return tab(['Rank','Numerical method','Matched control','vs original %','vs control %','vs Fused %'],rows,3)
def paired(row,shape_,endpoint):
    k=row['arm']; a=effect(k,'original',shape_,endpoint); b=effect(k,'ablation',shape_,endpoint)
    c=effect(k,'optimized',shape_,endpoint)
    return [names[k],shape_,f(a['arm_median_ms'],3),f(a['reference_median_ms'],3),f(b['reference_median_ms'],3),
            ci(a,digits=3),ci(b,digits=3),ci(c,digits=3)]
def make_results():
    doc=['# Paired results on the frozen test panels',
    'Positive means faster in all saving columns. Times are synchronized wall-clock milliseconds. Brackets give pointwise 95% bootstrap intervals. The full request includes prefill, 32 generated tokens per row, verification, any corrections or cache repair, and transferring the final token IDs to the host. A step advances the whole batch. Timings use pretokenized device inputs.',
    '## Ranking by request time saved against original Ouro',
    'Values are percentages saved relative to the named reference, with equal weight on the three workload medians. A candidate can be much faster than original Ouro while adding little to the optimized decoder. Only the comparison with its own control isolates the named numerical choice. The two cohorts have separately timed originals. The rank is descriptive, especially for overlapping intervals.',
    summary(),
    'See the [workload comparison chart](figs/request-savings.pdf) for paired uncertainty and [Five-methods.csv](Five-methods.csv) for the numerical source.',
    '## Absolute times and paired effects',
    'The original and own-control times in each row are the medians in the same seven-arm comparison. Paired percentage changes use the median of individual ratios. A ratio computed from the displayed medians can differ. The full [contrast table](Five-methods.csv) adds absolute paired differences in ms, speed ratios, sensitivity intervals and win counts.']
    cols=['Idea','Shape','Idea ms','Original ms','Control ms','vs original %','vs control %','vs Fused %']
    for title,e in [('Full request',req),('Decode step',step)]:
        doc+=['### '+title,tab(cols,[paired(r,h,e) for r in rank for h in shapes],2)]
    doc+=['## What changed when the numerical ingredient was enabled?',
          'The table uses once-per-group counts from the uninterrupted requests. Both repeated orders must report identical work. For singletons the main count is complete stack sweeps. For batches it is row-restoration events. The second count is speculative revisions. Every pair reads candidate / control. No comparison crosses cohorts. A smaller count does not guarantee a shorter request.']
    data=[]
    for row in rank:
        for h in shapes:
            k=row['arm']
            s=next(x for x in work if x['arm']==k and shape(x)==h)
            ctr='restores' if h=='4×512' else 'waves'
            data.append([names[k],h,ctr,s[ctr+'_candidate']+' / '+s[ctr+'_control'],
                         s['revisions_candidate']+' / '+s['revisions_control'],
                         s['unchanged_counter_groups']+' / '+s['groups'],f(s['median_pct_unchanged_counts'],3)])
    doc+=[tab(['Method','Shape','Counter','Events','Revisions','Both unchanged','Saving in unchanged groups %'],data,3),
          'The final column conditions on observed work and is exploratory. Identical counts can hide different branches or memory access. It cannot identify a causal kernel effect.',
          '## Sensitivity to ordering, group dependence and multiple comparisons',
          'For each method and shape, the second column of estimates uses the average of each arm’s two timings within a group before taking a median of paired percentages. The primary analysis retains both opposite-order observations. The omitted-article range drops every group touching the same article, then repeats over articles. The last interval uses 50,000 resamples and Bonferroni tail probabilities for 15 method-by-workload comparisons. The step, control, Fused and original families are considered separately.']
    vals=[]
    for row in rank:
        for h in shapes:
            s=effect(row['arm'],'ablation',h)
            vals.append([names[row['arm']],h,sign(s['paired_pct_saved']),sign(s['order_balanced_pct_saved']),
                         sign(s['leave_article_min'])+' to '+sign(s['leave_article_max']),
                         '['+f(s['family15_lo'],3)+', '+f(s['family15_hi'],3)+']',s['family15_verdict']])
    doc+=[tab(['Method','Shape','vs control %','Balanced %','Omit one article %','Adjusted interval %','Evidence'],vals,2),
         'For each method the following shape sensitivity drops one workload at a time. The family intervals below use five comparisons of equally weighted means. They are approximate and conditional on this host and these prompt populations. See [Ranking.csv](Ranking.csv) for the corresponding statistics on both endpoints.',
         tab(['Method','Original if a shape is omitted %','Own control if omitted %','Own control adjusted mean interval %'],
             [[names[x['arm']],f(x['request_vs_original_leave_shape_min'],3)+' to '+f(x['request_vs_original_leave_shape_max'],3),
               f(x['request_vs_ablation_leave_shape_min'],3)+' to '+f(x['request_vs_ablation_leave_shape_max'],3),
               '['+f(x['request_vs_ablation_family5_low'],3)+', '+f(x['request_vs_ablation_family5_high'],3)+']'] for x in rank]),
         '### How concentrated are the prompts?',
         'The 196 rows have distinct offsets in one shuffled test stream from 57 articles. The short singleton panel draws 35 windows from only three articles, one of which touches 18 groups. Its bootstrap reflects prompt-group variation conditional on this selection. It cannot characterize the uncertainty of deployment on new articles. [Coverage](Panel-coverage.csv) · [All 57 omission analyses](Article-sensitivity.csv)',
         tab(['Method','Mean vs original if one article omitted %','Mean vs own control if omitted %'],
              [[names[x['arm']],f(x['request_vs_original_omit_article_low'],3)+' to '+f(x['request_vs_original_omit_article_high'],3),
               f(x['request_vs_ablation_omit_article_low'],3)+' to '+f(x['request_vs_ablation_omit_article_high'],3)] for x in rank]),
         '## Do the simple implementation choices survive extra checks?',
         'The two simpler draft choices, nearest INT8 and a frequency-ranked half vocabulary, were planned controls. The following sensitivity analysis is exploratory. Each comparison is against Fused in its own timing run. The adjusted intervals cover the two choices at three workloads separately for request and step times. The control programs do not enter the ranking of five. [Control diagnostics](Controls.csv)',
         tab(['Control','Shape','Request saving %','Adjusted interval %','Omit one article %','Step saving %'],
             [[names[x['arm']],shape(x),ci(x,digits=3),'['+f(x['six_low'],3)+', '+f(x['six_high'],3)+']',
               f(x['min_omit_pct'],3)+' to '+f(x['max_omit_pct'],3),
               ci(next(y for y in read('Controls.csv') if y['arm']==x['arm'] and shape(x)==shape(y) and y['endpoint']==step),digits=3)]
               for x in read('Controls.csv') if x['endpoint']==req and x['reference']=='incumbent'],2),
         '### Does leverage improve on simply picking frequent tokens?',
         'The primary control changes only how the probability matrix is reduced. Frequency ranking avoids that matrix entirely. The following paired comparison checks whether the spectral method beats this cheaper candidate at the same row budget.',
         tab(['Workload','Leverage vs frequency, request %','Leverage vs frequency, step %'],
            [[h,*[ci(next(z for z in read('Latency.csv') if z['code']=='T2' and shape(z)==h and z['arm']=='leverage' and z['reference']=='frequency' and z['endpoint']==endpoint),digits=3) for endpoint in (req,step)]] for h in shapes] if 'finalb' in reg else []),
         '## All controls and measured paths',
         'The split endpoint is measured separately. Its prefill median plus 32 times the step median need not equal the median uninterrupted request. The p95 is descriptive and uses 70, 42 or 70 requests for the corresponding workload. All timing samples and fallback counters were retained.']
    for cohort,key in [('A','finala'),('B','finalb')]:
        if key not in reg:continue
        doc+=['### ['+cohort+' · '+titles[cohort]+']('+run(key)+')']
        for h in shapes:
            body=[record(x) for x in impl if x['cohort']==cohort and shape(x)==h]
            doc+=['**'+h+'**',tab(['Path','Request ms','p95 ms','Step ms','Split prefill ms','vs original %','vs Fused %'],body)]
    doc+=['## Scores and fallback',
          'Each of the eleven alternative paths was compared to the same unmodified original. Label prediction uses 32 shifted next-token targets per row. Greedy continuations advance on each method’s own choices. Counting both tracks or multiplying by implementations would inflate the score denominator.',
          tab(['Workload','Groups','Scored','Correct','Accuracy %','Perplexity','Mean NLL'],
              [[shape(a) if a['batch']!='all' else 'All',a['groups'],a['positions'],a['correct'],f(float(a['accuracy'])*100,4),
                f(a['perplexity'],5),f(a['mean_nll'],6)] for a in qa if a['arm']=='native']),
          'All tested alternatives had identical scores and 100% agreement with the original on both tracks. On each track and for each alternative the audit checked 308,281,344 logits promoted exactly to FP32 and 105,344,139,264 live BF16 cache words. No bit differences were recorded. These comparisons describe these specific prompts, software and hardware. They are not a universal proof.',
          'All 15 forced restarts, 15 forced-miss requests and 15 recovery requests produced the same returned IDs, last logit vector and live cache as original Ouro. These tests are separate from the primary natural fallback rate. [Stress cases](Stress.csv) · [Every path](Quality.csv) · [Timing replays](Timing-audits.csv)',
          '[Summary](README.md) · [Cold costs and memory](Costs.md) · [Methods](Mathematics.md) · [Reproduction](Reproduce.md)']
    (P/'Results.md').write_text('\n\n'.join(doc)+'\n')

def make_costs():
    a=result('ldl')['setup']
    b=result('rrrlive')['setup']['validation_prep']
    c=result('draft1')['setup']
    doc=['# Setup, memory and recovery costs',
         'The headline endpoint is a warm pretokenized request with live KV. Input generation, loading weights, calibration, graph capture and warmups occur separately. Every projection, active readout, verification, correction, guard and any request-time fitting or retry is inside the endpoint. The absolute times below describe this JH process and are not estimates for another machine.',
         '## Offline calibration and storage',
         '* [LDL and ordinary INT8]('+run('ldl')+'). The margin factor and encoding took '+f(a['margin']['encode_ms'])+' ms, compared with '+f(a['nearest']['encode_ms'])+' ms for nearest rounding and '+f(a['all']['encode_ms'])+' ms with uniform weighting. Each packed head, including scales, uses '+f(a['margin']['packed_bytes']/2**20)+' MiB. The weighted Gram factorization relative defect in float64 was '+format(a['margin']['defect'],'.2e')+'. Encoding timings are single observations in fixed order. They exclude training-split trace collection and file serialization.',
         '* [Rank and metric methods]('+run('rrrlive')+'). Preparing 65,536 prefill states and loading 1,792 generated states took '+f(b['data']['ms'])+' ms. The combined full, isotropic and two-sided fit then took '+f(b['fit_ms'])+' ms. The regularized input moment had 1-norm condition number '+format(b['diagnostics']['ridge_condition'],',.0f')+' and relative equation residual '+format(b['diagnostics']['normal_relative'],'.2e')+'. The two truncated fits retained '+f(100*b['diagnostics']['isotropic_retained'])+'% and '+f(100*b['diagnostics']['rivals_retained'])+'% of the energy in their own metrics. These denominators differ. Each deployed transform uses 8 MiB for batch one or a folded 192 MiB alternate head for batch four. The saved float64 calibration maps remain offline.',
         '* [Vocabularies]('+run('draft1')+'). Computing masses over '+format(c['calibration'],',')+' early states took '+f(c['scores_ms'])+' ms, with a further '+f(c['svd_ms'])+' ms for rank-'+str(c['rank'])+' spectral selection. The fitted subspace retained '+f(c['projection_mass']*100)+'% of the energy. Counting training corpus frequencies separately took '+f(c['freq_ms'])+' ms. An ordered half head uses 96 MiB of BF16 weights and 0.1875 MiB of 64-bit indices.',
         '* [Prefix kernel]('+run('prefixlive')+'). The full prefix computation and 64 × 64 FP32 systems are rebuilt on every request. The maximum absolute entry of the validation inverse residual was below 0.000002 in the first checked request of each workload. The vote control also extracts the depth pairs. Cost and accuracy of the solver are separate from draft usefulness.',
         'The one-time phases above are shared within a family. They do not form a sum for a single deployed method. Source trace production is recorded separately under R0. Results from concurrent screens are useful for rough precomputation cost only.',
         '## What was measured at startup',
         'The common optimized model loads before evaluation. Its initial load is outside the measurement. Each cohort separately loads and times a second original model and measures the shared packing and lookup tables. Both models reside on the GPU during timing. Arm construction includes private weight transfers and transformations. Graph build includes warmup. The first request is the first **after** this construction and build, and can be affected by the fixed construction order. No full cold-process speedup is claimed.']
    body=[]
    for cohort,key in [('A','finala'),('B','finalb')]:
        if key not in reg:continue
        r=result(key)['setup']
        body.append([cohort,f(r['native_load_ms']),f(r['native_resident_mib']),f(r['model_mib']),f(r['pack_and_lut_ms']),f(r['packed_mib'])])
    doc+=[tab(['Cohort','Original load ms','Original MiB','Base MiB','Pack and tables ms','Packed base MiB'],body),
          '### Per arm and workload',
          'Construction and graph times are in milliseconds. “Resident” is the measured increment after construction and graph capture. “Build peak” is the peak increment over the same starting allocation. “Raw” is the highest process allocation observed for the arm while both models and all systems in its cohort were resident. “Adjusted” subtracts the other model and the direct resident increments of the other arms. All four memory columns are in MiB. Adjusted totals are estimates. They can retain allocator and workspace overhead, and do not replace a standalone memory measurement. The GPU allocator’s peak counter resets between requests. The ledger distinguishes the last reported allocator peak from the largest recorded peak across timed calls.']
    for coh,code in [('A','T1'),('B','T2')]:
        if not any(x['code']==code for x in setup):continue
        doc+=['**Cohort '+coh+'**',
              tab(['Shape','Path','Build inputs','Graph','First request','Resident','Build peak','Raw','Adjusted'],
                  [[shape(x),names[x['arm']],*[f(x[k],1) for k in ('private_construction_ms','graph_build_ms','first_request_ms','arm_resident_increment_mib','arm_build_peak_increment_mib','max_raw_process_mib','max_adjusted_mib')]]
                    for x in setup if x['code']==code],2)]
    doc += ['## How much setup do the warm savings cover?',
            'This sensitivity check adds elapsed time over the actual uninterrupted requests, including both orders. It gives the same request mix to each method and its own Fused reference. The ranking still uses median paired percentages against original Ouro. A slow outlier counts in full here. The last two controls are outside the five-method ranking.',
            'Warm ms saved is the sum of Fused time minus the sum of candidate time. Extra setup is the difference in private construction and graph capture, including their warmups. Net subtracts extra setup once. A negative net means that the measured request total plus this setup was larger. Shared loading and packing cancel. The calculation assumes that the offline products above are already available. It excludes the separate post-build probe. It combines single setup observations with measured warm calls, so it is an illustration of cost scale. Fixed setup order and allocator reuse can bias it.']
    totals={}
    for cohort,key in [('A','finala'),('B','finalb')]:
        if key not in reg:continue
        for h in shapes:
            evidence=P/'evidence'/reg[key]['run']/('b'+h.replace('×','c')+'.json')
            calls=[x['timings'] for x in json.loads(evidence.read_text()) if x['endpoint']=='request_ms']
            assert len(calls)==2*int(select('incumbent',cohort,h)['groups'])
            hands={x['arm']:x for x in setup if x['code']==reg[key]['record'][0] and shape(x)==h}
            def build(k):
                return sum(float(hands[k][col]) for col in ('private_construction_ms','graph_build_ms'))
            for arm in hands:
                saving=math.fsum(t['incumbent']['request_ms']-t[arm]['request_ms'] for t in calls)
                prep=build(arm)-build('incumbent')
                totals[cohort,h,arm]=(len(calls),saving,prep,saving-prep)
    order=[(x['cohort'],x['arm']) for x in rank]+[('A','nearest'),('B','frequency')]
    body=[]
    for cohort,arm in order:
        if (cohort,shapes[0],arm) not in totals:continue
        for h in shapes:
            n,warm,prep,net=totals[cohort,h,arm]
            body.append([names[arm],h,n,sign(warm,2),sign(prep,2),sign(net,2)])
    doc+=[tab(['Method','Shape','Requests','Warm ms saved','Extra setup ms','Net ms saved'],body,2)]
    if ('A',shapes[0],'nearest') in totals:
        crossover=[]
        for h in shapes:
            n,warm,prep,net=totals['A',h,'nearest']
            assert warm>0 and prep>warm
            crossover.append(str(math.ceil(n*prep/warm)))
        doc+=['For example, ordinary INT8 rounding saved time in the warm calls at every shape. In these panels none of the three totals covered the extra setup. Dividing the observed extra setup by the arithmetic mean time saved per request and rounding up gives '+', '.join(crossover)+' requests at 1×512, 1×8192 and 4×512, respectively. These illustrative counts assume the same request mix and unchanged rates. They are sensitive to the single startup observations.']
    stress=read('Stress.csv')
    def ran(h,mode):
        a=[float(x['wall_ms']) for x in stress if shape(x)==h and x['mode']==mode]
        assert len(a)==5
        return f(min(a),1)+'–'+f(max(a),1)
    doc+=['## Fallback, failed guesses and reuse',
          'A wrong draft usually triggers a correction inside the verified pipeline. A guard rejection causes a much more expensive fallback. These are different events. The stress tests forced each condition separately and then submitted a clean request. Scratch storage was poisoned before each injected case. All times are observed ranges over five different methods, one validation group per shape, during concurrent quality work. They are diagnostic and neither paired speedup estimates nor typical tail latencies.',
          tab(['Shape','Forced misses ms','Forced restart ms','Next request ms'],
              [[h,ran(h,'miss'),ran(h,'reject'),ran(h,'resume')] for h in shapes]),
          'Each of the 15 forced restarts occurred exactly once. There were no additional fallback events in the miss and resume cases. All returned greedy IDs, the last output vector and live KV matched. The device guard also passed 160 boundary checks. A zero observed natural fallback count is compatible with rare events in deployment. At a different fallback rate, the reported medians may be misleading.',
          '[Detailed build data](Setup.csv) · [Stress data](Stress.csv) · [Scores](Quality.csv) · [Results](Results.md) · [Summary](README.md)']
    (P/'Costs.md').write_text('\n\n'.join(doc)+'\n')

if __name__=='__main__':
    make_results()
    make_costs()
