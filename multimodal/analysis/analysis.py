"""Rebuild the paired statistics from the two official runs, without patient data."""
import csv, io, json, math, os, tarfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
INPUTS=Path(os.environ.get("MUON_ANALYSIS_DIR", HERE / "inputs")).expanduser()
OUT=HERE/'output'
TABLES=OUT/'tables'
nameA,nameM="adamw","hybrid_muon"
names=(nameA,nameM)

# Do not propagate extra columns from private runs into the exported tables.
EPOCH_FIELDS = (
    "epoch update train_loss train_images train_seconds cumulative_train_seconds "
    "ms_per_step images_per_second peak_allocated_gb peak_reserved_gb val_loss val_ppl "
    "val_bleu_1 val_bleu_2 val_bleu_3 val_bleu_4 val_meteor val_rouge_l val_images "
    "val_loss_seconds val_loss_wall_seconds val_generation_seconds val_scoring_seconds "
    "val_seconds val_peak_allocated_gb wall_seconds checkpoint_seconds best_epoch best_val_bleu_4"
).split()
GENERATION_FIELDS = ("bp", "mean_words", "ref_words", "distinct_texts", "most_frequent_count", "top_10_count")

def select_numbers(row, fields):
    if any(not isinstance(row[k], (int, float)) or not math.isfinite(row[k]) for k in fields):
        raise ValueError("Invalid numeric metric in analysis input")
    return {k: row[k] for k in fields}

def write(name, rows):
    TABLES.mkdir(exist_ok=True, parents=True)
    with (TABLES/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def num(x):
    try:return int(x)
    except ValueError:
        try: return float(x)
        except ValueError: return x
def parse(b):
    return [{k:num(v) for k,v in row.items()} for row in csv.DictReader(io.StringIO(b.decode('utf8')))]
def read_runs():
    """Use selected metric files or read an existing private archive in place."""
    def metrics(read):
        steps, epochs = [tuple(parse(read(name, fn)) for name in names)
                         for fn in ('steps.csv', 'metrics.csv')]
        summaries = [json.loads(read(name, 'summary.json')) for name in names]
        return steps, epochs, summaries

    archive = INPUTS / 'logs.tar.gz'
    if not archive.is_file():
        return metrics(lambda name, fn: (INPUTS / name / fn).read_bytes())

    with tarfile.open(archive) as tar:
        entries = [m.name for m in tar if m.isfile()]
        roots = {}
        for name in names:
            matches = [p for p in entries if p.startswith(f'runs/{name}/') and p.endswith('/summary.json')]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} run in logs.tar.gz")
            roots[name] = matches[0].removesuffix('summary.json')
        def read(path):
            return tar.extractfile(path).read()
        manifests = [sorted(read(p).splitlines()) for p in entries if p.endswith('manifest.sha256')]
        assert len(manifests) == 2 and manifests[0] == manifests[1]
        conf = [read(roots[name] + 'config.yaml') for name in names]
        assert conf[0].replace(b'name: adamw', b'name: hybrid_muon') == conf[1]
        return metrics(lambda name, fn: read(roots[name] + fn))

if not (INPUTS / 'aggregates.json').is_file():
    raise SystemExit("Missing private analysis inputs. See analysis/README.md or set MUON_ANALYSIS_DIR.")
agg=json.loads((INPUTS/'aggregates.json').read_text(encoding='utf-8'))
paired,sv=agg['paired'],agg['spectra']
assert paired['images']==3858 and paired['patients']==289
steps,epochs,summaries=read_runs()
for i,(s,e,z) in enumerate(zip(steps,epochs,summaries)):
    assert len(s)==z['total_updates']==21160 and len(e)==5
    assert all(j==x['update'] and (j-1)//4232+1==x['epoch'] and all(map(math.isfinite,x.values())) for j,x in enumerate(s,1))
    best=max(e,key=lambda x:x['val_bleu_4'])
    assert best['epoch']==z['best_epoch']==4 and best['val_bleu_4']==z['best_val_bleu_4']
    assert best['best_checkpoint']==z['best_checkpoint']=='best-epoch-004.pt'
    assert z['test']['images']==3858 and math.isclose(z['test']['bleu_4'],paired['models'][names[i]]['bleu'][3],abs_tol=1e-12)
    for j,row in enumerate(e,1):
        sub=s[(j-1)*4232:j*4232]
        assert row['epoch']==j and row['update']==j*4232 and row['val_images']==2130
        assert sum(x['images'] for x in sub)==row['train_images']==270790 and sub[-1]['images']==6
        assert math.isclose(sum(x['tokens']*x['train_loss'] for x in sub)/sum(x['tokens'] for x in sub),row['train_loss'],abs_tol=1e-10)
        assert math.isclose(math.exp(row['val_loss']),row['val_ppl'])
    assert math.isclose(z['total_train_seconds'],sum(x['train_seconds'] for x in e))
assert all(all(a[k]==m[k] for k in ['epoch','update','images','tokens','adamw_lr']) and m['adamw_lr']==m['muon_lr'] for a,m in zip(*steps))
def series(key,rows=steps):
    return np.array([[x[key] for x in s] for s in rows])
def ep(key):return series(key,epochs)
n=21160
d=series('step_ms')/1000
tt=np.array([z['total_train_seconds'] for z in summaries])
wall=np.array([z['total_wall_seconds'] for z in summaries])
slow=np.sort(d,axis=1)[:,-n//10:].sum(axis=1)
tmedian=np.median(d,axis=1)
def window(lo,hi):
    w=series('tokens')[:,lo:hi]
    return (series('train_loss')[:,lo:hi]*w).sum(axis=1)/w.sum(axis=1)
def duration(sec):
    h,m=divmod(round(sec),3600)
    return f'{h:02d}:{m//60:02d}:{m%60:02d}'
def diff(a,b):return 100*(b/a-1)
time_metrics=dict(total_wall_s=wall,total_train_s=tt,non_training_s=wall-tt,mean_step_ms=tt/n*1000,
    median_step_ms=tmedian*1000,p90_step_ms=np.quantile(d,.9,axis=1)*1000,
    p99_step_ms=np.quantile(d,.99,axis=1)*1000,steps_ge_60s=(d>=60).sum(axis=1),
    slowest_decile_s=slow,other_90pct_s=d.sum(axis=1)-slow,
    images_per_second=ep('train_images').sum(axis=1)/tt,
    peak_allocated_gb=ep("peak_allocated_gb").max(axis=1),
    peak_reserved_gb=ep("peak_reserved_gb").max(axis=1),
    fp32_moments_gb=np.array([336606720,208614912])*4e-9)
def delta(k,a,m):
    return dict(metric=k,adamw=a,hybrid_muon=m,hybrid_minus_adamw=m-a,relative_percent=diff(a,m))
times=[delta(k,*v) for k,v in time_metrics.items()]
quality=[]
for k in ('val_loss','val_ppl','val_bleu_4','loss','ppl','bleu_1','bleu_2','bleu_3','bleu_4','meteor','rouge_l'):
    vals=ep(k)[:,3] if k.startswith('val_') else [z['test'][k] for z in summaries]
    ci=paired['delta_ci95'][int(k[-1])-1] if k.startswith('bleu_') else ('','')
    row=delta(k if k.startswith("val_") else 'test_'+k,*vals)
    quality.append(dict(**row,ci95_low=ci[0],ci95_high=ci[1]))
write("test_and_selected_validation",quality)
write("efficiency",times)
write("epochs", [dict(optimizer=name, **select_numbers(row, EPOCH_FIELDS),
                      best_checkpoint=f"best-epoch-{row['best_epoch']:03d}.pt")
                 for name, rows in zip(names, epochs) for row in rows])
write("loss_intervals",[dict(first_step=lo+1,last_step=hi,adamw=v[0],hybrid_muon=v[1]) for lo,hi in [(0,100),(0,1058),(1058,4232),(4032,4232)]+[(j*4232,(j+1)*4232) for j in range(5)] for v in [window(lo,hi)]])
generation_rows = []
for name in names:
    stats = paired["models"][name]
    generation_rows.append(dict(optimizer=name, **select_numbers(stats, GENERATION_FIELDS),
                                **{f"modified_precision_{i+1}": float(stats["precision"][i]) for i in range(4)}))
write("generation", generation_rows)
spec_rows=[]
for key,a in sv[nameA].items():
    m=sv[nameM][key]
    assert a['shape']==m['shape']
    spec_rows.append(dict(weight=key,rows=a['shape'][0],cols=a['shape'][1],entropy_adamw=a['h'],entropy_hybrid_muon=m['h'],delta=m['h']-a['h'],top_share_adamw=a['largest_share'],top_share_hybrid_muon=m['largest_share']))
write('entropy_97',spec_rows)
keys=['projector.weight','decoder.transformer.h.5.attn.c_proj.weight']
spec={}
for k in keys:
    s=np.array([sv[x][k]['singular_values'] for x in names])
    assert s.shape==(2,768)
    p=s**2/(s**2).sum(axis=1)[:,None]
    assert np.allclose(-(p*np.log(p)).sum(axis=1)/np.log(768),[sv[x][k]['h'] for x in names])
    spec[k]=s/s[:,0,None]
write('singular_values',[dict(weight=k,index=j+1,adamw_sigma1_relative=a,hybrid_muon_sigma1_relative=b) for k,s in spec.items() for j,(a,b) in enumerate(s.T)])
if __name__=='__main__':
    for x in times+quality: print(*x.values())
    for v in (wall,tt,wall-tt):print([duration(t) for t in v],duration(v[0]-v[1]))
    print('time saved by 10%',(slow[0]-slow[1])/(tt[0]-tt[1]),'paired slower fraction',np.mean(d[1]>d[0]))
    print('epochs',ep('val_loss_wall_seconds')/3600)
    print('warmup',window(0,1058),window(1058,4232))
    print('count',sum(x['delta']>0 for x in spec_rows),'sum',sum(x['rows']*x['cols'] for x in spec_rows))
    print('top 10',[x['top_10_count']/3858 for x in paired['models'].values()])
