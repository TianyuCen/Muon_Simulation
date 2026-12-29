"""Compute aggregate statistics from two private five-epoch report runs."""
from pathlib import Path
import argparse
import json, csv, math
from collections import Counter
import numpy as np
from report_metrics import _clean

N = 20000
seed = 42
def load(p):
    return json.loads(p.read_text(encoding="utf8"))
def read_rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(s) for s in f]

def bleu(stats):
    """Exactly the totals used by the COCO scorer with one reference per image."""
    precision = (stats[...,2:6] + 1e-15)/(stats[...,6:10] + 1e-9)
    ratio = (stats[...,0]+1e-15)/(stats[...,1]+1e-9)
    bp = np.exp(np.minimum(0, 1-1/ratio))
    scores = bp[...,None]*np.cumprod(precision,axis=-1)**(1/np.arange(1,5))
    return scores, precision, bp

def counts(pred, ref):
    hyp = _clean(pred).split()
    tgt = _clean(ref).split()
    def gram(t,n):
        return Counter(zip(*(t[i:] for i in range(n))))
    correct = [sum((gram(hyp,n)&gram(tgt,n)).values()) for n in range(1,5)]
    guesses = [max(0,len(hyp)-i) for i in range(4)]
    return [len(hyp), len(tgt), *correct, *guesses]

def paired(paths, annotation):
    all_rows=load(annotation)
    test=all_rows["test"]
    val=all_rows["val"]
    del all_rows
    assert len(test)==3858 and len(val)==2130
    subjects = [str(x["subject_id"]) for x in test]
    assert not (set(subjects)&{str(x['subject_id']) for x in val})
    ids, idx = np.unique(subjects,return_inverse=True)
    n=len(ids)
    out=dict(images=len(test),studies=len(set(x["study_id"] for x in test)),patients=n,
             replicates=N,seed=seed,models={})
    patient_stats=[]
    refs={}
    for name,root in paths.items():
        summary=load(root/"summary.json")
        with (root/"metrics.csv").open() as f:
            metrics=list(csv.DictReader(f))
        for e,subset in [(j,'val') for j in range(1,6)]+[(summary['best_epoch'],'test')]:
            records=read_rows(root/f"{subset}-epoch-{e:03d}.jsonl")
            expected=test if subset=='test' else val
            assert len(expected)==len(records)
            assert all(str(x["id"])==y["id"] for x,y in zip(expected,records))
            aligned=[_clean(x['reference']) for x in records]
            if subset in refs: assert aligned==refs[subset]
            else: refs[subset]=aligned
            score_file=load(root/f"{subset}-epoch-{e:03d}-metrics.json")
            if subset=='test': assert score_file==summary["test"]
            else:
                for k,v in score_file.items():
                    assert float(metrics[e-1]['val_'+k])==v
        stats=np.array([counts(x["prediction"],x["reference"]) for x in records],dtype=np.int64)
        grouped=np.zeros((n,10),dtype=np.int64)
        np.add.at(grouped,idx,stats)
        patient_stats.append(grouped)
        scores,precision,bp=bleu(grouped.sum(axis=0))
        assert np.allclose(scores,[summary["test"][f"bleu_{k}"] for k in range(1,5)],rtol=0,atol=1e-12)
        preds=Counter(_clean(x["prediction"]) for x in records)
        out['models'][name]=dict(bleu=scores.tolist(),precision=precision.tolist(),bp=float(bp),
            mean_words=float(stats[:,0].mean()),ref_words=float(stats[:,1].mean()),
            distinct_texts=len(preds),most_frequent_count=preds.most_common(1)[0][1],
            top_10_count=sum(x[1] for x in preds.most_common(10)))
    # Sample patients with replacement. Use the same multiplicities for both systems.
    rng = np.random.default_rng(seed)
    deltas=[]
    for start in range(0,N,500):
        mult=rng.multinomial(n,np.full(n,1/n),size=min(N-start,500))
        b,m=[bleu(mult@a)[0] for a in patient_stats]
        deltas.append(m-b)
    delta=np.concatenate(deltas,axis=0)
    out["delta_ci95"]=np.quantile(delta,[.025,.975],axis=0).T.tolist()
    return out

def spectra(paths):
    import torch
    torch.set_num_threads(2)
    layers=("projector.weight","decoder.transformer.h.5.attn.c_proj.weight")
    result={}
    for name,root in paths.items():
        summary=load(root/"summary.json")
        saved=torch.load(root/summary["best_checkpoint"],map_location="cpu",weights_only=True)
        assert saved['epoch']==summary['best_epoch']==4
        assert saved['val_bleu_4']==summary['best_val_bleu_4']
        model=saved['model']
        chosen={k:v for k,v in model.items() if v.ndim==2 and k.endswith('.weight') and
            k.startswith(('vision.encoder.layer.','decoder.transformer.h.','projector.'))}
        assert len(chosen)==97 and sum(t.numel() for t in chosen.values())==127991808
        stats={}
        for k,t in chosen.items():
            s=torch.linalg.svdvals(t.double()).numpy()
            assert s.size>1 and s[0]>0 and np.isfinite(s).all()
            p=s**2/(s@s)
            nz=p[p>0]
            h = float(-(nz @ np.log(nz)) / math.log(len(p)))
            stats[k]=dict(h=h,largest_share=float(p[0]),shape=list(t.shape))
            if k in layers: stats[k]['singular_values']=s.tolist()
        assert set(layers).issubset(stats)
        result[name]=stats
        del chosen,model,saved
    return result

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--adamw", type=Path, required=True, help="AdamW run directory")
    parser.add_argument("--hybrid-muon", type=Path, required=True, help="Hybrid run directory")
    parser.add_argument("--output", type=Path, help="New aggregate JSON file (default: stdout)")
    args = parser.parse_args()
    paths = {"adamw": args.adamw, "hybrid_muon": args.hybrid_muon}
    data = dict(paired=paired(paths, args.annotation), spectra=spectra(paths))
    if args.output is None:
        print(json.dumps(data, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False)
