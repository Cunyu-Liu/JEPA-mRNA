#!/usr/bin/env python3
"""Produce sequence-only temporal predictions; this program never loads a PDB reference."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROD=Path("/home/rna_jev_xens2_dualview_round56/tools")
sys.path.insert(0,str(PROD))
sys.path.insert(0,str(PROD.parent))
ET=Path("/home/rna_jev/third_party/EternaFold")
BP=Path("/home/rna_jev/third_party/BPfold")
WEIGHTS=Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/weights/round39/BPfold/model_predict")


def classical(rows,method):
    if method=="rnafold_mfe":
        import RNA
        values=[]
        for r in rows:
            structure,_=RNA.fold(r['seq'])
            links=RNA.ptable(structure)
            values.append([(i-1,int(k)-1) for i,k in enumerate(links) if i>0 and k>i])
        return values,{"software":"ViennaRNA","version":RNA.__version__,"decoder":"default MFE","device":"native CPU"}
    from calibrate_contrafold_round39 import parse_bpseq
    binary=ET/"src/contrafold"
    params=ET/"parameters/EternaFoldParams.v1" if method=="eternafold_mea" else None
    with tempfile.TemporaryDirectory(prefix="rna_jev_prediction_") as tmp:
        inp=Path(tmp)/"input.seq"; out=Path(tmp)/"estimate.bpseq"; values=[]
        for r in rows:
            inp.write_text(r['seq']+'\n')
            cmd=[str(binary),"predict",str(inp)]
            if params:cmd+=["--params",str(params)]
            cmd+=["--bpseq",str(out)]
            subprocess.run(cmd,check=True,capture_output=True,env={**os.environ,"OMP_NUM_THREADS":"1"})
            values.append(parse_bpseq(out,r['seq']));out.unlink()
    return values,{"binary":str(binary),"parameters":str(params) if params else "native default",
                   "decoder":"native MEA","device":"native CPU"}


def bpfold(rows):
    import torch
    if not torch.cuda.is_available():raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    sys.path.insert(0,str(BP/"src"))
    from BPfold.predict import BPfold_predict
    predictor=BPfold_predict(str(WEIGHTS))
    if predictor.device!="cuda" or len(predictor.models)!=6 or not all(p.is_cuda for m in predictor.models for p in m.parameters()):
        raise RuntimeError("expected all six BPfold checkpoints on CUDA")
    results=list(predictor.predict(input_seqs=[r["seq"] for r in rows],batch_size=1,num_workers=1))
    values=[]
    if len(rows)!=len(results):raise ValueError("incomplete BPfold predictions")
    for row,result in zip(rows,results):
        links=result["connects"]
        if len(links)!=len(row['seq']):raise ValueError("BPfold sequence length mismatch")
        if any(k and (int(k)<1 or int(k)>len(links) or links[int(k)-1]!=i+1) for i,k in enumerate(links)):
            raise ValueError("nonreciprocal BPfold partners")
        values.append([(i,int(k)-1) for i,k in enumerate(links) if k>i+1])
    return values,{"weights":str(WEIGHTS),"members":6,"device":torch.cuda.get_device_name(0)}


def native_mxfold_pairs(path, row):
    lines = path.read_text().splitlines()
    if not lines or lines[0].split()[:2] != ['#', row['name']] or len(lines) != row['length'] + 1:
        raise ValueError('incomplete MXfold2 record for ' + row['name'])
    partners = []
    for i, (line, base) in enumerate(zip(lines[1:], row['seq']), 1):
        fields = line.split()
        if len(fields) != 3 or int(fields[0]) != i or fields[1].replace('T', 'U') != base:
            raise ValueError('MXfold2 sequence identity mismatch in ' + row['name'])
        partners.append(int(fields[2]))
    for i, k in enumerate(partners, 1):
        if k and (k < 1 or k > len(partners) or k == i or partners[k - 1] != i):
            raise ValueError('invalid reciprocal MXfold2 partner in ' + row['name'])
    return [(i, k - 1) for i, k in enumerate(partners) if k > i + 1]


def mxfold2_native(rows, raw):
    import importlib.metadata
    import mxfold2
    raw.mkdir(parents=True, exist_ok=True)
    paths = {r['name']: raw / (r['name'] + '.bpseq') for r in rows}
    pending = []
    for r in rows:
        try:
            native_mxfold_pairs(paths[r['name']], r)
        except (FileNotFoundError, ValueError):
            pending.append(r)
    if pending:
        pending.sort(key=lambda r: (r['length'], r['name']))
        with tempfile.TemporaryDirectory(prefix='rna_temporal_mxfold2_') as work:
            fasta = Path(work) / 'inputs.fasta'
            fasta.write_text(''.join(f">{r['name']}\n{r['seq']}\n" for r in pending))
            # The native --gpu path explicitly places the learned model on CUDA.
            subprocess.run([sys.executable, '-m', 'mxfold2', 'predict', str(fasta), '--gpu', '0',
                            '--bpseq', str(raw)], check=True)
    values = [native_mxfold_pairs(paths[r['name']], r) for r in rows]
    model_dir = Path(mxfold2.__file__).parent / 'models'
    return values, {'software': 'MXfold2', 'version': importlib.metadata.version('mxfold2'),
                    'config': str(model_dir / 'TrainSetAB.conf'), 'weight': str(model_dir / 'TrainSetAB.pth'),
                    'learned_device': 'cuda:0', 'decoder': 'native MixedFold', 'raw_bpseq': str(raw)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--method',choices=['contrafold_mea','eternafold_mea','rnafold_mfe','bpfold_six','mxfold2_trainsetab'],required=True)
    args=ap.parse_args()
    with args.inputs.open() as f:rows=list(map(json.loads,f))
    if len({r['name'] for r in rows})!=len(rows) or any(set(r)!={'name','seq','length'} for r in rows):
        raise ValueError("requires unique, sequence-only records")
    if args.method == 'mxfold2_trainsetab':
        values,identity=mxfold2_native(rows,args.out.parent/'mxfold2_native_bpseq')
    elif args.method == 'bpfold_six':
        values,identity=bpfold(rows)
    else:
        values,identity=classical(rows,args.method)
    out={'method':args.method,'inputs':str(args.inputs),'identity':identity,'n':len(rows),
         'pairs':{r['name']:sorted(v) for r,v in zip(rows,values)}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_name(args.out.name+'.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(out,f,separators=(',',':'))
    tmp.replace(args.out)
    print(f"{args.method}: saved {len(rows)} sequence-only predictions",flush=True)


if __name__=='__main__':main()
