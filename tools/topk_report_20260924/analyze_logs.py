from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
METHODS = {
    'ucf_mean.txt': ('Baseline gốc', 'baseline'),
    'ucf_baseline_original_seed234_rerun.txt': ('Baseline gốc', 'baseline'),
    'ucf_baseline_original_seed234_rerun_P100.txt': ('Baseline gốc – P100 rerun 1', 'baseline'),
    'ucf_baseline_original_seed234_rerun_p100_2.txt': ('Baseline gốc – P100 rerun 2', 'baseline'),
    'ucf_soft.txt': ('Soft Top-K', 'topk'),
    'ucf_soft_rerun_t4.txt': ('Soft Top-K', 'topk'),
    'ucf_multi_k.txt': ('Multi-K', 'topk'),
    'multi_k.txt': ('Multi-K', 'topk'),
    'ucf_ais.txt': ('AIS', 'topk'),
    'ais.txt': ('AIS', 'topk'),
    'smooth_a_only.txt': ('Hard Top-K + TV A', 'topk'),
    'mean_smooth_a.txt': ('Hard Top-K + TV A', 'topk'),
    'segment_conv3_smooth_a.txt': ('Segment A + Conv1D k3 + TV A', 'topk'),
    'segment_a_conv3_smooth_a.txt': ('Segment A + Conv1D k3 + TV A', 'topk'),
    'ucf_contiguous_conv1d_k3_both.txt': ('Segment C/A + Conv1D k3', 'topk'),
    'conv3_segment_ca.txt': ('Segment C/A + Conv1D k3', 'topk'),
    'smooth_ca_conv1d.txt': ('Segment C/A + Conv1D k3 + TV C/A', 'topk'),
    'ucf_soft_a_tau_2to1.txt': ('Soft Top-K + lịch nhiệt độ A 2→1', 'topk'),
    'ucf_hard_contiguous_both.txt': ('Segment C/A, không Conv1D', 'topk'),
    'ucf_segment_conv1d_k3.txt': ('Segment A + Conv1D k3', 'topk'),
    'ucf_ca_conv1d_k3.txt': ('Conv1D C/A; segment chỉ A', 'topk'),
    'ucf_soft_smooth_a.txt': ('Soft Top-K + TV A', 'topk'),
    't1_weighted_temporal.txt': ('Weighted segment A (lịch sử)', 'historical'),
    't2_temporal_start6.txt': ('Segment A từ epoch 6', 'historical'),
    'ucf_temporal_k_log.txt': ('Segment A + Conv1D k3 từ epoch 6', 'historical'),
    'dual_k_diagnostic.log': ('Dual-K (phụ lục; không ghép Top-K)', 'appendix'),
    'ucf_prototype.txt': ('Prototype – cấu hình đầu', 'appendix'),
    'ucf_prototype_top_5.txt': ('Prototype – Top-5 mean', 'appendix'),
    'ucf_prototype_diverse.txt': ('Prototype – diversity', 'appendix'),
    'ucf_prototype_weighted_top_k.txt': ('Prototype – weighted Top-K', 'appendix'),
    'ucf_prototype_diverse_weighted_topk.txt': ('Prototype – diversity + weighted', 'appendix'),
}
T4 = {'ucf_baseline_original_seed234_rerun.txt', 'ucf_soft_rerun_t4.txt',
      'mean_smooth_a.txt', 'ais.txt', 'multi_k.txt', 'smooth_ca_conv1d.txt',
      'segment_a_conv3_smooth_a.txt', 'conv3_segment_ca.txt'}
PAIRS = [
    ('Baseline gốc', 'ucf_mean.txt', 'ucf_baseline_original_seed234_rerun.txt'),
    ('Soft Top-K', 'ucf_soft.txt', 'ucf_soft_rerun_t4.txt'),
    ('Multi-K', 'ucf_multi_k.txt', 'multi_k.txt'),
    ('AIS', 'ucf_ais.txt', 'ais.txt'),
    ('Hard Top-K + TV A', 'smooth_a_only.txt', 'mean_smooth_a.txt'),
    ('Segment A + Conv1D k3 + TV A', 'segment_conv3_smooth_a.txt', 'segment_a_conv3_smooth_a.txt'),
    ('Segment C/A + Conv1D k3', 'ucf_contiguous_conv1d_k3_both.txt', 'conv3_segment_ca.txt'),
]


def config(line):
    result = {}
    for m in re.finditer(r'(\w+)=(.*?)(?=\s+\w+=|$)', line):
        key, raw = m.groups()
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        result[key] = value
    return result


def parse(p):
    body = p.read_text(encoding='utf-8-sig', errors='strict')
    lines = body.splitlines()
    header = next((x for x in lines if 'device=' in x and 'batch_size=' in x), '')
    rows, summary, active, train_rows = [], [], [], []
    e = b = step = total_batches = None
    pending_auc2 = False
    for n, line in enumerate(lines, 1):
        m = re.search(r'epoch=(\d+)/\d+ batch=(\d+)/(\d+)', line)
        if m:
            e, b, total_batches = map(int, m.groups())
            step = None
            train_rows.append(dict(line=n, **config(line)))
        m = re.search(r'epoch:\s*(\d+)\s*\|\s*step:\s*(\d+)', line)
        if m:
            e, step = map(int, m.groups())
            b = None
        if 'epoch_summary=' in line:
            summary.append(dict(line=n, **config(line)))
        if any(x in line for x in ['temporal_segment_active=', 'temporal_smoothness_active=', 'a_topk_temperature_schedule=']):
            active.append(dict(line=n, text=line))
        m = re.search(r'AUC1\s*[:=]\s*([\d.eE+-]+)', line)
        if m:
            ts = re.match(r'\[([^\]]+)\]', line)
            rows.append(dict(index=len(rows)+1, epoch=e, batch=b, step=step,
                             line=n, timestamp=ts[1] if ts else None,
                             auc1=float(m[1])))
        m = re.search(r'(?<!m)AP1\s*[:=]\s*([\d.eE+-]+)', line)
        if m and rows:
            rows[-1]['ap1'] = float(m[1])
        m = re.search(r'AUC2\s*[:=]\s*([\d.eE+-]+)', line)
        if 'AUC2:' in line and not m:
            pending_auc2 = True
        if not m and pending_auc2:
            m = re.match(r'\s*([\d.eE+-]+)\s+AP2:', line)
        if m:
            assert rows and 'auc2' not in rows[-1], (p,n)
            rows[-1].update(auc2=float(m[1]), auc2_line=n)
            pending_auc2 = False
        m = re.search(r'AP2\s*[:=]\s*([\d.eE+-]+)', line)
        if m and rows:
            rows[-1]['ap2'] = float(m[1])
        m = re.search(r'mAP@(0\.[1-5])\s*=\s*([\d.]+)%', line)
        if m and rows:
            rows[-1]['map'+m[1]] = float(m[2])/100
        m = re.search(r'average[_ ]m?AP\s*[:=]\s*([\d.]+)', line, re.I)
        if m and rows:
            rows[-1]['map'] = float(m[1])/100
    if not rows:
        return None
    assert len(rows)==120, (p,len(rows))
    assert all(r['epoch'] is not None and 'auc2' in r and 'map' in r for r in rows), (p, [r for r in rows if r['epoch'] is None or 'auc2' not in r or 'map' not in r])
    assert all(0<=r[k]<=1 for r in rows for k in ['auc1','auc2','ap1','ap2','map']),p
    epochs=[]
    for i in range(1,11):
        er=[r for r in rows if r['epoch']==i]
        assert len(er)==12,(p,i,len(er))
        epochs.append(dict(epoch=i,count=len(er),best=max(r['auc1'] for r in er),
                           mean=statistics.mean(r['auc1'] for r in er),
                           minimum=min(r['auc1'] for r in er),last=er[-1]['auc1']))
    stamps=re.findall(r'^\[([^\]]+)\]',body,re.M)
    method,group=METHODS[p.name]
    best=max(rows,key=lambda r:r['auc1'])
    gpu='T4' if p.name in T4 else ('Chưa xác nhận' if group=='appendix' else 'P100')
    return dict(file=p.name,path='logs/'+p.name,method=method,group=group,gpu=gpu,
                gpu_source='Người dùng xác nhận phân nhóm P100 cũ / T4 rerun; log không ghi model GPU' if group!='appendix' else 'Không gán GPU khi chưa có xác nhận',
                header=header,config=config(header),rows=rows,epochs=epochs,
                peak=best,last=rows[-1],late_mean=statistics.mean(r['auc1'] for r in rows if r['epoch']>=8),
                peak_auc2=max(rows,key=lambda r:r['auc2']),peak_ap1=max(rows,key=lambda r:r['ap1']),
                peak_map=max(rows,key=lambda r:r['map']),summary=summary,train_rows=train_rows,active=active,
                start=stamps[0] if stamps else None,end=stamps[-1] if stamps else None,
                modified=datetime.fromtimestamp(p.stat().st_mtime).isoformat(sep=' ',timespec='seconds'),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                resume=[dict(line=i,text=x) for i,x in enumerate(lines,1) if re.search(r'checkpoint_resumed|checkpoint info:',x)],
                errors=[dict(line=i,text=x) for i,x in enumerate(lines,1) if re.search(r'Traceback|\bnan\b|\binf\b|CUDA out of memory',x,re.I)],
                model_saved=next((x.split('model_saved=',1)[1] for x in lines if 'model_saved=' in x),None),
                eval_original=body.count('evaluation_mode=original'),
                eval_temporal_true=body.count('temporal_eval_active=True'),
                lr_values=list(dict.fromkeys(r['lr'] for r in train_rows if 'lr' in r)))


runs=[]; inventory=[]
for p in sorted((ROOT/'logs').iterdir(),key=lambda p:p.name.lower()):
    if not p.is_file():continue
    run=parse(p) if p.name in METHODS else None
    if run:
        run['id']=f'R{len(runs)+1:02d}'
        runs.append(run)
    inventory.append(dict(file=p.name,kind=('Train – '+run['group']) if run else 'Audit prototype; không có AUC theo epoch',
                          run_id=run['id'] if run else None,bytes=p.stat().st_size,
                          modified=datetime.fromtimestamp(p.stat().st_mtime).isoformat(sep=' ',timespec='seconds'),
                          sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
byfile={r['file']:r for r in runs}
pairs=[]
for method,old,new in PAIRS:
    a,b=byfile[old],byfile[new]
    pairs.append(dict(method=method,old=a['id'],new=b['id'],old_file=old,new_file=new,
                      delta_peak_pp=(b['peak']['auc1']-a['peak']['auc1'])*100,
                      delta_late_pp=(b['late_mean']-a['late_mean'])*100,
                      delta_last_pp=(b['last']['auc1']-a['last']['auc1'])*100))
data=dict(date='2026-09-24',runs=runs,pairs=pairs,inventory=inventory)
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print('RUNS',len(runs),'PRIMARY',sum(r['group']!='appendix' for r in runs),'EVALS',sum(len(r['rows']) for r in runs),'INVENTORY',len(inventory))
for p in pairs: print(json.dumps(p,ensure_ascii=True))
print('ERRORS',[(r['file'],r['errors']) for r in runs if r['errors']])
print('RESUME',[(r['file'],r['resume']) for r in runs if r['resume']])
