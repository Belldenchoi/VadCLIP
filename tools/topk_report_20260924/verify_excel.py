from pathlib import Path
import json,sys,math,re,hashlib
from zipfile import ZipFile
from xml.etree import ElementTree as ET
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'deps'))
from openpyxl import load_workbook
d=json.loads((HERE/'analysis.json').read_text(encoding='utf-8'))
by={r['file']:r for r in d['runs']}
p=ROOT/'reports/topk_variants/KET_QUA_TOPK_P100_T4_2026-09-24_GOOGLE_SHEETS.xlsx'
w=load_workbook(p,data_only=True);f=load_workbook(p,data_only=False)
assert w.sheetnames==['Ket_qua','Quanh_dinh']
s=w.active
assert (s.max_row,s.max_column)==(9,6)
assert not f.active._charts and not f.active.merged_cells.ranges
for i,pair in enumerate(d['pairs'],2):
    old,new=by[pair['old_file']],by[pair['new_file']]
    for col,val in {'B':old['peak']['auc1'],'C':new['peak']['auc1'],'E':old['peak']['epoch'],'F':new['peak']['epoch']}.items():
        assert math.isclose(s[f'{col}{i}'].value,val,abs_tol=1e-10),(col,i,val)
    assert f.active[f'D{i}'].data_type=='f'
    assert f.active[f'D{i}'].value==f'=(C{i}-B{i})*100'
    assert math.isclose((s[f'C{i}'].value-s[f'B{i}'].value)*100,pair['delta_peak_pp'],abs_tol=1e-10)
assert s['B9'].value is None and s['D9'].value is None and s['E9'].value is None
assert math.isclose(s['C9'].value,by['smooth_ca_conv1d.txt']['peak']['auc1'],abs_tol=1e-12)
assert all(c.data_type!='e' and c.comment is None for row in s for c in row)
near=w['Quanh_dinh'];expected=[]
for pair in d['pairs']:
    expected.extend([by[pair['old_file']],by[pair['new_file']]])
expected.append(by['smooth_ca_conv1d.txt'])
row=2;peaks=0
for run in expected:
    source=ROOT/'logs'/run['file']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==run['sha256']
    source_lines=source.read_text(encoding='utf-8-sig').splitlines()
    k=next(j for j,x in enumerate(run['rows']) if x['index']==run['peak']['index'])
    for j in range(max(0,k-2),min(len(run['rows']),k+3)):
        x=run['rows'][j]
        for col,key in [('D','index'),('E','epoch'),('F','batch'),('G','step'),('H','auc1'),('I','line')]:
            actual=near[f'{col}{row}'].value
            assert actual==x[key] or (isinstance(actual,float) and math.isclose(actual,x[key],abs_tol=1e-12)),(row,col)
        assert near[f'J{row}'].value==run['file']
        match=re.search(r'AUC1\s*[:=]\s*([0-9.]+)',source_lines[x['line']-1])
        assert match and math.isclose(float(match.group(1)),x['auc1'],abs_tol=1e-12),(run['file'],x['line'])
        assert (near[f'C{row}'].value=='Đỉnh')==(j==k)
        if j==k:peaks+=1
        row+=1
assert row==near.max_row+1 and peaks==15
assert all(c.data_type!='e' for sheet in w for cells in sheet for c in cells)
assert all(c.hyperlink is None for sheet in f for cells in sheet for c in cells)
ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with ZipFile(p) as z:
    xml=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    assert xml.find('s:hyperlinks',ns) is None
    for i in range(2,10):
        for col in ['B','C']:
            if col=='B' and i==9:continue
            cell=xml.find(f'.//s:c[@r="{col}{i}"]',ns)
            assert cell is not None and cell.get('t')=='n'
            assert 0<float(cell.find('s:v',ns).text)<1
print('PASS import structure: 15 numeric AUC cells; zero hyperlinks; standard arithmetic formulas')
print(f'PASS: 8 result rows, 7 delta formulas checked independently, {row-2} adjacent evaluations from 15 unchanged logs; original AUC1 lines verified')
print('LIMITATION: native Google Sheets import not tested; formula values independently verified from numeric inputs.')
