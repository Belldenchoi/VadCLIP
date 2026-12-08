"""Compact results and adjacent evaluations around each compared run's peak."""
from pathlib import Path
import sys,json,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/'deps'))
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.pagebreak import Break

D=json.loads((HERE/'analysis.json').read_text(encoding='utf-8'))
BY={r['file']:r for r in D['runs']}
OUT=ROOT/'reports/topk_variants/KET_QUA_TOPK_P100_T4_2026-09-24_GOOGLE_SHEETS.xlsx'
rows=[]
for p in D['pairs']:
    old,new=BY[p['old_file']],BY[p['new_file']]
    rows.append((p['method'],old,new))
rows.append(('Segment C/A + Conv1D k3 + TV C/A',None,BY['smooth_ca_conv1d.txt']))
for _,old,new in rows:
    for r in (old,new):
        if r:assert hashlib.sha256((ROOT/'logs'/r['file']).read_bytes()).hexdigest()==r['sha256']

w=Workbook();s=w.active;s.title='Ket_qua'
s.append(['Phương pháp','P100 — AUC1 cao nhất','T4 — AUC1 cao nhất','T4 − P100 (điểm %)','Epoch đỉnh P100','Epoch đỉnh T4'])
for method,old,new in rows:
    i=s.max_row+1
    s.append([method,old['peak']['auc1'] if old else None,new['peak']['auc1'],f'=(C{i}-B{i})*100' if old else None,old['peak']['epoch'] if old else None,new['peak']['epoch']])
    for c in ['B','C']:s[f'{c}{i}'].number_format='0.0000%'
    s[f'D{i}'].number_format='+0.0000;-0.0000;0.0000'
    s.row_dimensions[i].height=34
for row in s:
    for c in row:
        c.font=Font(name='Calibri',size=11,color='202020')
        c.alignment=Alignment(vertical='center',wrap_text=True,horizontal='left' if c.column==1 else 'center')
        if c.row==1:
            c.fill=PatternFill('solid',fgColor='17365D');c.font=Font(name='Calibri',size=11,bold=True,color='FFFFFF')
        elif c.row%2==0:c.fill=PatternFill('solid',fgColor='F0F4F8')
for i,width in enumerate([48,23,23,24,20,20],1):s.column_dimensions[get_column_letter(i)].width=width
s.row_dimensions[1].height=34
s.freeze_panes='B2';s.auto_filter.ref=s.dimensions
s.sheet_view.showGridLines=False
s.page_setup.orientation='landscape';s.page_setup.paperSize=s.PAPERSIZE_A4
s.sheet_properties.pageSetUpPr.fitToPage=True
s.page_setup.fitToWidth=1;s.page_setup.fitToHeight=1;s.print_area=s.dimensions
near=w.create_sheet('Quanh_dinh')
near.append(['Phương pháp','GPU','Vị trí so với đỉnh','Lần đánh giá','Epoch','Batch (log)','Step (log)','AUC1','Dòng log','File log'])
group=0
for summary_row,(method,old,new) in enumerate(rows,2):
    for peak_col,r in [('B',old),('C',new)]:
        if r is None:continue
        group+=1
        peak_idx=next(i for i,x in enumerate(r['rows']) if x['index']==r['peak']['index'])
        for j in range(max(0,peak_idx-2),min(len(r['rows']),peak_idx+3)):
            x=r['rows'][j];offset=j-peak_idx
            label='Đỉnh' if offset==0 else f'Trước {-offset}' if offset<0 else f'Sau {offset}'
            near.append([method,r['gpu'],label,x['index'],x['epoch'],x['batch'],x['step'],x['auc1'],x['line'],r['file']])
            i=near.max_row
            for c in near[i]:
                c.font=Font(name='Calibri',size=11,bold=offset==0,color='202020')
                c.alignment=Alignment(vertical='center',wrap_text=True,horizontal='left' if c.column in [1,10] else 'center')
                c.fill=PatternFill('solid',fgColor='E2F0D9' if offset==0 else 'F0F4F8' if group%2 else 'FFFFFF')
            near[f'H{i}'].number_format='0.0000%'
            near.row_dimensions[i].height=34
        if group%6==0:near.row_breaks.append(Break(id=near.max_row))
for c in near[1]:
    c.fill=PatternFill('solid',fgColor='17365D');c.font=Font(name='Calibri',size=11,bold=True,color='FFFFFF')
    c.alignment=Alignment(vertical='center',wrap_text=True,horizontal='left')
for i,width in enumerate([47,10,19,15,10,14,14,18,13,56],1):near.column_dimensions[get_column_letter(i)].width=width
near.row_dimensions[1].height=34
near.freeze_panes='D2';near.auto_filter.ref=near.dimensions;near.sheet_view.showGridLines=False
near.page_setup.orientation='landscape';near.page_setup.paperSize=near.PAPERSIZE_A3
near.sheet_properties.pageSetUpPr.fitToPage=True
near.page_setup.fitToWidth=1;near.page_setup.fitToHeight=0
near.print_title_rows='1:1';near.print_area=near.dimensions
w.save(OUT)

# Keep the method report's workbook pointer accurate after sheet removal.
md=ROOT/'reports/topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md'
text=md.read_text(encoding='utf-8')
lines=text.splitlines()
for i,line in enumerate(lines):
    if line.startswith('**Kết quả thực nghiệm'):
        lines[i]=f'**Kết quả thực nghiệm nằm trong [file Excel đối chiếu P100–T4]({OUT.name})**: sheet `Ket_qua` ghi AUC1 cao nhất, epoch tương ứng và chênh lệch trước/sau rerun; sheet `Quanh_dinh` ghi tối đa 2 lần đánh giá trước và 2 lần sau lần đạt đỉnh đầu tiên của mỗi log, kèm vị trí nguồn.'
md.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('SAVED',OUT)
print(f'2 sheets; 8 methods; {group} logs; {near.max_row-1} adjacent evaluations; no narrative or charts')
