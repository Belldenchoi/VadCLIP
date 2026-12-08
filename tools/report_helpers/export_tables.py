"""Export report tables; compact_reference_guide + memo_masthead.

Named overrides: landscape matrix (12960 DXA), table text 10pt/1.10,
source table text 9pt/1.05, compact title 22pt. Numeric content is preserved.
"""
import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Twips
from docx.enum.section import WD_SECTION_START, WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(r'D:\VAD-CLIP\VadCLIP')
SRC = ROOT / 'experiments/topk_variants/TEMPORAL_SMOOTHING_DESIGN.md'
OUT = ROOT / 'experiments/topk_variants/BANG_KET_QUA_AUC1_2026-09-05.docx'
text = SRC.read_text(encoding='utf-8')

def clean(s):
    return s.replace('**', '').replace('`', '')

def read_table(section):
    chunk = text.split(section, 1)[1].split('\n### ', 1)[0]
    rows = []
    started = False
    for line in chunk.splitlines():
        if line.startswith('|'):
            started = True
            cells = [s.strip() for s in line.strip('|').split('|')]
            if not all(re.fullmatch(r'[-: ]+', c) for c in cells):
                rows.append(cells)
        elif started:
            break
    return rows

mapping = read_table('### 7.1.')
peaks = read_table('### 7.2.')
matrix = read_table('### 7.3.')
history = read_table('### 7.5.')
assert len(peaks) == 12 and len(matrix) == 7 and len(mapping) == 12
assert all('dual' not in c.lower() for table in (mapping, peaks, matrix, history) for row in table for c in row)

# Check every displayed matrix value and peak directly against the source logs.
records = {}
for name, _, filename in mapping[1:]:
    epoch = batch = None
    found = []
    for line in (ROOT / clean(filename)).read_text(encoding='utf-8-sig').splitlines():
        m = re.search(r'epoch=(\d+)/\d+ batch=(\d+)/\d+', line)
        old = re.search(r'epoch:\s*(\d+)\s*\|\s*step:\s*(\d+)', line)
        if m:
            epoch, batch = map(int, m.groups())
        elif old:
            epoch, step = map(int, old.groups())
            batch = step // 128
        auc = re.search(r'AUC1[=:]\s*([\d.]+)', line)
        if auc:
            assert epoch is not None
            found.append((epoch, batch, float(auc[1]) * 100))
    records[name] = found

for _, name, auc, at, delta in peaks[1:]:
    best = max(records[name], key=lambda r: r[2])
    assert f'{best[2]:.4f}%' == clean(auc), (name, best, auc)
    assert at == f'{best[0]} / {best[1]}'
    base = max(r[2] for r in records['Baseline gốc'] if r[0] == best[0])
    assert abs(float(delta.split()[0]) - (best[2] - base)) < 0.000051

names = [row[1] for row in peaks[1:]]
col_names = [mapping[i][0] for i in [1, 9, 10, 11, 2, 3, 4, 5, 6, 7, 8]]
assert len(col_names) == len(matrix[0]) - 1
epochs = [int(r[0].split()[0]) for r in matrix[1:]]
cross = [['Phương pháp'] + [f'Epoch {e}' for e in epochs]]
for name in names:
    ci = col_names.index(name) + 1
    cross.append([name] + [row[ci] for row in matrix[1:]])
for e, row in zip(epochs, matrix[1:]):
    for name, val in zip(col_names, row[1:]):
        observed = max(r[2] for r in records[name] if r[0] == e)
        assert f'{observed:.4f}' == clean(val), (name, e, observed, val)

doc = Document()
for style_name, size, color, before, after in [
    ('Normal', 11, '222222', 0, 6), ('Title', 22, '0B2545', 0, 8),
    ('Subtitle', 10, '667085', 0, 6), ('Heading 1', 16, '2E74B5', 18, 10),
    ('Heading 2', 13, '2E74B5', 14, 7), ('Heading 3', 12, '1F4D78', 10, 5),
]:
    s = doc.styles[style_name]
    s.font.name, s.font.size, s.font.color.rgb = 'Calibri', Pt(size), RGBColor.from_string(color)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.line_spacing = 1.25
    if style_name.startswith('Heading'):
        s.paragraph_format.keep_with_next = True

def setup(section, landscape=False):
    section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = (Inches(11), Inches(8.5)) if landscape else (Inches(8.5), Inches(11))
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    section.header_distance = section.footer_distance = Inches(.492)

setup(doc.sections[0])
head = doc.sections[0].header.paragraphs[0]
head.add_run('VadCLIP | Bảng kết quả AUC1').font.size = Pt(9)
foot = doc.sections[0].footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
foot.add_run('Trang ').font.size = Pt(9)
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); foot._p.append(fld)

def note(s):
    p = doc.add_paragraph(s)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.1
    for r in p.runs:
        r.font.size = Pt(9)
    return p

def table(rows, widths, numeric_from=1, font_size=10):
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    t.autofit = False
    pr = t._tbl.tblPr
    w = pr.find(qn('w:tblW')); w.set(qn('w:type'), 'dxa'); w.set(qn('w:w'), str(sum(widths)))
    indent = OxmlElement('w:tblInd'); indent.set(qn('w:type'), 'dxa'); indent.set(qn('w:w'), '120'); pr.append(indent)
    margins = OxmlElement('w:tblCellMar')
    for name, val in [('top',80),('bottom',80),('start',120),('end',120)]:
        el=OxmlElement('w:'+name); el.set(qn('w:w'),str(val)); el.set(qn('w:type'),'dxa'); margins.append(el)
    pr.append(margins)
    borders = OxmlElement('w:tblBorders')
    for side in ('top','left','bottom','right','insideH','insideV'):
        el=OxmlElement('w:'+side); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'CCD5E1'); borders.append(el)
    pr.append(borders)
    for c, width in zip(t.columns,widths): c.width=Twips(width)
    for ri, (row, vals) in enumerate(zip(t.rows,rows)):
        rp=row._tr.get_or_add_trPr()
        rp.append(OxmlElement('w:cantSplit'))
        if ri==0: rp.append(OxmlElement('w:tblHeader'))
        for ci,(cell,val,width) in enumerate(zip(row.cells,vals,widths)):
            cell.width=Twips(width)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]
            p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(2)
            p.paragraph_format.line_spacing=1.1
            if ci>=numeric_from: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            r=p.add_run(clean(val)); r.font.size=Pt(font_size)
            r.bold=ri==0 or '**' in val
            if ri==0:
                r.font.color.rgb=RGBColor.from_string('0B2545')
                sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'E8EEF5'); cell._tc.get_or_add_tcPr().append(sh)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

doc.add_paragraph('BẢNG KẾT QUẢ AUC1', 'Title')
doc.add_paragraph('UCF-Crime • Cập nhật 05/09/2026', 'Subtitle')
doc.add_heading('Peak AUC1 của từng phương pháp', 1)
note('Peak là AUC1 cao nhất của mỗi run. Chênh lệch được tính với AUC1 cao nhất của baseline tại cùng epoch đạt peak; đơn vị: điểm phần trăm.')
peak_rows = [peaks[0][:]] + [r[:] for r in peaks[1:]]
peak_rows[0][4] = 'Chênh lệch với gốc cùng epoch'
for row in peak_rows[1:]: row[4]=row[4].replace(' pp','')
table(peak_rows,[850,3450,1500,1360,2200],numeric_from=2)
note('Top-K đoạn liên tiếp có trọng số là kết quả lịch sử; khác phiên bản code và cách kiểm tra evaluator so với các run mới.')

sec=doc.add_section(WD_SECTION_START.NEW_PAGE); setup(sec,True)
doc.add_heading('So sánh chéo tại các epoch xuất hiện peak',1)
note('Mỗi ô là AUC1 cao nhất trong epoch tương ứng (%). In đậm: giá trị lớn nhất giữa các phương pháp trong cùng cột epoch.')
table(cross,[4260]+[1450]*6)

doc.add_page_break()
doc.add_heading('Tên phương pháp và file log',1)
table(mapping,[3500,5360,4100],numeric_from=3,font_size=9)
doc.add_heading('Kết quả tham khảo: bắt đầu từ epoch 6',2)
hist=[r[:] for r in history]
hist[0][3]='Chênh lệch với gốc cùng epoch'
for r in hist[1:]: r[3]=r[3].replace(' pp','')
table(hist,[7100,1660,1660,2540],font_size=9)
note('Chênh lệch tính bằng điểm phần trăm. Hai log này không có dòng kiểm tra temporal_eval_active và được giữ ở bảng tham khảo riêng.')

doc.core_properties.title='Bảng kết quả AUC1 và so sánh chéo'
doc.core_properties.subject='Bảng trích từ TEMPORAL_SMOOTHING_DESIGN.md ngày 05/09/2026'
doc.save(OUT)
print(f'PASS: {len(names)} peaks and {len(names)*len(epochs)} matrix values match logs; DOCX: {OUT}')
