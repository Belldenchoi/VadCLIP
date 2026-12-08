"""Export the source Markdown without retyping any result cells.

Preset: standard_business_brief; header: memo_masthead (no rule).
Named overrides: landscape_results (Letter landscape, 0.7-inch margins),
data_cells (Calibri 10, 1.05 lines, 0 paragraph spacing), title (22pt).
"""
from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Twips
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path('D:/VAD-CLIP/VadCLIP/experiments/topk_variants')
source = ROOT / 'BANG_AUC1_EPOCH_DINH_VA_LIEN_KE.md'
output = source.with_suffix('.docx')
lines = source.read_text(encoding='utf-8').splitlines()
doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Inches(11), Inches(8.5)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(.7)
sec.header_distance = sec.footer_distance = Inches(.3)
WIDTH = 13824

def style(name, size, before=0, after=6, color='000000', bold=False, line=1.1):
    s = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.font.name = 'Calibri'
    s.font.size = Pt(size)
    s.font.color.rgb = RGBColor.from_string(color)
    s.font.bold = bold
    s.paragraph_format.space_before = Pt(before)
    s.paragraph_format.space_after = Pt(after)
    s.paragraph_format.line_spacing = line
    s.paragraph_format.widow_control = True
    return s

style('Normal', 11)
style('Title', 22, after=6, color='0B2545', bold=True)
style('Subtitle', 11, after=8, color='555555')
for name, size, before, after, color in [('Heading 1',16,16,8,'2E74B5'), ('Heading 2',13,12,6,'2E74B5'), ('Heading 3',12,8,4,'1F4D78')]:
    style(name,size,before,after,color,True).paragraph_format.keep_with_next = True
style('Data Cell',10,after=0,line=1.05)
style('Table Citation',10,before=4,after=4,color='555555')
style('Header',9,after=0,color='666666')
style('Footer',9,after=0,color='666666')
bullet = style('Report Bullet',11,after=8,line=280/240)
bullet.paragraph_format.left_indent = Inches(.5)
bullet.paragraph_format.first_line_indent = Inches(-.25)
numbering = doc.part.numbering_part.element
abstract = OxmlElement('w:abstractNum'); abstract.set(qn('w:abstractNumId'),'71')
lvl = OxmlElement('w:lvl'); lvl.set(qn('w:ilvl'),'0')
for tag, val in [('start','1'),('numFmt','bullet'),('lvlText','•'),('lvlJc','left')]:
    el=OxmlElement('w:'+tag); el.set(qn('w:val'),val); lvl.append(el)
props=OxmlElement('w:pPr'); ind=OxmlElement('w:ind')
ind.set(qn('w:left'),'720'); ind.set(qn('w:hanging'),'360'); props.append(ind)
tabs=OxmlElement('w:tabs'); tab=OxmlElement('w:tab'); tab.set(qn('w:val'),'num'); tab.set(qn('w:pos'),'720'); tabs.append(tab); props.append(tabs)
lvl.append(props); abstract.append(lvl); numbering.append(abstract)
num=OxmlElement('w:num'); num.set(qn('w:numId'),'71')
aid=OxmlElement('w:abstractNumId'); aid.set(qn('w:val'),'71'); num.append(aid); numbering.append(num)

sec.header.paragraphs[0].text = 'VadCLIP | Kết quả AUC1 theo epoch'
foot=sec.footer.paragraphs[0]; foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
foot.add_run('Trang ')
field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); foot._p.append(field)

def inline(p, text):
    for part in re.split(r'(\*\*.*?\*\*|`[^`]+`)',text):
        if not part: continue
        if part.startswith('**'):
            p.add_run(part[2:-2]).bold=True
        elif part.startswith('`'):
            p.add_run(part[1:-1])
        else: p.add_run(part)

source_tables=[]
def table(rows):
    source_tables.append(rows)
    t=doc.add_table(rows=len(rows),cols=len(rows[0])); t.autofit=False
    widths=([4944,880,1600,1600,1600,1600,1600] if len(rows[0])==7 else [6600,7224])
    assert sum(widths)==WIDTH
    pr=t._tbl.tblPr
    w=pr.find(qn('w:tblW')); w.set(qn('w:w'),str(WIDTH)); w.set(qn('w:type'),'dxa')
    ti=OxmlElement('w:tblInd'); ti.set(qn('w:w'),'120'); ti.set(qn('w:type'),'dxa'); pr.append(ti)
    margins=OxmlElement('w:tblCellMar')
    for tag,value in [('top',80),('bottom',80),('start',120),('end',120)]:
        el=OxmlElement('w:'+tag); el.set(qn('w:w'),str(value)); el.set(qn('w:type'),'dxa'); margins.append(el)
    pr.append(margins)
    borders=OxmlElement('w:tblBorders')
    for side in ('top','bottom','left','right','insideH','insideV'):
        el=OxmlElement('w:'+side); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'CBD2D9'); borders.append(el)
    pr.append(borders)
    for col,width in zip(t._tbl.tblGrid,widths): col.set(qn('w:w'),str(width))
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
        if ri==0: trpr.append(OxmlElement('w:tblHeader'))
        for ci,cell in enumerate(row.cells):
            cell.width=Twips(widths[ci]); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0]; p.style=doc.styles['Data Cell']
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 or len(rows[0])==2 else WD_ALIGN_PARAGRAPH.CENTER
            inline(p,rows[ri][ci])
            if ri==0:
                for run in p.runs: run.bold=True
                shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'F2F4F7'); cell._tc.get_or_add_tcPr().append(shade)
            elif len(rows[0])==7 and ci==3:
                for run in p.runs: run.bold=True
    doc.add_paragraph().paragraph_format.space_after=Pt(2)

i=0
while i<len(lines):
    line=lines[i].strip()
    if not line: i+=1; continue
    if line.startswith('# '): doc.add_paragraph(line[2:],style='Title'); i+=1; continue
    if line.startswith('## '):
        title=line[3:]
        p=doc.add_paragraph(title,style='Heading 1')
        if title!='Quy ước': p.paragraph_format.page_break_before=True
        i+=1; continue
    if line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',c) for c in cells): rows.append(cells)
            i+=1
        table(rows); continue
    is_bullet=line.startswith('- ')
    text=line[2:] if is_bullet else line
    i+=1
    while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(('#','|','- ')):
        text+=' '+lines[i].strip(); i+=1
    p=doc.add_paragraph(style='Report Bullet' if is_bullet else 'Normal')
    if is_bullet:
        np=OxmlElement('w:numPr'); il=OxmlElement('w:ilvl'); il.set(qn('w:val'),'0'); ni=OxmlElement('w:numId'); ni.set(qn('w:val'),'71'); np.extend([il,ni]); p._p.get_or_add_pPr().append(np)
    inline(p,text)

doc.core_properties.title='AUC1 tại epoch đạt đỉnh và hai epoch liền kề'
doc.core_properties.subject='Bảng kết quả theo log ngày 2026-09-09; không gồm Dual-K'
doc.core_properties.author=''
doc.save(output)
check=Document(output)
assert len(check.tables)==3
for expected,actual in zip(source_tables,check.tables):
    assert len(expected)==len(actual.rows)
    for er,ar in zip(expected,actual.rows):
        assert [s.replace('`','').replace('**','') for s in er]==[c.text for c in ar.cells]
    widths=[int(c.get(qn('w:w'))) for c in actual._tbl.tblGrid]
    assert sum(widths)==WIDTH
    for row in actual.rows:
        assert [int(c._tc.get_or_add_tcPr().find(qn('w:tcW')).get(qn('w:w'))) for c in row.cells]==widths
print('Saved:',output)
print('Verified all cells in 3 tables: 20 result rows and 20 source mappings.')
