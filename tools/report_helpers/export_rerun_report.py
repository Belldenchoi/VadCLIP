"""Faithful Markdown to Word conversion; no result recomputation.

Preset: standard_business_brief; header: memo_masthead, no rule.
Named overrides: ReportTitle 23pt; NumericTable 9pt / 1.05 lines;
TableText 9.5pt; Code 9pt Consolas; table layouts sum to 9360 DXA.
"""
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Twips
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

SKILL = Path('C:/Users/Minh/.codex/plugins/cache/openai-primary-runtime/documents/26.715.12143/skills/documents')
sys.path.insert(0, str(SKILL / 'scripts'))
from table_geometry import apply_table_geometry

SOURCE = Path('D:/VAD-CLIP/VadCLIP/experiments/topk_variants/BAO_CAO_DAO_DONG_BASELINE_SOFT_TOPK_2026-09-12.md')
DEST = SOURCE.with_suffix('.docx')
source_text = SOURCE.read_text(encoding='utf-8')
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
sec.header_distance = sec.footer_distance = Inches(.492)

def style(name, size, color='222222', before=0, after=6, spacing=1.10, bold=False):
    s = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s.font.name = 'Calibri'
    s.font.size = Pt(size)
    s.font.bold = bold
    s.font.color.rgb = RGBColor.from_string(color)
    p = s.paragraph_format
    p.space_before, p.space_after = Pt(before), Pt(after)
    p.line_spacing = spacing
    p.widow_control = True
    return s

style('Normal', 11)
style('Title', 23, '0B2545', after=8, bold=True).paragraph_format.keep_with_next = True
style('Subtitle', 11, '555555', after=10)
for lvl, size, before, after, color in [(1,16,16,8,'2E74B5'), (2,13,12,6,'2E74B5'), (3,12,8,4,'1F4D78')]:
    style(f'Heading {lvl}', size, color, before, after, bold=True).paragraph_format.keep_with_next = True
style('TableText', 9.5, after=0, spacing=1.05)
style('NumericTable', 9, after=0, spacing=1.05)
style('TableCitation', 10, '555555', before=4, after=4)
style('Header', 9, '666666', after=0)
style('Footer', 9, '666666', after=0)
for name in ('ReportBullet', 'ReportNumber'):
    s=style(name, 11, after=8, spacing=280/240)
    s.paragraph_format.left_indent = Twips(720)
    s.paragraph_format.first_line_indent = Twips(-360)
    s.paragraph_format.tab_stops.add_tab_stop(Twips(720))

def el(tag, **attrs):
    e=OxmlElement('w:'+tag)
    for key,value in attrs.items(): e.set(qn('w:'+key), str(value))
    return e

numbering = doc.part.numbering_part.element
for aid, nid, fmt, label in [(40,40,'bullet','•'),(41,41,'decimal','%1.')]:
    a=el('abstractNum', abstractNumId=aid)
    a.append(el('multiLevelType', val='singleLevel'))
    level=el('lvl', ilvl=0)
    for child in [el('start',val=1),el('numFmt',val=fmt),el('lvlText',val=label),el('lvlJc',val='left')]: level.append(child)
    pp=el('pPr'); tabs=el('tabs'); tabs.append(el('tab',val='num',pos=720)); pp.append(tabs)
    pp.append(el('ind',left=720,hanging=360)); pp.append(el('spacing',before=0,after=160,line=280,lineRule='auto'))
    level.append(pp); a.append(level); numbering.append(a)
    n=el('num',numId=nid); n.append(el('abstractNumId',val=aid)); numbering.append(n)

header=sec.header.paragraphs[0]
header.style='Header'
header.add_run('VADCLIP  |  BASELINE VÀ SOFT TOP-K')
footer=sec.footer.paragraphs[0]
footer.style='Footer'; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('Trang ')
field=el('fldSimple',instr='PAGE'); footer._p.append(field)

pattern = re.compile(r'(\*\*.*?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))')
def inline(p, text):
    for piece in pattern.split(text):
        if not piece: continue
        if piece.startswith('**'):
            p.add_run(piece[2:-2]).bold=True
        elif piece.startswith('`'):
            r=p.add_run(piece[1:-1]); r.font.name='Consolas'; r.font.size=Pt(9)
        elif piece.startswith('['):
            m=re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)',piece)
            h=OxmlElement('w:hyperlink'); h.set(qn('r:id'),doc.part.relate_to(m[2],RT.HYPERLINK,is_external=True))
            r=el('r'); rp=el('rPr'); rp.append(el('color',val='2E74B5')); rp.append(el('u',val='single')); r.append(rp)
            t=el('t'); t.text=m[1]; r.append(t); h.append(r); p._p.append(h)
        else: p.add_run(piece)

widths = [[2200,4500,2660],[2500,1200,900,1300,1760,1700], [3300,1250,4810],
          [660,1450,1450,1450,1450,1450,1450],[2400,500,1292,1292,1292,1292,1292],
          [2800,1450,1550,1450,2110],[800,2140,2140,2140,2140],[3400,5960]]
expected_tables=[]
expected_paragraphs=[]
lines=source_text.splitlines()
i=0
while i<len(lines):
    line=lines[i].strip()
    if not line: i+=1; continue
    if line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            cells=[s.strip() for s in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells): rows.append(cells)
            i+=1
        index=len(expected_tables); expected_tables.append(rows)
        table=doc.add_table(rows=len(rows),cols=len(rows[0]))
        table.autofit=False
        borders=el('tblBorders')
        for edge in ('top','left','bottom','right','insideH','insideV'):
            borders.append(el(edge,val='single',sz=4,color='D2D7DC'))
        table._tbl.tblPr.append(borders)
        for ri,row in enumerate(rows):
            trpr=table.rows[ri]._tr.get_or_add_trPr(); trpr.append(el('cantSplit'))
            if ri==0: trpr.append(el('tblHeader'))
            for ci,text in enumerate(row):
                cell=table.cell(ri,ci); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p=cell.paragraphs[0]; p.style='NumericTable' if len(row)>=5 else 'TableText'
                inline(p,text)
                if ri==0:
                    cell._tc.get_or_add_tcPr().append(el('shd',fill='F2F4F7'))
                    p.paragraph_format.keep_with_next=True
                    for r in p.runs: r.bold=True
                if re.fullmatch(r'[+−-]?\d+(\.\d+)?', text): p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        apply_table_geometry(table, widths[index])
        continue
    heading=re.match(r'^(#{1,4})\s+(.*)',line)
    numbered=re.match(r'^\d+\.\s+(.*)',line)
    if heading:
        text=heading[2]; depth=len(heading[1])
        p=doc.add_paragraph(style='Title' if depth==1 else f'Heading {depth-1}')
    elif line.startswith('- ') or numbered:
        text=line[2:] if line.startswith('- ') else numbered[1]
        p=doc.add_paragraph(style='ReportBullet' if line.startswith('- ') else 'ReportNumber')
        np=el('numPr'); np.append(el('ilvl',val=0)); np.append(el('numId',val=40 if line.startswith('- ') else 41)); p._p.get_or_add_pPr().append(np)
    else:
        text=line; p=doc.add_paragraph(style='Subtitle' if line.startswith('Ngày tổng hợp:') else 'Normal')
    inline(p,text); expected_paragraphs.append(text)
    i+=1

doc.core_properties.title = 'Báo cáo dao động baseline và Soft Top-K'
doc.core_properties.subject = 'UCF-Crime: so sánh các lần chạy lại'
doc.core_properties.author = ''
doc.core_properties.keywords = 'VadCLIP, AUC1, baseline, Soft Top-K, rerun'
doc.save(DEST)

def plain(text):
    return re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',text.replace('**','').replace('`',''))
check=Document(DEST)
assert len(check.tables)==len(expected_tables)==8
assert len(check.paragraphs)==len(expected_paragraphs)
for actual,expected in zip(check.paragraphs,expected_paragraphs):
    assert actual.text==plain(expected),(actual.text,expected)
for ti,(table,rows) in enumerate(zip(check.tables,expected_tables)):
    assert len(table.rows)==len(rows)
    assert sum(widths[ti])==9360
    assert table._tbl.tblPr.find(qn('w:tblW')).get(qn('w:w'))=='9360'
    for ri,row in enumerate(rows):
        for ci,text in enumerate(row):
            assert table.cell(ri,ci).text==plain(text)
            assert table.cell(ri,ci)._tc.tcPr.find(qn('w:tcW')).get(qn('w:w'))==str(widths[ti][ci])
assert int(check.sections[0].page_width.twips)==12240
assert int(check.sections[0].left_margin.twips)==1440
print(f'PASS: {len(expected_paragraphs)} paragraphs, 8 tables, {sum(len(r) for r in expected_tables)} table rows; text and every table cell match Markdown.')
print(DEST)
