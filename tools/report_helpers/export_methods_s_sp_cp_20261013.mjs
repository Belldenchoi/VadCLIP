import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';

const root = 'D:/VAD-CLIP/VadCLIP';
const source = path.join(root, 'reports/topk_variants/BAO_CAO_TONG_HOP_PHUONG_PHAP_VA_KET_QUA_2026-10-09.md');
const output = path.join(root, 'reports/topk_variants/PHUONG_PHAP_S_SP_CP_2026-10-13.docx');
const markdown = await fs.readFile(source, 'utf8');
const sourceHash = crypto.createHash('sha256').update(markdown).digest('hex');
const start = markdown.indexOf('### 2.3. S ');
const end = markdown.indexOf('### 2.6.', start);
if (start < 0 || end < start) throw new Error('Cannot locate requested sections');
const excerpt = markdown.slice(start, end).trim();
const blocks = [];
const lines = excerpt.split(/\r?\n/);
for (let i = 0; i < lines.length;) {
  const line = lines[i];
  if (!line.trim()) { i++; continue; }
  if (line.startsWith('### ')) {
    blocks.push({type: 'heading', text: line.slice(4), newPage: line.startsWith('### 2.5.')});
    i++;
  } else if (line.startsWith('```')) {
    const content = [];
    i++;
    while (i < lines.length && !lines[i].startsWith('```')) content.push(lines[i++]);
    if (i >= lines.length) throw new Error('Unclosed code fence');
    blocks.push({type: 'code', text: content.join('\n').trimEnd()});
    i++;
  } else {
    const content = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !lines[i].startsWith('### ') && !lines[i].startsWith('```')) content.push(lines[i++]);
    blocks.push({type: 'paragraph', text: content.join(' ')});
  }
}
if (blocks.filter(b => b.type === 'heading').length !== 3) throw new Error('Expected three method sections');

const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const relationship = R + '/';
const xmlHead = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
const escape = value => value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const plain = text => text.replace(/\*\*(.*?)\*\*/g, '$1').replace(/`([^`]+)`/g, '$1');
const run = (text, extra = '') => '<w:r>' + (extra ? '<w:rPr>' + extra + '</w:rPr>' : '') + '<w:t xml:space="preserve">' + escape(text) + '</w:t></w:r>';
function inline(text) {
  return text.split(/(\*\*.*?\*\*|`[^`]+`)/g).filter(Boolean).map(piece => {
    if (piece.startsWith('**')) return run(piece.slice(2, -2), '<w:b/>');
    if (piece.startsWith('`')) return run(piece.slice(1, -1), '<w:rStyle w:val="InlineCode"/>');
    return run(piece);
  }).join('');
}
const paragraph = (text, style, extra = '', isInline = true) => '<w:p><w:pPr><w:pStyle w:val="' + style + '"/>' + extra + '</w:pPr>' + (isInline ? inline(text) : run(text)) + '</w:p>';
const style = (id, name, font, size, color, before, after, spacing, paragraphXml = '', runXml = '') =>
  '<w:style w:type="paragraph" w:styleId="' + id + '"><w:name w:val="' + name + '"/>' +
  (id === 'Normal' ? '' : '<w:basedOn w:val="Normal"/>') + '<w:next w:val="Normal"/><w:qFormat/>' +
  '<w:pPr><w:spacing w:before="' + before + '" w:after="' + after + '" w:line="' + spacing + '" w:lineRule="auto"/><w:widowControl/>' + paragraphXml + '</w:pPr>' +
  '<w:rPr><w:rFonts w:ascii="' + font + '" w:hAnsi="' + font + '" w:eastAsia="' + font + '" w:cs="' + font + '"/><w:sz w:val="' + size + '"/><w:szCs w:val="' + size + '"/><w:color w:val="' + color + '"/>' + runXml + '</w:rPr></w:style>';
const styles = xmlHead + '<w:styles xmlns:w="' + W + '"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:sz w:val="22"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:before="0" w:after="120" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>' +
  style('Normal', 'Normal', 'Calibri', 22, '202124', 0, 120, 300) +
  style('Title', 'Title', 'Calibri', 40, '202124', 0, 160, 280, '<w:keepNext/>', '<w:b/>') +
  style('Heading1', 'heading 1', 'Calibri', 32, '2E74B5', 360, 200, 300, '<w:keepNext/><w:keepLines/><w:outlineLvl w:val="0"/>', '<w:b/>') +
  style('Heading2', 'heading 2', 'Calibri', 26, '2E74B5', 280, 140, 300, '<w:keepNext/><w:keepLines/><w:outlineLvl w:val="1"/>', '<w:b/>') +
  style('Heading3', 'heading 3', 'Calibri', 24, '1F4D78', 200, 100, 300, '<w:keepNext/><w:keepLines/><w:outlineLvl w:val="2"/>', '<w:b/>') +
  style('CodeBlock', 'Code Block', 'Consolas', 20, '202124', 80, 160, 280, '<w:keepLines/><w:ind w:left="120" w:right="120"/><w:shd w:val="clear" w:fill="F4F6F9"/>') +
  style('HeaderFooter', 'Header and Footer', 'Calibri', 18, '667085', 0, 0, 240) +
  '<w:style w:type="character" w:styleId="InlineCode"><w:name w:val="Inline Code"/><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style></w:styles>';

let body = paragraph('PHƯƠNG PHÁP S, SP VÀ CP', 'Title');
for (const block of blocks) {
  if (block.type === 'heading') body += paragraph(block.text, 'Heading2', block.newPage ? '<w:pageBreakBefore/>' : '');
  else if (block.type === 'paragraph') body += paragraph(block.text, 'Normal');
  else body += '<w:p><w:pPr><w:pStyle w:val="CodeBlock"/></w:pPr>' + block.text.split('\n').map((line, i) => (i ? '<w:r><w:br/></w:r>' : '') + run(line)).join('') + '</w:p>';
}
body += '<w:sectPr><w:headerReference w:type="default" r:id="rHeader"/><w:footerReference w:type="default" r:id="rFooter"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>';
const document = xmlHead + '<w:document xmlns:w="' + W + '" xmlns:r="' + R + '"><w:body>' + body + '</w:body></w:document>';
const types = [['/word/document.xml', 'document.main'], ['/word/styles.xml', 'styles'], ['/word/header1.xml', 'header'], ['/word/footer1.xml', 'footer'], ['/word/settings.xml', 'settings']];
const files = {
  '[Content_Types].xml': xmlHead + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>' + types.map(([name, type]) => '<Override PartName="' + name + '" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.' + type + '+xml"/>').join('') + '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>',
  '_rels/.rels': xmlHead + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rDocument" Type="' + relationship + 'officeDocument" Target="word/document.xml"/><Relationship Id="rCore" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>',
  'word/_rels/document.xml.rels': xmlHead + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + [['rStyles', 'styles', 'styles.xml'], ['rHeader', 'header', 'header1.xml'], ['rFooter', 'footer', 'footer1.xml'], ['rSettings', 'settings', 'settings.xml']].map(([id, type, target]) => '<Relationship Id="' + id + '" Type="' + relationship + type + '" Target="' + target + '"/>').join('') + '</Relationships>',
  'word/document.xml': document,
  'word/styles.xml': styles,
  'word/header1.xml': xmlHead + '<w:hdr xmlns:w="' + W + '">' + paragraph('VadCLIP | Phương pháp S, SP và CP', 'HeaderFooter') + '</w:hdr>',
  'word/footer1.xml': xmlHead + '<w:ftr xmlns:w="' + W + '"><w:p><w:pPr><w:pStyle w:val="HeaderFooter"/><w:jc w:val="right"/></w:pPr>' + run('Trang ') + '<w:fldSimple w:instr="PAGE">' + run('1') + '</w:fldSimple></w:p></w:ftr>',
  'word/settings.xml': xmlHead + '<w:settings xmlns:w="' + W + '"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:updateFields w:val="true"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>',
  'docProps/core.xml': xmlHead + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Phương pháp S, SP và CP - VadCLIP</dc:title><dc:creator>Minh</dc:creator><dc:description>compact_reference_guide; memo_masthead; overrides: Title 20pt, CodeBlock Consolas 10pt, InlineCode Consolas 10pt, explicit page break before CP. Source sections 2.3-2.5 preserved.</dc:description><dcterms:created xsi:type="dcterms:W3CDTF">2026-10-13T00:00:00Z</dcterms:created></cp:coreProperties>'
};
const crcTable = Array.from({length: 256}, (_, n) => {
  let value = n;
  for (let k = 0; k < 8; k++) value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
  return value >>> 0;
});
const crc32 = bytes => {let crc = 0xffffffff; for (const byte of bytes) crc = crcTable[(crc ^ byte) & 255] ^ (crc >>> 8); return (crc ^ 0xffffffff) >>> 0;};
function zip(parts) {
  const local = [], central = [];
  let offset = 0;
  const date = ((2026 - 1980) << 9) | (10 << 5) | 13;
  for (const [name, content] of Object.entries(parts)) {
    const filename = Buffer.from(name), data = Buffer.from(content, 'utf8');
    const compressed = zlib.deflateRawSync(data), crc = crc32(data);
    const header = Buffer.alloc(30), record = Buffer.alloc(46);
    header.writeUInt32LE(0x04034b50, 0); header.writeUInt16LE(20, 4); header.writeUInt16LE(0x800, 6); header.writeUInt16LE(8, 8); header.writeUInt16LE(date, 12); header.writeUInt32LE(crc, 14); header.writeUInt32LE(compressed.length, 18); header.writeUInt32LE(data.length, 22); header.writeUInt16LE(filename.length, 26);
    record.writeUInt32LE(0x02014b50, 0); record.writeUInt16LE(20, 4); record.writeUInt16LE(20, 6); record.writeUInt16LE(0x800, 8); record.writeUInt16LE(8, 10); record.writeUInt16LE(date, 14); record.writeUInt32LE(crc, 16); record.writeUInt32LE(compressed.length, 20); record.writeUInt32LE(data.length, 24); record.writeUInt16LE(filename.length, 28); record.writeUInt32LE(offset, 42);
    local.push(header, filename, compressed); central.push(record, filename);
    offset += header.length + filename.length + compressed.length;
  }
  const directory = Buffer.concat(central), last = Buffer.alloc(22);
  last.writeUInt32LE(0x06054b50, 0); last.writeUInt16LE(Object.keys(parts).length, 8); last.writeUInt16LE(Object.keys(parts).length, 10); last.writeUInt32LE(directory.length, 12); last.writeUInt32LE(offset, 16);
  return Buffer.concat([...local, directory, last]);
}
await fs.writeFile(output, zip(files));
const qa = {source, sourceHash, output, preset: 'compact_reference_guide', blocks: blocks.map(b => ({...b, plainText: plain(b.text)})), renderStatus: 'pending', codeMaxColumns: Math.max(...blocks.filter(b => b.type === 'code').flatMap(b => b.text.split('\n').map(line => [...line].length)))};
await fs.writeFile(output.replace(/\.docx$/, '_QA.json'), JSON.stringify(qa, null, 2), 'utf8');
export const result = {output, headings: blocks.filter(b => b.type === 'heading').length, blocks: blocks.length, codeBlocks: blocks.filter(b => b.type === 'code').length, codeMaxColumns: qa.codeMaxColumns, bytes: (await fs.stat(output)).size};
