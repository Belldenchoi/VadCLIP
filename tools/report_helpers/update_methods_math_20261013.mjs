import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';

const root = 'D:/VAD-CLIP/VadCLIP';
const filename = path.join(root, 'reports/topk_variants/PHUONG_PHAP_S_SP_CP_2026-10-13.docx');
const qaFilename = filename.replace(/\.docx$/, '_QA.json');
const beforeBytes = await fs.readFile(filename);
const beforeHash = crypto.createHash('sha256').update(beforeBytes).digest('hex');
function unzip(bytes) {
  let end = bytes.length - 22;
  while (end >= 0 && bytes.readUInt32LE(end) !== 0x06054b50) end--;
  if (end < 0) throw new Error('ZIP directory not found');
  const count = bytes.readUInt16LE(end + 10), files = {};
  let offset = bytes.readUInt32LE(end + 16);
  for (let i = 0; i < count; i++) {
    if (bytes.readUInt32LE(offset) !== 0x02014b50) throw new Error('Bad ZIP record');
    const method = bytes.readUInt16LE(offset + 10), length = bytes.readUInt32LE(offset + 20);
    const nameLength = bytes.readUInt16LE(offset + 28), extraLength = bytes.readUInt16LE(offset + 30), commentLength = bytes.readUInt16LE(offset + 32);
    const local = bytes.readUInt32LE(offset + 42), name = bytes.subarray(offset + 46, offset + 46 + nameLength).toString('utf8');
    const start = local + 30 + bytes.readUInt16LE(local + 26) + bytes.readUInt16LE(local + 28);
    const compressed = bytes.subarray(start, start + length);
    if (method !== 0 && method !== 8) throw new Error('Unsupported ZIP compression');
    files[name] = (method === 8 ? zlib.inflateRawSync(compressed) : compressed).toString('utf8');
    offset += 46 + nameLength + extraLength + commentLength;
  }
  return files;
}
const files = unzip(beforeBytes);
let document = files['word/document.xml'];
if (document.includes('<m:oMath')) throw new Error('Document already contains equations; inspect before another edit');
const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const M = 'http://schemas.openxmlformats.org/officeDocument/2006/math';
const escape = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const decode = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&apos;/g, "'").replace(/&amp;/g, '&');
const control = '<m:ctrlPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></m:ctrlPr>';
const r = (text, upright = false) => '<m:r>' + (upright ? '<m:rPr><m:sty m:val="p"/></m:rPr>' : '') + '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><m:t xml:space="preserve">' + escape(text) + '</m:t></m:r>';
const sub = (base, index) => '<m:sSub><m:sSubPr>' + control + '</m:sSubPr><m:e>' + base + '</m:e><m:sub>' + index + '</m:sub></m:sSub>';
const sup = (base, index) => '<m:sSup><m:sSupPr>' + control + '</m:sSupPr><m:e>' + base + '</m:e><m:sup>' + index + '</m:sup></m:sSup>';
const subSup = (base, low, high) => '<m:sSubSup><m:sSubSupPr>' + control + '</m:sSubSupPr><m:e>' + base + '</m:e><m:sub>' + low + '</m:sub><m:sup>' + high + '</m:sup></m:sSubSup>';
const fraction = (num, den) => '<m:f><m:fPr><m:type m:val="bar"/>' + control + '</m:fPr><m:num>' + num + '</m:num><m:den>' + den + '</m:den></m:f>';
const delimiter = (inside, open = '(', close = ')') => '<m:d><m:dPr><m:begChr m:val="' + escape(open) + '"/><m:endChr m:val="' + escape(close) + '"/><m:grow m:val="1"/>' + control + '</m:dPr><m:e>' + inside + '</m:e></m:d>';
const norm = (inside, squared = false) => squared ? subSup(delimiter(inside, '‖', '‖'), r('2'), r('2')) : sub(delimiter(inside, '‖', '‖'), r('2'));
const func = (name, argument) => '<m:func><m:funcPr>' + control + '</m:funcPr><m:fName>' + r(name, true) + '</m:fName><m:e>' + delimiter(argument) + '</m:e></m:func>';
const sum = (low, high, expression) => '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/><m:grow m:val="1"/><m:subHide m:val="0"/><m:supHide m:val="' + (high ? '0' : '1') + '"/>' + control + '</m:naryPr><m:sub>' + low + '</m:sub><m:sup>' + (high || '') + '</m:sup><m:e>' + expression + '</m:e></m:nary>';
const max = (low, expression) => '<m:func><m:funcPr>' + control + '</m:funcPr><m:fName><m:limLow><m:limLowPr>' + control + '</m:limLowPr><m:e>' + r('max', true) + '</m:e><m:lim>' + low + '</m:lim></m:limLow></m:fName><m:e>' + expression + '</m:e></m:func>';
const loss = name => sub(r('L'), r(name, true));
const count = name => sub(r('n'), r(name, true));
const score = indices => subSup(r('p'), r(indices), r('C', true));
const ell = sub(r('ℓ'), r('a,b'));
const Ka = sub(r('K'), r('a'));
const Ia = sub(r('I'), r('a'));
const Tb = sub(r('T'), r('b'));
const ms = sub(r('m'), r('s'));
const math = expression => '<m:oMath>' + expression + '</m:oMath>';
const equations = [];
function display(id, latex, expression) {
  equations.push({id, latex});
  return '<w:p><w:pPr><w:pStyle w:val="Equation"/></w:pPr><m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>' + math(expression) + '</m:oMathPara></w:p>';
}
const textRun = text => '<w:r><w:t xml:space="preserve">' + escape(text) + '</w:t></w:r>';
const paragraph = content => '<w:p><w:pPr><w:pStyle w:val="Normal"/></w:pPr>' + content + '</w:p>';
const plainParagraph = text => paragraph(textRun(text));
const codeParagraph = text => '<w:p><w:pPr><w:pStyle w:val="CodeBlock"/></w:pPr>' + text.split('\n').map((line, i) => (i ? '<w:r><w:br/></w:r>' : '') + textRun(line)).join('') + '</w:p>';
const h = r('h'), f = r('f'), z = r('z'), mu = r('μ'), U = r('U');
const gCPca = subSup(r('g'), r('C', true), r('PCA', true));
const mlp2 = argument => '<m:func><m:funcPr>' + control + '</m:funcPr><m:fName>' + sub(r('mlp', true), r('2')) + '</m:fName><m:e>' + delimiter(argument) + '</m:e></m:func>';
const encode = func('encode_video', r('x'));
const sg = argument => func('stopgrad', argument);
const centered = delimiter(z + r('−') + mu);
const hinge = sub(delimiter(ms + r('+') + max(r('1≤j≤') + Tb, score('b,j')) + r('−') + score('a,i'), '[', ']'), r('+'));
const replacements = [
  display('ranking_pair', '\\ell_{a,b}=\\frac{1}{K_a}\\sum_{i\\in I_a}[m_s+\\max_{1\\le j\\le T_b}p^C_{b,j}-p^C_{a,i}]_+', ell + r('=') + fraction(r('1'), Ka) + sum(r('i∈') + Ia, '', hinge)) +
  display('ranking_average', 'L_{snippet}=\\frac{1}{n_A n_N}\\sum_{a=1}^{n_A}\\sum_{b=1}^{n_N}\\ell_{a,b}', loss('snippet') + r('=') + fraction(r('1'), count('A') + count('N')) + sum(r('a=1'), count('A'), sum(r('b=1'), count('N'), ell))) +
  paragraph(textRun('Trong đó ') + math(count('A')) + textRun(' và ') + math(count('N')) + textRun(' là số video Anomaly và Normal trong batch; ') + math(Ia) + textRun(' là tập chỉ số Top-K của video Anomaly a, ') + math(Ka + r('=') + delimiter(Ia, '|', '|')) + textRun('. ') + math(ms + r('=0,1')) + textRun('; ') + math(sub(delimiter(r('x'), '[', ']'), r('+')) + r('=') + func('max', r('0,x'))) + textRun('. Score ') + math(score('a,i')) + textRun(' là xác suất sigmoid từ C.')),
  display('loss_S', 'L_S=L_R+0{,}1L_{snippet}', loss('S') + r('=') + loss('R') + r('+0,1') + loss('snippet')),
  display('pca_normalization', 'z=\\frac{f}{\\lVert f\\rVert_2}', z + r('=') + fraction(f, norm(f))) +
  display('pca_residual', 'e(f)=\\lVert(z-\\mu)-UU^{\\mathsf T}(z-\\mu)\\rVert_2^2', func('e', f) + r('=') + norm(centered + r('−') + U + sup(U, r('T', true)) + centered, true)) +
  plainParagraph('Ở đây f là feature đưa vào PCA, z là feature sau chuẩn hóa L2; μ là mean Normal và các cột của U là các phương PCA được giữ. SP dùng feature chung encode_video; CP dùng feature C trước classifier.'),
  display('loss_SP', 'L_{SP}=L_R+0{,}1L_{snippet}+0{,}01(L_{normal}+L_{residual})', loss('SP') + r('=') + loss('R') + r('+0,1') + loss('snippet') + r('+0,01') + delimiter(loss('normal') + r('+') + loss('residual'))),
  display('shared_feature', 'h=\\operatorname{encode\\_video}(x)', h + r('=') + encode) +
  display('C_PCA_feature', 'g_C^{PCA}=\\operatorname{stopgrad}(h)+\\operatorname{mlp}_2(\\operatorname{stopgrad}(h))', gCPca + r('=') + sg(h) + r('+') + mlp2(sg(h))) +
  plainParagraph('stopgrad(h) tương ứng detach(h) trong code: giữ giá trị feature nhưng chặn gradient PCA về encoder chung.') +
  codeParagraph('C forward:    h + mlp2(h) → classifier → logits1 → C Hard Top-K / BCE\nA forward:    logits2 → Conv1D k3 → segment → A MIL loss\n              raw 1-P(Normal) → 0,05 × TV A\nPCA C:        detach(h) → mask padding → h_detached + mlp2(h_detached)\n              → L2 normalization → normal-subspace PCA loss') +
  display('loss_CP', 'L_{CP}=L_R+0{,}01(L_{normal,C}+L_{residual,C})', loss('CP') + r('=') + loss('R') + r('+0,01') + delimiter(loss('normal,C') + r('+') + loss('residual,C')))
];
const paragraphs = [...document.matchAll(/<w:p>[\s\S]*?<\/w:p>/g)].map(m => m[0]);
const code = paragraphs.filter(p => p.includes('<w:pStyle w:val="CodeBlock"/>'));
if (code.length !== 5) throw new Error('Expected the original five formula/flow blocks');
const signatures = ['L_snippet', 'L_S =', 'e(h) =', 'L_SP =', 'L_CP ='];
for (let i = 0; i < code.length; i++) {
  if (!code[i].includes(signatures[i])) throw new Error('Unexpected formula block ' + i);
  document = document.replace(code[i], replacements[i]);
}

const inlineFormulas = [
  {text: 'L_PCA = L_normal + L_residual', expression: loss('PCA') + r('=') + loss('normal') + r('+') + loss('residual')},
  {text: 'h + mlp2(h)', expression: h + r('+') + mlp2(h)},
  {text: 'h = encode_video(x)', expression: h + r('=') + encode},
  {text: 'L_normal', expression: loss('normal')},
  {text: 'L_residual', expression: loss('residual')}
];
let inlineChanges = 0;
document = document.replace(/<w:r>(?:<w:rPr>[\s\S]*?<\/w:rPr>)?<w:t(?:\s[^>]*)?>[\s\S]*?<\/w:t><\/w:r>/g, whole => {
  const textMatch = whole.match(/<w:t(?:\s[^>]*)?>([\s\S]*?)<\/w:t>/);
  const text = decode(textMatch[1]);
  const properties = whole.match(/<w:rPr>[\s\S]*?<\/w:rPr>/)?.[0] || '';
  if (!inlineFormulas.some(item => text.includes(item.text))) return whole;
  const originalText = chunk => '<w:r>' + properties + '<w:t xml:space="preserve">' + escape(chunk) + '</w:t></w:r>';
  let remaining = text, result = '';
  while (remaining) {
    let first = null, position = Infinity;
    for (const item of inlineFormulas) {
      const p = remaining.indexOf(item.text);
      if (p >= 0 && p < position) {first = item; position = p;}
    }
    if (!first) { result += originalText(remaining); break; }
    if (position) result += originalText(remaining.slice(0, position));
    result += math(first.expression);
    inlineChanges++;
    remaining = remaining.slice(position + first.text.length);
  }
  return result;
});
// Flow diagrams retain code formatting; their inline feature expression also
// uses a real equation object, keeping the original label and arrow sequence.
document = document.replace('xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"', 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:m="' + M + '"');
files['word/document.xml'] = document;
files['word/styles.xml'] = files['word/styles.xml'].replace('</w:styles>', '<w:style w:type="paragraph" w:styleId="Equation"><w:name w:val="Equation"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepLines/><w:spacing w:before="80" w:after="160" w:line="300" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style></w:styles>');
files['word/settings.xml'] = files['word/settings.xml'].replace('<w:settings xmlns:w="' + W + '">', '<w:settings xmlns:w="' + W + '" xmlns:m="' + M + '">').replace('</w:settings>', '<m:mathPr><m:mathFont m:val="Cambria Math"/><m:dispDef/><m:wrapIndent m:val="0"/></m:mathPr></w:settings>');

const crcTable = Array.from({length: 256}, (_, n) => {let v = n; for (let k = 0; k < 8; k++) v = v & 1 ? 0xedb88320 ^ (v >>> 1) : v >>> 1; return v >>> 0;});
const crc32 = data => {let crc = 0xffffffff; for (const byte of data) crc = crcTable[(crc ^ byte) & 255] ^ (crc >>> 8); return (crc ^ 0xffffffff) >>> 0;};
function zip(parts) {
  const local = [], central = [];
  let offset = 0;
  const date = ((2026 - 1980) << 9) | (10 << 5) | 13;
  for (const [name, text] of Object.entries(parts)) {
    const nameBytes = Buffer.from(name), data = Buffer.from(text, 'utf8'), compressed = zlib.deflateRawSync(data), crc = crc32(data);
    const h = Buffer.alloc(30), c = Buffer.alloc(46);
    h.writeUInt32LE(0x04034b50, 0); h.writeUInt16LE(20, 4); h.writeUInt16LE(0x800, 6); h.writeUInt16LE(8, 8); h.writeUInt16LE(date, 12); h.writeUInt32LE(crc, 14); h.writeUInt32LE(compressed.length, 18); h.writeUInt32LE(data.length, 22); h.writeUInt16LE(nameBytes.length, 26);
    c.writeUInt32LE(0x02014b50, 0); c.writeUInt16LE(20, 4); c.writeUInt16LE(20, 6); c.writeUInt16LE(0x800, 8); c.writeUInt16LE(8, 10); c.writeUInt16LE(date, 14); c.writeUInt32LE(crc, 16); c.writeUInt32LE(compressed.length, 20); c.writeUInt32LE(data.length, 24); c.writeUInt16LE(nameBytes.length, 28); c.writeUInt32LE(offset, 42);
    local.push(h, nameBytes, compressed); central.push(c, nameBytes); offset += h.length + nameBytes.length + compressed.length;
  }
  const directory = Buffer.concat(central), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(Object.keys(parts).length, 8); end.writeUInt16LE(Object.keys(parts).length, 10); end.writeUInt32LE(directory.length, 12); end.writeUInt32LE(offset, 16);
  return Buffer.concat([...local, directory, end]);
}
const backup = path.join(root, 'tools/report_helpers/qa_s_sp_cp/BEFORE_NATIVE_EQUATIONS_' + beforeHash.slice(0, 12) + '.docx');
await fs.mkdir(path.dirname(backup), {recursive: true});
await fs.writeFile(backup, beforeBytes, {flag: 'wx'}).catch(error => {if (error.code !== 'EEXIST') throw error;});
const afterBytes = zip(files);
const staging = filename + '.tmp';
await fs.writeFile(staging, afterBytes);
await fs.rename(staging, filename);
const qa = JSON.parse((await fs.readFile(qaFilename, 'utf8')).replace(/^\uFEFF/, ''));
qa.originalSourceBlocks = qa.blocks;
delete qa.blocks;
qa.blocksNote = 'originalSourceBlocks preserves the Markdown input; formulas now use native Word OMML and include notation definitions.';
qa.equations = equations;
qa.mathFormatting = {nativeWordEquations: true, displayEquationCount: equations.length, inlineReplacements: inlineChanges, font: 'Cambria Math', sizePt: 12, beforeSha256: beforeHash, afterSha256: crypto.createHash('sha256').update(afterBytes).digest('hex'), backup};
qa.structuralQA = 'pending native-equation validation';
qa.renderStatus = 'pending';
await fs.writeFile(qaFilename, JSON.stringify(qa, null, 2), 'utf8');
export const result = {output: filename, bytes: afterBytes.length, displayEquations: equations.length, inlineReplacements: inlineChanges, backup};
