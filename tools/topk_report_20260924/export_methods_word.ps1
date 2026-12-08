$ErrorActionPreference='Stop'
$root='D:\VAD-CLIP\VadCLIP'
$source=Join-Path $root 'reports\topk_variants\BAO_CAO_TONG_HOP_PHUONG_PHAP_TOPK_P100_T4_2026-09-24.md'
$output=[IO.Path]::ChangeExtension($source,'.docx')
$lines=[IO.File]::ReadAllLines($source,[Text.Encoding]::UTF8)
$w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
$m='http://schemas.openxmlformats.org/officeDocument/2006/math'
$r='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
$rels=[Collections.Generic.List[string]]::new()
$body=[Text.StringBuilder]::new()
$script:linkId=10
function Escape-Xml([string]$s){[Security.SecurityElement]::Escape($s)}
function Run([string]$s,[string]$props=''){'<w:r><w:rPr>'+$props+'</w:rPr><w:t xml:space="preserve">'+(Escape-Xml $s)+'</w:t></w:r>'}
function Inline([string]$s,[string]$extra='') {
    $b=[Text.StringBuilder]::new();$last=0
    foreach($match in [regex]::Matches($s,'\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\(([^)]+)\)')){
        [void]$b.Append((Run $s.Substring($last,$match.Index-$last) $extra))
        if($match.Groups[1].Success){[void]$b.Append((Inline $match.Groups[1].Value ($extra+'<w:b/>')))}
        elseif($match.Groups[2].Success){[void]$b.Append((Run $match.Groups[2].Value ($extra+'<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="19"/>')))}
        else {
            $script:linkId++;$id='rId'+$script:linkId
            $target=$match.Groups[4].Value
            $rels.Add('<Relationship Id="'+$id+'" Type="'+$r+'/hyperlink" Target="'+(Escape-Xml $target)+'" TargetMode="External"/>')
            [void]$b.Append('<w:hyperlink r:id="'+$id+'">'+(Inline $match.Groups[3].Value ($extra+'<w:color w:val="2E74B5"/><w:u w:val="single"/>'))+'</w:hyperlink>')
        }
        $last=$match.Index+$match.Length
    }
    [void]$b.Append((Run $s.Substring($last) $extra));$b.ToString()
}
function Para([string]$s,[string]$style='Normal',[string]$ppr=''){
    '<w:p><w:pPr><w:pStyle w:val="'+$style+'"/>'+$ppr+'</w:pPr>'+(Inline $s)+'</w:p>'
}
function MathPlain([string]$s){'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">'+(Escape-Xml $s)+'</m:t></m:r>'}
function MathRun([string]$s){
    $b=[Text.StringBuilder]::new();$last=0
    foreach($match in [regex]::Matches($s,'([A-Za-z∑λ]+̃?)_(\{[^}]+\}|[A-Za-z]+)(?:\^(\{[^}]+\}|[A-Za-z0-9]+))?')){
        [void]$b.Append((MathPlain $s.Substring($last,$match.Index-$last)))
        $base=MathPlain $match.Groups[1].Value;$sub=MathPlain $match.Groups[2].Value.Trim('{}')
        if($match.Groups[3].Success){
            [void]$b.Append('<m:sSubSup><m:e>'+$base+'</m:e><m:sub>'+$sub+'</m:sub><m:sup>'+(MathPlain $match.Groups[3].Value.Trim('{}'))+'</m:sup></m:sSubSup>')
        }else{[void]$b.Append('<m:sSub><m:e>'+$base+'</m:e><m:sub>'+$sub+'</m:sub></m:sSub>')}
        $last=$match.Index+$match.Length
    }
    [void]$b.Append((MathPlain $s.Substring($last)));$b.ToString()
}
function Fraction([string]$num,[string]$den){'<m:f><m:num>'+(MathRun $num)+'</m:num><m:den>'+(MathRun $den)+'</m:den></m:f>'}
function Equation([string]$xml){'<w:p><w:pPr><w:pStyle w:val="Equation"/></w:pPr><m:oMathPara><m:oMathParaPr><m:jc m:val="left"/></m:oMathParaPr><m:oMath>'+$xml+'</m:oMath></m:oMathPara></w:p>'}
# Editable Office Math. Named override: split long displays into two equations for portrait width.
$maths=@(
    ((Equation (MathRun 'I_c = TopKIndices(x_{:,c}, K)'))+(Equation ((MathRun 'z_c = ')+(Fraction '1' 'K')+(MathRun ' ∑_{t∈I_c} x_{t,c}')))),
    ((Equation ((MathRun 'w_t = ')+(Fraction 'exp(x_t/τ)' '∑_{j∈I} exp(x_j/τ)')))+(Equation (MathRun 'z = ∑_{t∈I} w_t x_t'))),
    ((Equation (MathRun 'K_r = min(T, max(1, ⌈rT⌉))'))+(Equation ((MathRun 'z = ')+(Fraction '1' '|𝒦|')+(MathRun ' ∑_{K∈𝒦} MeanTopK(x, K)')))),
    (Equation ((MathRun 'ω = clip(1 − mean(S_n) − ')+(Fraction 'mean|ΔS_n| + mean|ΔS_p|' '2')+(MathRun ', 0, 1)'))),
    (Equation (MathRun 'K = clip(⌊ω · #{t : S_{p,t} ≥ 0.9}⌋, 1, min(T_n, T_p))')),
    (Equation ((MathRun 'x̃_{t,c} = ')+(Fraction 'x_{t−1,c} + x_{t,c} + x_{t+1,c}' '3'))),
    ((Equation ((MathRun 'm_{s,c} = ')+(Fraction '1' 'K')+(MathRun ' ∑_{j=0}^{K−1} x̃_{s+j,c}')))+(Equation (MathRun 'z_c = max_{0≤s≤T−K} m_{s,c}'))),
    (Equation ((MathRun 'L_TV(p) = ')+(Fraction '1' 'T−1')+(MathRun ' ∑_{t=1}^{T−1} |p_{t+1} − p_t|'))),
    (Equation (MathRun 'L = L_C + L_A + L_text + λ_C L_{TV,C} + λ_A L_{TV,A}'))
)
$tableCount=0;$mathCount=0;$headingCount=0;$numId=2
for($i=0;$i -lt $lines.Length;$i++){
    $line=$lines[$i]
    if([string]::IsNullOrWhiteSpace($line)){continue}
    if($line.StartsWith('```')){
        $kind=$line.Substring(3);$code=[Collections.Generic.List[string]]::new();$i++
        while($i -lt $lines.Length -and -not $lines[$i].StartsWith('```')){$code.Add($lines[$i]);$i++}
        if($kind -eq 'math'){[void]$body.Append($maths[$mathCount]);$mathCount++}
        else{
            foreach($c in $code){[void]$body.Append('<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr>'+(Run $c)+'</w:p>')}
        }
        continue
    }
    if($line.StartsWith('|')){
        $tableCount++;$records=[Collections.Generic.List[object]]::new()
        while($i -lt $lines.Length -and $lines[$i].StartsWith('|')){
            $cells=@($lines[$i].Trim().Trim('|').Split('|') | ForEach-Object {$_.Trim()})
            if($cells[0] -notmatch '^:?-+:?$'){$records.Add($cells)}
            $i++
        };$i--
        $widths=switch($tableCount){1{@(3100,6260)}2{@(2880,1080,1080,1080,1080,1080,1080)}3{@(1700,3700,3960)}4{@(2400,1600,1600,3760)}5{@(2500,6860)}}
        $grid=($widths | ForEach-Object {'<w:gridCol w:w="'+$_+'"/>'}) -join ''
        $borders=(@('top','left','bottom','right','insideH','insideV') | ForEach-Object {'<w:'+$_+' w:val="single" w:sz="4" w:color="CDD5DE"/>'}) -join ''
        [void]$body.Append('<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblInd w:w="120" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblBorders>'+$borders+'</w:tblBorders><w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'+$grid+'</w:tblGrid>')
        for($row=0;$row -lt $records.Count;$row++){
            $header=if($row -eq 0){'<w:tblHeader/>'}else{''}
            [void]$body.Append('<w:tr><w:trPr><w:cantSplit/>'+$header+'</w:trPr>')
            for($col=0;$col -lt $widths.Count;$col++){
                $fill=if($row -eq 0){'<w:shd w:fill="E8EEF5"/>'}else{''}
                $bold=if($row -eq 0){'<w:b/>'}else{''}
                [void]$body.Append('<w:tc><w:tcPr><w:tcW w:w="'+$widths[$col]+'" w:type="dxa"/>'+$fill+'<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:pStyle w:val="TableText"/></w:pPr>'+(Inline $records[$row][$col] $bold)+'</w:p></w:tc>')
            }
            [void]$body.Append('</w:tr>')
        }
        [void]$body.Append('</w:tbl>');continue
    }
    if($line -match '^(#{1,3}) (.*)$'){
        $level=$Matches[1].Length;$txt=$Matches[2]
        $style=if($level -eq 1){'Title'}else{'Heading'+($level-1)}
        if($level -eq 2){$headingCount++}
        if($txt.StartsWith('9. ')){$numId=3}
        [void]$body.Append((Para $txt $style));continue
    }
    if($line -match '^(-|\d+\.) (.*)$'){
        $n=if($Matches[1] -eq '-'){1}else{$numId}
        [void]$body.Append((Para $Matches[2] 'List' ('<w:numPr><w:ilvl w:val="0"/><w:numId w:val="'+$n+'"/></w:numPr>')));continue
    }
    [void]$body.Append((Para $line))
}
if($mathCount -ne 9 -or $tableCount -ne 5 -or $headingCount -ne 9){throw 'Source structure mismatch'}
function Style([string]$id,[int]$size,[string]$color,[int]$before,[int]$after,[string]$more='', [string]$rp=''){
    '<w:style w:type="paragraph" w:styleId="'+$id+'"><w:name w:val="'+$id+'"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="'+$before+'" w:after="'+$after+'" w:line="300" w:lineRule="auto"/>'+$more+'</w:pPr><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="'+$size+'"/><w:color w:val="'+$color+'"/>'+$rp+'</w:rPr></w:style>'
}
$styles='<w:styles xmlns:w="'+$w+'"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:widowControl/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:spacing w:before="0" w:after="120" w:line="300" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/><w:color w:val="202020"/></w:rPr></w:style>'
$styles+=(Style 'Title' 44 '17365D' 0 200 '<w:keepNext/>' '<w:b/>')
$styles+=(Style 'Heading1' 32 '2E74B5' 360 200 '<w:keepNext/><w:outlineLvl w:val="0"/>' '<w:b/>')
$styles+=(Style 'Heading2' 26 '2E74B5' 280 140 '<w:keepNext/><w:outlineLvl w:val="1"/>' '<w:b/>')
$styles+=(Style 'Heading3' 24 '1F4D78' 200 100 '<w:keepNext/><w:outlineLvl w:val="2"/>' '<w:b/>')
$styles+=(Style 'List' 22 '202020' 0 80)
$styles+=(Style 'TableText' 20 '202020' 0 40)
$styles+=(Style 'Equation' 22 '202020' 80 100 '<w:keepLines/>')
$styles+=(Style 'Code' 15 '202020' 0 0 '<w:keepNext/><w:keepLines/>' '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
$styles+='</w:styles>'
$numbering='<w:numbering xmlns:w="'+$w+'">'
foreach($n in 1..3){
    $fmt=if($n -eq 1){'bullet'}else{'decimal'};$marker=if($n -eq 1){'•'}else{'%1.'}
    $numbering+='<w:abstractNum w:abstractNumId="'+$n+'"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="'+$fmt+'"/><w:lvlText w:val="'+$marker+'"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="540"/></w:tabs><w:ind w:left="540" w:hanging="270"/></w:pPr></w:lvl></w:abstractNum>'
}
foreach($n in 1..3){$numbering+='<w:num w:numId="'+$n+'"><w:abstractNumId w:val="'+$n+'"/></w:num>'};$numbering+='</w:numbering>'
$sect='<w:sectPr><w:headerReference w:type="default" r:id="rId4"/><w:footerReference w:type="default" r:id="rId5"/><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'
$doc='<w:document xmlns:w="'+$w+'" xmlns:r="'+$r+'" xmlns:m="'+$m+'"><w:body>'+$body.ToString()+$sect+'</w:body></w:document>'
$relationships='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
foreach($spec in @(@('1','styles','styles.xml'),@('2','numbering','numbering.xml'),@('3','settings','settings.xml'),@('4','header','header1.xml'),@('5','footer','footer1.xml'))){$relationships+='<Relationship Id="rId'+$spec[0]+'" Type="'+$r+'/'+$spec[1]+'" Target="'+$spec[2]+'"/>'}
$relationships+=($rels -join '')+'</Relationships>'
$types='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
foreach($spec in @(@('document','document.main'),@('styles','styles'),@('numbering','numbering'),@('settings','settings'),@('header1','header'),@('footer1','footer'))){$types+='<Override PartName="/word/'+$spec[0]+'.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.'+$spec[1]+'+xml"/>'};$types+='</Types>'
$parts=@{
    '[Content_Types].xml'=$types
    '_rels/.rels'='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="'+$r+'/officeDocument" Target="word/document.xml"/></Relationships>'
    'word/document.xml'=$doc
    'word/_rels/document.xml.rels'=$relationships
    'word/styles.xml'=$styles
    'word/numbering.xml'=$numbering
    'word/settings.xml'='<w:settings xmlns:w="'+$w+'"><w:defaultTabStop w:val="720"/><w:updateFields w:val="true"/></w:settings>'
    'word/header1.xml'='<w:hdr xmlns:w="'+$w+'"><w:p><w:r><w:rPr><w:sz w:val="18"/><w:color w:val="666666"/></w:rPr><w:t>VadCLIP | Tổng hợp phương pháp Top-K</w:t></w:r></w:p></w:hdr>'
    'word/footer1.xml'='<w:ftr xmlns:w="'+$w+'"><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/><w:color w:val="666666"/></w:rPr><w:t xml:space="preserve">Trang </w:t></w:r><w:fldSimple w:instr="PAGE"><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>'
}
Add-Type -AssemblyName System.IO.Compression
$stream=[IO.File]::Open($output,[IO.FileMode]::Create)
$zip=[IO.Compression.ZipArchive]::new($stream,[IO.Compression.ZipArchiveMode]::Create)
try{foreach($name in $parts.Keys){
    [xml]$check=$parts[$name]
    $entry=$zip.CreateEntry($name);$writer=[IO.StreamWriter]::new($entry.Open(),[Text.UTF8Encoding]::new($false))
    try{$writer.Write($parts[$name])}finally{$writer.Dispose()}
}}finally{$zip.Dispose();$stream.Dispose()}
[xml]$xml=$doc;$ns=[Xml.XmlNamespaceManager]::new($xml.NameTable);$ns.AddNamespace('w',$w);$ns.AddNamespace('m',$m)
$tables=$xml.SelectNodes('//w:tbl',$ns)
foreach($table in $tables){
    $sum=0;foreach($col in $table.SelectNodes('w:tblGrid/w:gridCol',$ns)){$sum+=[int]$col.GetAttribute('w',$w)}
    if($sum -ne 9360){throw 'Table grid width mismatch'}
    foreach($row in $table.SelectNodes('w:tr',$ns)){
        $sum=0;foreach($cell in $row.SelectNodes('w:tc/w:tcPr/w:tcW',$ns)){$sum+=[int]$cell.GetAttribute('w',$w)}
        if($sum -ne 9360){throw 'Table row width mismatch'}
    }
}
$counts=@($tables | ForEach-Object {$_.SelectNodes('w:tr',$ns).Count})
if(($counts -join ',') -ne '10,3,15,9,14'){throw ('Table source row mismatch: '+($counts -join ','))}
$flat=($xml.SelectNodes('//w:t',$ns) | ForEach-Object {$_.InnerText}) -join ''
foreach($line in $lines){
    if($line -match '^#{1,3} (.*)$' -and -not $flat.Contains($Matches[1])){throw 'Heading missing'}
}
Write-Output "SAVED: $output"
Write-Output ('PASS: 9 sections; 5 tables; table rows '+($counts -join ',')+'; 9 math blocks; '+$xml.SelectNodes('//m:oMath',$ns).Count+' editable equations; all XML parts valid; 9360-DXA table geometry')
