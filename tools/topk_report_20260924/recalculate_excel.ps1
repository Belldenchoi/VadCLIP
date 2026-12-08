$ErrorActionPreference = 'Stop'
$root = 'D:\VAD-CLIP\VadCLIP'
$bookPath = Join-Path $root 'reports\topk_variants\KET_QUA_TOPK_P100_T4_2026-09-24.xlsx'
$pdfDir = Join-Path $root 'tmp\pdfs'
New-Item -ItemType Directory -Path $pdfDir -Force | Out-Null
$excel = $null
$book = $null
try {
    $excel = New-Object -ComObject Excel.Application
    $excel.Visible = $false
    $excel.DisplayAlerts = $false
    $excel.EnableEvents = $false
    $excel.AutomationSecurity = 3
    $book = $excel.Workbooks.Open($bookPath, 0, $false)
    $excel.CalculateFullRebuild()
    $book.Save()
    $pdfPath = Join-Path $pdfDir 'topk_workbook_preview.pdf'
    $book.ExportAsFixedFormat(0, $pdfPath)
    Write-Output "SAVED AND RECALCULATED: $bookPath"
    Write-Output "PREVIEW: $pdfPath"
} finally {
    if ($null -ne $book) { $book.Close($false); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($book) }
    if ($null -ne $excel) { $excel.Quit(); [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($excel) }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
