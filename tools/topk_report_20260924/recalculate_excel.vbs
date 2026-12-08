Option Explicit
Dim app, book, result, detail
On Error Resume Next
Set app = CreateObject("Excel.Application")
If Err.Number <> 0 Then
  WScript.Echo "CREATE FAILED: " & Err.Description
  WScript.Quit 1
End If
app.Visible = False
app.DisplayAlerts = False
app.EnableEvents = False
app.AutomationSecurity = 3
Set book = app.Workbooks.Open("D:\VAD-CLIP\VadCLIP\reports\topk_variants\KET_QUA_TOPK_P100_T4_2026-09-24_QUANH_DINH.xlsx", 0, False)
If Err.Number = 0 Then app.CalculateFullRebuild
If Err.Number = 0 Then book.Save
If Err.Number = 0 Then book.ExportAsFixedFormat 0, "D:\VAD-CLIP\VadCLIP\tmp\pdfs\topk_workbook_preview.pdf"
If Err.Number = 0 Then book.Save
result = Err.Number
detail = Err.Description
If IsObject(book) Then book.Close False
app.Quit
If result <> 0 Then
  WScript.Echo "FAILED: " & detail
  WScript.Quit 1
End If
WScript.Echo "SAVED: Excel recalculation and PDF preview complete."
