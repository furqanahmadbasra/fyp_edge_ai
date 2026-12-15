# Updates every field (contents, list of figures, list of tables, captions, page numbers) and exports each v1.3 document
# to PDF with Microsoft Word. Lists are updated by index: a PowerShell foreach over Word's COM collections skips them.
# Usage: export_docs.ps1                         -> the v1.3 G2 documents
#        export_docs.ps1 -Dir <repo root> -Filter "*_PIPELINE_DEEP_DIVE.docx"   -> the deep dives
param([string]$Dir = (Split-Path -Parent $PSScriptRoot), [string]$Filter = "Ternary_Diagnostic_*_v1.4.docx")
$dir = $Dir
$word = New-Object -ComObject Word.Application; $word.Visible = $false; $word.DisplayAlerts = 0
try {
  Get-ChildItem $dir -Filter $Filter | ForEach-Object {
    $doc = $word.Documents.Open($_.FullName)
    for ($k = 0; $k -lt 2; $k++) {
      $doc.Fields.Update() | Out-Null
      for ($i = 1; $i -le $doc.TablesOfContents.Count; $i++) { $doc.TablesOfContents.Item($i).Update() | Out-Null }
      for ($i = 1; $i -le $doc.TablesOfFigures.Count; $i++) { $doc.TablesOfFigures.Item($i).Update() | Out-Null }
      for ($s = 1; $s -le $doc.Sections.Count; $s++) { $sec = $doc.Sections.Item($s)
        for ($h = 1; $h -le 3; $h++) { $sec.Headers.Item($h).Range.Fields.Update() | Out-Null; $sec.Footers.Item($h).Range.Fields.Update() | Out-Null } }
    }
    $doc.Save(); $doc.ExportAsFixedFormat([IO.Path]::ChangeExtension($_.FullName, ".pdf"), 17)
    "{0}: {1} pages" -f $_.Name, $doc.ComputeStatistics(2); $doc.Close()
  }
} finally { $word.Quit() }
