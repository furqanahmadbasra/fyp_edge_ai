# Updates every field (contents, list of figures, list of tables, captions, page numbers) and exports each v1.3 document
# to PDF with Microsoft Word. Lists are updated by index: a PowerShell foreach over Word's COM collections skips them.
# Usage: export_docs.ps1                         -> every document in Mid_Defense\1_Documents
#        export_docs.ps1 -Dir <repo>\Mid_Defense\3_Deep_Dives -Filter "*_PIPELINE_DEEP_DIVE.docx"   -> the deep dives
param([string]$Dir = (Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))) "Mid_Defense\1_Documents"), [string]$Filter = "Ternary_Diagnostic_*.docx")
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
    python (Join-Path $PSScriptRoot "link_pdfs.py") ([IO.Path]::ChangeExtension($_.FullName, ".pdf"))   # Word writes web addresses as plain text
  }
} finally { $word.Quit() }
