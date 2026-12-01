param(
    [string]$Docx,
    [string]$Pdf
)
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false, $false)
    if ($doc.CompatibilityMode -lt 15) { $doc.Convert() }
    foreach ($name in @("TOC 1", "TOC 2", "Table of Figures")) {
        $st = $doc.Styles.Item($name)
        $st.Font.Name = "Times New Roman"
        $st.Font.Size = 12
        $st.Font.Color = 0
        $st.ParagraphFormat.SpaceBefore = 0
        $st.ParagraphFormat.SpaceAfter = 3
        $st.ParagraphFormat.LineSpacingRule = 0
        $st.ParagraphFormat.Alignment = 0
    }
    $doc.Styles.Item("TOC 1").ParagraphFormat.LeftIndent = 0
    $doc.Styles.Item("TOC 2").ParagraphFormat.LeftIndent = 21.6
    for ($pass = 0; $pass -lt 2; $pass++) {
        $doc.Repaginate()
        $null = $doc.Fields.Update()
        foreach ($t in $doc.TablesOfContents) { $t.Update() }
        foreach ($t in $doc.TablesOfFigures) { $t.Update() }
    }
    foreach ($s in $doc.Sections) {
        foreach ($f in $s.Footers) { $null = $f.Range.Fields.Update() }
    }
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1, $true, $true, $false)
    Write-Output ("pages: " + $doc.ComputeStatistics(2))
    Write-Output ("words: " + $doc.ComputeStatistics(0))
    Write-Output ("compat mode: " + $doc.CompatibilityMode)
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
