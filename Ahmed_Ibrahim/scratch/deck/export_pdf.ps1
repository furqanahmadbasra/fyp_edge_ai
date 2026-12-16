param([string]$Pptx, [string]$Pdf)
$ErrorActionPreference = "Stop"
$pp = New-Object -ComObject PowerPoint.Application
try {
    $deck = $pp.Presentations.Open($Pptx, $true, $false, $false)
    $deck.SaveAs($Pdf, 32)
    Write-Output ("slides: " + $deck.Slides.Count)
    $deck.Close()
}
finally {
    $pp.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($pp) | Out-Null
}
