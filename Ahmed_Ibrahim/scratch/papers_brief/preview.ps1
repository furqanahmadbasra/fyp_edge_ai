$ErrorActionPreference = "Stop"
$docx = "D:\Downloads\fyp\Key_Papers_Summary_and_Architectures.docx"
$scratch = "C:\Users\DELL\AppData\Local\Temp\claude\d--Downloads-fyp\f5db4702-cc23-4a0f-8e07-b309ca61dca8\scratchpad"
$pdf = Join-Path $scratch "papers_preview.pdf"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    # read-only, no conversion prompts, no recent-files entry
    $doc = $word.Documents.Open($docx, $false, $true, $false)
    $doc.ExportAsFixedFormat($pdf, 17)
    Write-Output ("pages: " + $doc.ComputeStatistics(2))
    $doc.Close($false)
}
finally { $word.Quit() }
$env:PYTHONIOENCODING = "utf-8"
python -c "import pymupdf,glob,os; [os.remove(f) for f in glob.glob(r'$scratch\pp_*.png')]; d=pymupdf.open(r'$pdf'); [d[i].get_pixmap(dpi=60).save(r'$scratch\pp_%02d.png'%(i+1)) for i in range(len(d))]"
