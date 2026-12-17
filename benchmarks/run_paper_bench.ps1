# Runs every timing experiment for the paper, one after another (nothing else
# should run on the machine meanwhile).  Output: results\paper_data\<config>.txt
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$out = "results\paper_data"
New-Item -ItemType Directory -Force $out | Out-Null
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"      # 0 = A100, 1 = RTX 4090
Remove-Item Env:QC_VERBOSE -ErrorAction SilentlyContinue

$gpu = @{ "a100" = "0"; "rtx4090" = "1"; "both" = "0,1" }
foreach ($prec in "double", "float") {
    foreach ($dev in "a100", "rtx4090", "both", "cpu") {
        $tag = "$prec-$dev"
        $sd = "$out\state-$tag"
        New-Item -ItemType Directory -Force $sd | Out-Null
        if ($dev -eq "cpu") { $exe = ".\paper_bench_cpu_$prec.exe"; Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue }
        else { $exe = ".\paper_bench_$prec.exe"; $env:CUDA_VISIBLE_DEVICES = $gpu[$dev] }
        Write-Host "$(Get-Date -Format T) $tag"
        & $exe --reps 20 --exp "single,batch,depth,grad,state" --state-dir $sd *> "$out\qc-$tag.txt"
    }
}
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
foreach ($fw in "qiskit", "pennylane") {
    Write-Host "$(Get-Date -Format T) $fw"
    & .\venv-bench\Scripts\python.exe bench_baselines.py $fw --reps 20 --exp "single,batch,depth,grad,energy" --state-dir "$out\state-$fw" *> "$out\$fw.txt"
}
Write-Host "$(Get-Date -Format T) done"
