# PennyLane training baseline, n = 10..15, seed 0 (run on an otherwise idle machine)
Set-Location $PSScriptRoot
$out = "results\paper_data\train-pennylane"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($n in 10..15) {
    Write-Host "$(Get-Date -Format T) n=$n"
    & .\venv-bench\Scripts\python.exe train_baseline_pennylane.py --qubits $n --seed 0 *> "$out\n$n.txt"
}
Write-Host "$(Get-Date -Format T) done"
