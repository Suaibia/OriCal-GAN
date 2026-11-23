# ============================================================================================
#  OriCal-GAN - publication experiment grid  (Windows PowerShell, run from the clagan folder)
#
#  Usage (one stage at a time; every stage is resumable - stop with Ctrl+C and re-run any time):
#     .venv\Scripts\Activate.ps1
#     .\run_publication.ps1 -Stage 0      # smoke test (5-10 min)  <- ALWAYS FIRST
#     .\run_publication.ps1 -Stage 1      # leakage metrics for the runs you already have (~30 min)
#     .\run_publication.ps1 -Stage 2      # Oxford-102: new baselines + seeds 3-4   (~19 runs)
#     .\run_publication.ps1 -Stage 3      # Oxford-102 with the D4 group (K = 8)     (~12 runs)
#     .\run_publication.ps1 -Stage 4      # CUB-200 birds (download data first, README Step 7)
#     .\run_publication.ps1 -Stage 5      # 128 px main table (longest)
#
#  If PowerShell refuses to run scripts:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#  After each stage the tables are in runs\results_tables.md and the log in logs\stageN.log
# ============================================================================================
param([Parameter(Mandatory = $true)][int]$Stage)
$ErrorActionPreference = "Continue"   # python warnings on stderr must not stop the grid
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs\stage$Stage.log"

# common settings used for the 64 px Oxford-102 runs (64 px, 20 epochs, 2000 eval captions)
$C64 = @("--imsize", "64", "--ngf", "32", "--ndf", "32", "--epochs", "20", "--max-gen", "2000")

function Grid($dataset, $variants, $seeds, $extra) {
    $cmd = @("-m", "clagan.run_experiments", "--dataset", $dataset, "--variants") + $variants +
           @("--seeds") + $seeds + $extra
    Write-Host ">>> python $($cmd -join ' ')"
    python @cmd 2>&1 | Tee-Object -FilePath $log -Append
}

switch ($Stage) {
    0 { python -m clagan.smoke_test 2>&1 | Tee-Object -FilePath $log }
    1 {
        # adds RotLeak / RotLeak_gap / RotLeak_sym_gap to every finished run (same 2000 captions as before)
        Get-ChildItem runs -Directory | Where-Object { Test-Path "$($_.FullName)\eval.json" } | ForEach-Object {
            Write-Host ">>> leakage: $($_.Name)"
            python -m clagan.evaluate $_.FullName --max-gen 2000 --leak-only 2>&1 | Tee-Object -FilePath $log -Append
        }
        python -m clagan.aggregate runs 2>&1 | Tee-Object -FilePath $log -Append
    }
    2 {
        # main Oxford-102 table: 5 seeds; Hou et al. discrepancy baseline; LA-Marg ablation (3 seeds)
        Grid "flowers" @("la", "cla", "cla_csa", "disc", "disc_csa") @("0", "1", "2", "3", "4") $C64
        Grid "flowers" @("marg", "la_csa") @("0", "1", "2") $C64
    }
    3 {
        # NEW: larger transformation group. Theory: hard-target bias grows with log|G|, CLA stays unbiased.
        Grid "flowers" @("la", "cla", "cla_csa", "disc") @("0", "1", "2") ($C64 + @("--rotation", "d4"))
    }
    4 {
        if (-not (Test-Path "cache\birds\meta.json")) {
            python -m clagan.prepare_data --dataset birds --raw-dir data\birds 2>&1 | Tee-Object -FilePath $log -Append
            python -m clagan.encode_text --dataset birds --encoder clip 2>&1 | Tee-Object -FilePath $log -Append
        }
        # CUB birds are mostly upright: prediction = CLA ~ LAP-GAN (no harm on oriented data)
        Grid "birds" @("la", "cla", "cla_csa", "disc") @("0", "1", "2") $C64
        # D4 on birds: training uses random horizontal flips, so the mirror bit is NEVER identifiable ->
        # theory predicts the hard target is biased for EVERY bird image under D4, CLA is not.
        Grid "birds" @("la", "cla_csa") @("0", "1", "2") ($C64 + @("--rotation", "d4"))
    }
    5 {
        # 128 px (LAP-GAN's resolution), all test captions; 3 key models; start with seed 0 everywhere
        $C128 = @("--imsize", "128", "--ngf", "64", "--ndf", "64", "--epochs", "60", "--max-gen", "0")
        Grid "flowers" @("la", "cla_csa", "disc") @("0", "1", "2") $C128
        Grid "birds"   @("la", "cla_csa", "disc") @("0", "1", "2") $C128
    }
}
Write-Host "Stage $Stage finished. Tables: runs\results_tables.md   Log: $log"
