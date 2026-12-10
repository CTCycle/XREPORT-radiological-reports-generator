[CmdletBinding()]
param(
    [ValidateSet('Launch', 'LaunchDesktopDev', 'BuildDesktopRelease', 'RemoveDesktopRelease', 'Install', 'InstallStudio', 'RebuildFrontend', 'InitializeDatabase', 'Test', 'RemoveLogs', 'ClearCache', 'RemoveCheckpoints', 'RemoveAllData', 'Uninstall', 'KillProcesses', 'Update', 'LaunchStudio')]
    [string]$Action,
    [switch]$Launch,
    [switch]$RebuildFrontend,
    [ValidateSet('Xreport', 'Studio')]
    [string]$App = 'Xreport',
    [ValidateSet('Standard', 'Cuda')]
    [string]$StudioProfile,
    [ValidateSet('Cpu', 'Cuda', 'All')]
    [string]$DesktopRuntime = 'All',
    [ValidateSet('Portable', 'Msi', 'All')]
    [string]$DesktopTarget = 'All',
    [switch]$OfflineWebView2,
    [string]$Version,
    [switch]$AllDesktopReleases,
    [switch]$DryRun,
    [string[]]$PortableInstallPath = @(),
    [switch]$Force,
    [switch]$AllowDirtyTree
)

$ErrorActionPreference = 'Stop'
$AppExplicit = $PSBoundParameters.ContainsKey('App')
$StudioProfileExplicit = $PSBoundParameters.ContainsKey('StudioProfile')
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CleanupModulePath = Join-Path $RepoRoot 'app\scripts\launcher_cleanup.psm1'
Import-Module -Name $CleanupModulePath -Force -ErrorAction Stop
$RuntimesDir = Join-Path $RepoRoot 'runtimes'
$PythonDir = Join-Path $RuntimesDir 'python'
$PythonExe = Join-Path $PythonDir 'python.exe'
$PythonPth = Join-Path $PythonDir 'python314._pth'
$UvDir = Join-Path $RuntimesDir 'uv'
$UvExe = Join-Path $UvDir 'uv.exe'
$RuntimeCacheDir = Join-Path $RuntimesDir 'cache'
$UvCacheDir = Join-Path $RuntimeCacheDir 'uv'
$NpmCacheDir = Join-Path $RuntimeCacheDir 'npm'
$PipCacheDir = Join-Path $RuntimeCacheDir 'pip'
$PlaywrightBrowsersCacheDir = Join-Path $RuntimeCacheDir 'playwright-browsers'
$HuggingFaceCacheDir = Join-Path $RuntimeCacheDir 'huggingface'
$HuggingFaceHubCacheDir = Join-Path $HuggingFaceCacheDir 'hub'
$HuggingFaceModulesCacheDir = Join-Path $HuggingFaceCacheDir 'modules'
$HuggingFaceDatasetsCacheDir = Join-Path $HuggingFaceCacheDir 'datasets'
$TorchCacheDir = Join-Path $RuntimeCacheDir 'torch'
$KerasCacheDir = Join-Path $RuntimeCacheDir 'keras'
$MatplotlibCacheDir = Join-Path $RuntimeCacheDir 'matplotlib'
$PytestCacheDir = Join-Path $RuntimeCacheDir 'pytest'
$PytestTempDir = Join-Path $RuntimeCacheDir 'pytest-tmp'
$RuffCacheDir = Join-Path $RuntimeCacheDir 'ruff'
$MypyCacheDir = Join-Path $RuntimeCacheDir 'mypy'
$PythonCacheDir = Join-Path $RuntimeCacheDir 'python'
$CoverageCacheDir = Join-Path $RuntimeCacheDir 'coverage'
$AngularCacheDir = Join-Path $RuntimeCacheDir 'angular'
$CanonicalCacheDirectories = @(
    $RuntimeCacheDir,
    $UvCacheDir,
    $NpmCacheDir,
    $PipCacheDir,
    $PlaywrightBrowsersCacheDir,
    $HuggingFaceCacheDir,
    $HuggingFaceHubCacheDir,
    $HuggingFaceModulesCacheDir,
    $HuggingFaceDatasetsCacheDir,
    $TorchCacheDir,
    $KerasCacheDir,
    $MatplotlibCacheDir,
    $PytestCacheDir,
    $PytestTempDir,
    $RuffCacheDir,
    $MypyCacheDir,
    $PythonCacheDir,
    $CoverageCacheDir,
    $AngularCacheDir
)
$NodeDir = Join-Path $RuntimesDir 'nodejs'
$NodeExe = Join-Path $NodeDir 'node.exe'
$NpmCmd = Join-Path $NodeDir 'npm.cmd'
$ServerDir = Join-Path $RepoRoot 'app\server'
$ClientDir = Join-Path $RepoRoot 'app\client'
$FrontendServerScript = Join-Path $ClientDir 'scripts\serve-built.cjs'
$VenvDir = Join-Path $ServerDir '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$StudioVenvDir = Join-Path $ServerDir '.venv-studio'
$StudioVenvPython = Join-Path $StudioVenvDir 'Scripts\python.exe'
$StudioInstallStatePath = Join-Path $RuntimesDir 'studio-install-state.json'
$EnvFile = Join-Path $RepoRoot 'settings\.env'
$EnvExample = Join-Path $RepoRoot 'settings\.env.example'
$TestsBat = Join-Path $RepoRoot 'app\tests\run_tests.bat'
$InitDatabaseScript = Join-Path $RepoRoot 'app\scripts\initialize_database.py'
$DesktopDir = Join-Path $RepoRoot 'app\desktop'
$DesktopTauriDir = Join-Path $DesktopDir 'src-tauri'
$DesktopBuildDir = Join-Path $DesktopDir 'build'
$DesktopReleaseDir = Join-Path $RepoRoot 'release'
$DesktopTargetDir = Join-Path $DesktopTauriDir 'target'
$DesktopPythonScript = Join-Path $DesktopBuildDir 'run_pyinstaller.py'
$DesktopSpec = Join-Path $DesktopBuildDir 'xreport_backend.spec'
$DesktopBundleScript = Join-Path $DesktopBuildDir 'create_runtime_bundle.py'
$DesktopRuntimeVerifier = Join-Path $DesktopBuildDir 'verify_runtime_bundle.py'
$DesktopCpuRequirements = Join-Path $DesktopBuildDir 'cpu-runtime-requirements.txt'
$DesktopArchitecture = 'windows-x64'

if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = (Select-String -LiteralPath (Join-Path $ServerDir 'pyproject.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
    if ([string]::IsNullOrWhiteSpace($Version)) { throw 'Could not read the canonical version from app/server/pyproject.toml.' }
}

$PythonVersion = '3.14.7'
$PythonArchive = "python-$PythonVersion-embed-amd64.zip"
$PythonUrl = "https://www.python.org/ftp/python/$PythonVersion/$PythonArchive"
$PythonSha256 = 'd297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15'
$UvVersion = '0.11.9'
$UvUrlAmd64 = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
$UvUrlArm64 = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-aarch64-pc-windows-msvc.zip"
$UvSha256Amd64 = 'facbf9637c373761a96fa63c537d6c46581d357a65af01eacfd8c6319e6fb14e'
$UvSha256Arm64 = '93de7822f6214c704ec15db1b4d33eabd3709a0303ec068723d9f5f5aa99e9e7'
$NodeVersion = '22.22.3'
$NodeArchive = "node-v$NodeVersion-win-x64.zip"
$NodeUrl = "https://nodejs.org/dist/v$NodeVersion/$NodeArchive"
$NodeSha256 = '6c8d54f635feff4df76c2ca80f45332eb2ff57d25226edce36592e51a177ee33'
$NpmVersion = '10.9.8'
$FrontendBuildStateSchemaVersion = 3
$RustVersion = '1.95.0'
$script:NextProgressId = 1
$script:ActiveProgressActivities = [Collections.Generic.Dictionary[int, string]]::new()
$script:LauncherInteractive = -not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected
$script:LauncherProgressAvailable = $true

function Write-Step([string]$Message) { Clear-LauncherProgress; Write-Host "[STEP] $Message" -ForegroundColor Cyan }
function Write-Ok([string]$Message) { Clear-LauncherProgress; Write-Host "[OK] $Message" -ForegroundColor Green }
function Write-Info([string]$Message) { Clear-LauncherProgress; Write-Host "[INFO] $Message" -ForegroundColor Gray }
function Write-Warn([string]$Message) { Clear-LauncherProgress; Write-Host "[WARN] $Message" -ForegroundColor Yellow }
function Write-Fatal([string]$Message) { Clear-LauncherProgress; Write-Host "[FATAL] $Message" -ForegroundColor Red }

function Write-LaunchTiming {
    param([Parameter(Mandatory = $true)][string]$Phase, [Parameter(Mandatory = $true)][long]$ElapsedMilliseconds)
    Write-Host ('[TIME] {0,-42} {1,8} ms' -f "$($Phase):", $ElapsedMilliseconds) -ForegroundColor Gray
}

function Confirm-DestructiveAction([string]$Description) {
    if (-not $script:LauncherInteractive) {
        throw "The destructive action '$Description' requires an interactive console; no files were changed."
    }
    Clear-LauncherProgress
    $confirmation = ([string](Read-Host "Continue to $($Description)? [y/N]")).Trim()
    if ($confirmation -notmatch '^(?i:y|yes)$') {
        Write-Info 'Operation cancelled. No changes were made.'
        return $false
    }
    return $true
}

function Start-LauncherProgress {
    param([Parameter(Mandatory = $true)][string]$Activity, [Parameter(Mandatory = $true)][string]$Status)
    $id = $script:NextProgressId++
    $script:ActiveProgressActivities[$id] = $Activity
    if ($script:LauncherInteractive -and $script:LauncherProgressAvailable) {
        try { Write-Progress -Id $id -Activity $Activity -Status $Status }
        catch { $script:LauncherProgressAvailable = $false }
    }
    return $id
}

function Update-LauncherProgress {
    param(
        [Parameter(Mandatory = $true)][int]$Id,
        [Parameter(Mandatory = $true)][string]$Activity,
        [Parameter(Mandatory = $true)][string]$Status,
        [Nullable[int]]$PercentComplete
    )
    if (-not $script:ActiveProgressActivities.ContainsKey($Id)) { return }
    $activity = $script:ActiveProgressActivities[$Id]
    $progress = @{ Id = $Id; Activity = $activity; Status = $Status }
    if ($null -ne $PercentComplete) { $progress.PercentComplete = $PercentComplete }
    if ($script:LauncherInteractive -and $script:LauncherProgressAvailable) {
        try { Write-Progress @progress }
        catch { $script:LauncherProgressAvailable = $false }
    }
}

function Complete-LauncherProgress {
    param([int]$Id)
    if ($script:ActiveProgressActivities.ContainsKey($Id)) {
        $activity = $script:ActiveProgressActivities[$Id]
        try {
            if ($script:LauncherInteractive) {
                try { Write-Progress -Id $Id -Activity $activity -Completed } catch { }
            }
        }
        finally {
            [void]$script:ActiveProgressActivities.Remove($Id)
        }
    }
}

function Clear-LauncherProgress {
    foreach ($id in @($script:ActiveProgressActivities.Keys)) {
        Complete-LauncherProgress -Id $id
    }
}

function Invoke-TrackedLauncherAction {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][scriptblock]$Operation
    )
    Write-Step "Starting $Name"
    try {
        & $Operation
        Write-Ok "$Name completed"
    } catch [System.OperationCanceledException] {
        Write-Info "$Name cancelled: $($_.Exception.Message)"
    } catch {
        Write-Fatal "$Name failed: $($_.Exception.Message)"
        throw
    }
    finally {
        Clear-LauncherProgress
    }
}

function Assert-MainUpdateCheckout {
    Push-Location $RepoRoot
    try {
        $branchOutput = @(& git branch --show-current 2>$null)
        $branchExitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
        $branch = (@($branchOutput | ForEach-Object { [string]$_ }) -join [Environment]::NewLine).Trim()
        if ($branchExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($branch)) {
            throw 'Update requires a non-detached Git checkout.'
        }
        if ($branch -ne 'main') {
            throw "Update requires the main branch to be checked out; current branch is '$branch'. No files were changed."
        }
        $statusOutput = @(& git status --porcelain 2>$null)
        $statusExitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
        if ($statusExitCode -ne 0) { throw 'Unable to inspect the Git working tree before updating.' }
        $changes = @($statusOutput | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
        if ($changes.Count -gt 0) {
            throw 'Update requires a clean Git working tree. Commit or safely preserve local changes before retrying.'
        }
    } finally {
        Pop-Location
    }
}

function Invoke-Update {
    Assert-MainUpdateCheckout
    Write-Step 'Updating application from origin/main (fast-forward only).'
    Push-Location $RepoRoot
    try {
        $pullOutput = @(& git pull --ff-only origin main 2>&1)
        $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    } finally {
        Pop-Location
    }
    foreach ($line in $pullOutput) { Write-Host "  $line" }
    if ($exitCode -ne 0) { throw "Git update failed with exit code $exitCode." }
    Write-Ok 'Application update from origin/main completed.'
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = $RepoRoot
    )

    $display = "$FilePath " + ($ArgumentList -join ' ')
    Write-Step "Running $display"
    Push-Location $WorkingDirectory
    try {
        & $FilePath @ArgumentList
    }
    finally {
        Pop-Location
    }
    $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    if ($exitCode -ne 0) { throw "$FilePath failed with exit code $exitCode." }
    Write-Ok "Completed $display"
}

function Initialize-Environment {
    New-Item -ItemType Directory -Path $CanonicalCacheDirectories -Force | Out-Null
    $env:XREPORT_CACHE_ROOT = $RuntimeCacheDir
    $env:XDG_CACHE_HOME = $RuntimeCacheDir
    $env:UV_CACHE_DIR = $UvCacheDir
    $env:PIP_CACHE_DIR = $PipCacheDir
    $env:NPM_CONFIG_CACHE = $NpmCacheDir
    $env:npm_config_cache = $NpmCacheDir
    $env:PLAYWRIGHT_BROWSERS_PATH = $PlaywrightBrowsersCacheDir
    $env:PYTEST_CACHE_DIR = $PytestCacheDir
    $env:PYTEST_BASETEMP = $PytestTempDir
    $env:RUFF_CACHE_DIR = $RuffCacheDir
    $env:MYPY_CACHE_DIR = $MypyCacheDir
    $env:PYTHONPYCACHEPREFIX = $PythonCacheDir
    $env:COVERAGE_FILE = Join-Path $CoverageCacheDir '.coverage'
    $env:HF_HOME = $HuggingFaceCacheDir
    $env:HF_HUB_CACHE = $HuggingFaceHubCacheDir
    $env:HF_MODULES_CACHE = $HuggingFaceModulesCacheDir
    $env:HF_DATASETS_CACHE = $HuggingFaceDatasetsCacheDir
    $env:TORCH_HOME = $TorchCacheDir
    $env:KERAS_HOME = $KerasCacheDir
    $env:MPLCONFIGDIR = $MatplotlibCacheDir
    $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
    Remove-Item Env:HF_CACHE_DIR -ErrorAction SilentlyContinue
    Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
    $env:UV_PROJECT_ENVIRONMENT = $VenvDir
    $env:UV_LINK_MODE = 'copy'
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $PythonExe) {
        # Keep venv Python extension modules aligned with the bundled
        # embeddable interpreter instead of a hosted system Python.
        $env:PYTHONHOME = $PythonDir
    }
    $env:PATH = "$NodeDir;$($env:PATH)"
}

function Invoke-DownloadAndExtract {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$ArchivePath,
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [Parameter(Mandatory = $true)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$ExpectedSha256
    )
    $ProgressPreference = 'SilentlyContinue'
    $activity = "XREPORT: download and extract $([IO.Path]::GetFileName($ArchivePath))"
    $progressId = Start-LauncherProgress -Activity $activity -Status "Downloading $Uri"
    try {
        New-Item -ItemType Directory -Path (Split-Path -Parent $ArchivePath) -Force | Out-Null
        New-Item -ItemType Directory -Path $DestinationPath -Force | Out-Null
        Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $ArchivePath
        Update-LauncherProgress -Id $progressId -Activity $activity -Status 'Hashing downloaded archive'
        $actualSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $ArchivePath).Hash.ToLowerInvariant()
        if ($actualSha256 -ne $ExpectedSha256.ToLowerInvariant()) {
            throw "Downloaded archive hash mismatch for $Uri. Expected $ExpectedSha256; got $actualSha256."
        }
        Update-LauncherProgress -Id $progressId -Activity $activity -Status 'Extracting archive'
        Expand-Archive -LiteralPath $ArchivePath -DestinationPath $DestinationPath -Force
    } finally {
        [void](Remove-LauncherPath -Path $ArchivePath -PreserveNames @() -Activity 'XREPORT: remove downloaded archive')
        Complete-LauncherProgress -Id $progressId
    }
}

function Invoke-PatchPythonPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (Test-Path -LiteralPath $Path) {
        (Get-Content -LiteralPath $Path) -replace '^#import site$', 'import site' |
            Set-Content -LiteralPath $Path -Encoding ascii
    }
}

function Get-PythonVersion {
    param([Parameter(Mandatory = $true)][string]$PythonExe)
    & $PythonExe -c 'import platform; print(platform.python_version())'
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

function Find-UvExecutable {
    param([Parameter(Mandatory = $true)][string]$SearchRoot)
    $uv = Get-ChildItem -LiteralPath $SearchRoot -Recurse -File -Filter 'uv.exe' |
        Select-Object -First 1
    if ($null -eq $uv) {
        throw "uv.exe was not found under $SearchRoot"
    }
    $uv.FullName
}

function Invoke-HealthCheck {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [ValidateRange(1, 3600)][int]$TimeoutSeconds = 60,
        [Diagnostics.Process]$Process,
        [string]$ProcessLabel = 'Application process',
        [switch]$SuppressProgress
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $activity = "XREPORT: wait for health $Uri"
    $progressId = if ($SuppressProgress) { $null } else { Start-LauncherProgress -Activity $activity -Status "Waiting up to $TimeoutSeconds seconds" }
    try {
        do {
            if ($Process -and $Process.HasExited) {
                throw "$ProcessLabel exited before reporting ready (exit code $($Process.ExitCode))."
            }
            $elapsed = [int](([DateTime]::Now - $deadline.AddSeconds(-$TimeoutSeconds)).TotalSeconds)
            if (-not $SuppressProgress) {
                Update-LauncherProgress -Id $progressId -Activity $activity -Status "Waiting for healthy response; ${elapsed}s elapsed"
            }
            try {
                $response = Invoke-WebRequest -UseBasicParsing -Uri $Uri -TimeoutSec 2
                if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300) {
                    return $true
                }
            } catch {
                Start-Sleep -Seconds 1
            }
        } while ((Get-Date) -lt $deadline)
        throw "Health check timed out after $TimeoutSeconds seconds: $Uri"
    } finally {
        if (-not $SuppressProgress) { Complete-LauncherProgress -Id $progressId }
    }
}

function Get-LoopbackHost {
    param([Parameter(Mandatory = $true)][string]$HostName)
    $normalizedHost = $HostName.Trim().ToLowerInvariant()
    if ($normalizedHost -eq '::') { return '::1' }
    if ($normalizedHost -in @('0.0.0.0', '*', '+')) { return '127.0.0.1' }
    return $HostName.Trim()
}

function Get-LocalServiceUrl {
    param(
        [Parameter(Mandatory = $true)][string]$HostName,
        [Parameter(Mandatory = $true)][int]$Port
    )
    $urlHost = Get-LoopbackHost -HostName $HostName
    if ($urlHost.Contains(':') -and -not $urlHost.StartsWith('[')) { $urlHost = "[$urlHost]" }
    return "http://${urlHost}:$Port"
}

function New-LauncherToken {
    $bytes = New-Object byte[] 32
    $generator = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
    return [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
}

function Get-XReportLogDirectory {
    $resourceRoot = [string]$env:XREPORT_RESOURCES_DIR
    if ([string]::IsNullOrWhiteSpace($resourceRoot)) {
        $resourceRoot = Join-Path $RepoRoot 'data'
    } elseif (-not [IO.Path]::IsPathRooted($resourceRoot)) {
        $resourceRoot = Join-Path $RepoRoot $resourceRoot
    }
    $logDirectory = Join-Path $resourceRoot 'logs'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    return [IO.Path]::GetFullPath($logDirectory)
}

function Stop-OwnedProcessTree {
    param(
        [Parameter(Mandatory = $true)][Diagnostics.Process]$Process,
        [Parameter(Mandatory = $true)][string]$Label,
        [ValidateRange(0, 600)][int]$GraceSeconds = 10
    )
    if ($Process.HasExited) { return $true }
    $deadline = (Get-Date).AddSeconds($GraceSeconds)
    while (-not $Process.HasExited -and (Get-Date) -lt $deadline) {
        try { $null = $Process.WaitForExit(250) } catch { break }
    }
    if ($Process.HasExited) { return $true }

    Write-Warn "$Label (PID $($Process.Id)) did not exit gracefully; stopping only its owned process tree."
    $taskkillOutput = @(& taskkill.exe /PID $Process.Id /T /F 2>&1)
    $taskkillExitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    try { $null = $Process.WaitForExit(5000) } catch { }
    if ($Process.HasExited) {
        Write-Info "$Label process tree stopped after forced cleanup."
        return $true
    }
    $detail = (@($taskkillOutput | ForEach-Object { [string]$_ }) -join ' ').Trim()
    Write-Error "$Label process tree could not be stopped (taskkill exit code $taskkillExitCode): $detail"
    return $false
}

function Request-SourceBackendShutdown {
    param(
        [Diagnostics.Process]$Process,
        [string]$BaseUrl,
        [string]$LaunchToken,
        [string]$Label = 'Backend'
    )
    if (-not $Process) { return $true }
    if ($Process.HasExited) { return $true }

    $gracefulRequestSucceeded = $false
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Method Post `
            -Uri "$BaseUrl/__xreport/shutdown" `
            -Headers @{ 'X-XREPORT-Launch-Token' = $LaunchToken } -TimeoutSec 3
        $gracefulRequestSucceeded = $response.StatusCode -ge 200 -and $response.StatusCode -lt 300
    } catch {
        if (-not $Process.HasExited) {
            Write-Warn "$Label graceful shutdown request failed: $($_.Exception.Message)"
        }
    }
    if (-not (Stop-OwnedProcessTree -Process $Process -Label $Label -GraceSeconds 10)) {
        return $false
    }
    if ($gracefulRequestSucceeded) {
        Write-Ok "$Label stopped through the application shutdown endpoint."
    }
    return $true
}

function Ensure-PortableRuntimes {
    param([switch]$IncludeRust)

    Write-Step 'Preparing portable runtimes'
    New-Item -ItemType Directory -Path $RuntimesDir, $PythonDir, $UvDir, $NodeDir -Force | Out-Null

    $pythonReady = $false
    if (Test-Path -LiteralPath $PythonExe) {
        $pythonOutput = (& $PythonExe --version 2>&1 | Out-String).Trim()
        $pythonReady = $pythonOutput -match "^Python $([regex]::Escape($PythonVersion))$"
    }
    if (-not $pythonReady) {
        if (Test-Path -LiteralPath $PythonDir) {
            [void](Remove-LauncherPath -Path $PythonDir -KeepRoot -PreserveNames @() -Activity 'XREPORT: replace portable Python runtime' -Strict)
        }
        Write-Info "Downloading Python $PythonVersion"
        Invoke-DownloadAndExtract -Uri $PythonUrl -ArchivePath (Join-Path $PythonDir $PythonArchive) -DestinationPath $PythonDir -ExpectedSha256 $PythonSha256
    }
    Invoke-PatchPythonPath -Path $PythonPth
    $foundVersion = Get-PythonVersion -PythonExe $PythonExe
    if ($foundVersion.Trim() -ne $PythonVersion) {
        throw "Portable Python version mismatch. Expected $PythonVersion; found $($foundVersion.Trim())."
    }
    Write-Ok "Python ready: $foundVersion"

    foreach ($venv in @(
        [pscustomobject]@{ Directory = $VenvDir; Python = $VenvPython; Label = 'XREPORT' },
        [pscustomobject]@{ Directory = $StudioVenvDir; Python = $StudioVenvPython; Label = 'XREPORT Studio' }
    )) {
        if (Test-Path -LiteralPath $venv.Python) {
            $venvVersion = (& $venv.Python --version 2>&1 | Out-String).Trim()
            if ($venvVersion -ne "Python $PythonVersion") {
                Write-Info "Recreating $($venv.Label) Python environment for Python $PythonVersion"
                [void](Remove-LauncherPath -Path $venv.Directory -Activity "XREPORT: replace $($venv.Label) Python environment" -Strict)
                if ($venv.Label -eq 'XREPORT Studio') {
                    Remove-Item -LiteralPath $StudioInstallStatePath -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }

    $uvArchitecture = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'amd64' }
    $uvExpectedVersion = "uv $UvVersion"
    $uvReady = $false
    if (Test-Path -LiteralPath $UvExe) {
        $uvOutput = (& $UvExe --version 2>&1 | Out-String).Trim()
        $uvReady = $uvOutput -like "$uvExpectedVersion*"
    }
    if (-not $uvReady) {
        if (Test-Path -LiteralPath $UvDir) {
            [void](Remove-LauncherPath -Path $UvDir -KeepRoot -PreserveNames @() -Activity 'XREPORT: replace portable uv runtime' -Strict)
        }
        $uvUrl = if ($uvArchitecture -eq 'arm64') { $UvUrlArm64 } else { $UvUrlAmd64 }
        $uvHash = if ($uvArchitecture -eq 'arm64') { $UvSha256Arm64 } else { $UvSha256Amd64 }
        Write-Info "Downloading uv $UvVersion"
        Invoke-DownloadAndExtract -Uri $uvUrl -ArchivePath (Join-Path $UvDir "uv-$UvVersion-$uvArchitecture.zip") -DestinationPath $UvDir -ExpectedSha256 $uvHash
        $foundUv = Find-UvExecutable -SearchRoot $UvDir
        if ($foundUv -ne $UvExe) {
            Copy-Item -LiteralPath $foundUv -Destination $UvExe -Force
        }
    }
    $foundUvVersion = (& $UvExe --version 2>&1 | Out-String).Trim()
    if ($foundUvVersion -notlike "$uvExpectedVersion*") {
        throw "uv version mismatch. Expected $UvVersion; found $foundUvVersion."
    }
    Write-Ok "uv ready: $foundUvVersion"

    Ensure-PortableNodeRuntime
    Initialize-Environment
    if ($IncludeRust) {
        Ensure-RustToolchain
    }
}

function Ensure-PortableNodeRuntime {
    New-Item -ItemType Directory -Path $NodeDir -Force | Out-Null
    $portableNodeNeedsUpgrade = $false
    $existingNodeVersion = $null
    $existingNpmVersion = $null
    if (Test-Path -LiteralPath $NodeExe) {
        $existingNodeVersion = (& $NodeExe --version 2>&1).TrimStart('v')
        if (Test-Path -LiteralPath $NpmCmd) {
            $existingNpmVersion = (& $NpmCmd --version 2>&1).Trim()
        }
        try {
            $portableNodeNeedsUpgrade = ([version]$existingNodeVersion -ne [version]$NodeVersion) -or ($existingNpmVersion -ne $NpmVersion)
        } catch {
            $portableNodeNeedsUpgrade = $true
        }
    }
    if (-not (Test-Path -LiteralPath $NodeExe) -or $portableNodeNeedsUpgrade) {
        if ($portableNodeNeedsUpgrade) {
            Write-Info "Upgrading portable Node.js from $existingNodeVersion to $NodeVersion"
            [void](Remove-LauncherPath -Path $NodeDir -KeepRoot -PreserveNames @() -Activity 'XREPORT: replace portable Node.js runtime' -Strict)
        }
        Write-Info "Downloading Node.js $NodeVersion"
        Invoke-DownloadAndExtract -Uri $NodeUrl -ArchivePath (Join-Path $NodeDir $NodeArchive) -DestinationPath $NodeDir -ExpectedSha256 $NodeSha256
    }
    $nestedNodeDir = Join-Path $NodeDir "node-v$NodeVersion-win-x64"
    if (Test-Path -LiteralPath (Join-Path $nestedNodeDir 'node.exe')) {
        Get-ChildItem -LiteralPath $nestedNodeDir -Force | Move-Item -Destination $NodeDir -Force
        [void](Remove-LauncherPath -Path $nestedNodeDir -Activity 'XREPORT: flatten Node.js runtime' -Strict)
    }
    if (-not (Test-Path -LiteralPath $NodeExe) -or -not (Test-Path -LiteralPath $NpmCmd)) {
        throw "Portable Node.js or npm was not found in $NodeDir."
    }
    $nodeVersionOutput = & $NodeExe --version
    $npmVersionOutput = (& $NpmCmd --version 2>&1).Trim()
    if ($nodeVersionOutput.TrimStart('v').Trim() -ne $NodeVersion -or $npmVersionOutput -ne $NpmVersion) {
        throw "Portable Node.js toolchain mismatch. Expected Node $NodeVersion/npm $NpmVersion; found $($nodeVersionOutput.Trim())/$npmVersionOutput."
    }
    Write-Ok "Node.js ready: $nodeVersionOutput"
}

function Ensure-RustToolchain {
    $rustup = Get-Command rustup.exe -ErrorAction SilentlyContinue
    if ($null -eq $rustup) {
        throw "Rust $RustVersion requires rustup.exe and the Windows MSVC Build Tools/SDK. Install rustup, then rerun the desktop build."
    }
    Invoke-Checked -FilePath $rustup.Source -ArgumentList @(
        'toolchain', 'install', $RustVersion, '--profile', 'minimal', '--component', 'rustfmt', '--component', 'clippy', '--no-self-update'
    )
    $env:RUSTUP_TOOLCHAIN = $RustVersion
    $rustOutput = (& $rustup.Source 'run' $RustVersion 'rustc' '--version' 2>&1 | Out-String).Trim()
    if ($rustOutput -notmatch "rustc $([regex]::Escape($RustVersion))(?:\s|$)") {
        throw "Rust toolchain mismatch. Expected $RustVersion; found $rustOutput."
    }
    Write-Ok "Rust ready: $rustOutput"
}

function Import-XReportEnvironment {
    $processResourceOverride = [string]$env:XREPORT_RESOURCES_DIR
    $values = @{
        FASTAPI_HOST = '127.0.0.1'
        FASTAPI_PORT = '5003'
        STUDIO_FASTAPI_PORT = '5013'
        UI_HOST = '127.0.0.1'
        UI_PORT = '8003'
        UI_API_BASE_URL = '/api'
    }

    $environmentSource = $EnvFile
    if (-not (Test-Path -LiteralPath $environmentSource)) {
        if (-not (Test-Path -LiteralPath $EnvExample)) {
            throw "Missing environment template: $EnvExample"
        }
        $environmentSource = $EnvExample
    }

    foreach ($line in Get-Content -LiteralPath $environmentSource) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#') -or $trimmed.StartsWith(';') -or -not $trimmed.Contains('=')) {
            continue
        }
        $parts = $trimmed.Split('=', 2)
        $key = $parts[0].Trim()
        $value = $parts[1].Trim().Trim('"').Trim("'")
        # Keep disposable process-level resource roots ahead of project settings.
        if ($key -eq 'XREPORT_RESOURCES_DIR' -and -not [string]::IsNullOrWhiteSpace($processResourceOverride)) {
            $value = $processResourceOverride
        }
        if ($key) {
            $values[$key] = $value
            [Environment]::SetEnvironmentVariable($key, $value, 'Process')
        }
    }
    return $values
}

function Install-BackendDependencies {
    param(
        [ValidateSet('Standard', 'Development', 'Desktop')]
        [string]$InstallationType = 'Standard'
    )

    Write-Step 'Synchronizing Python dependencies'
    $syncArgs = @('sync', '--frozen', '--python', $PythonExe, '--extra', 'cuda')
    if ($InstallationType -eq 'Development') {
        $syncArgs += @('--extra', 'studio', '--extra', 'test', '--extra', 'desktop')
    }
    elseif ($InstallationType -eq 'Desktop') {
        $syncArgs += @('--extra', 'desktop')
    }
    try {
        Invoke-Checked -FilePath $UvExe -ArgumentList $syncArgs -WorkingDirectory $ServerDir
    } catch {
        Write-Warn 'Recreating the project virtual environment after a failed sync'
        [void](Remove-LauncherPath -Path $VenvDir -Activity 'XREPORT: recreate Python environment' -Strict)
        Invoke-Checked -FilePath $UvExe -ArgumentList $syncArgs -WorkingDirectory $ServerDir
    }

    if ($InstallationType -eq 'Desktop') {
        if (-not (Test-Path -LiteralPath $VenvPython)) {
            throw 'The desktop Python environment was not created by dependency synchronization.'
        }
        # Probe the locked toolchain before reinstalling it. Replacing a healthy
        # PyInstaller installation immediately before import can expose a
        # transient partially-installed state on Windows.
        $pyInstallerProbeScript = @'
import PyInstaller
import win32ctypes
import win32ctypes.pywin32
print(PyInstaller.__version__)
'@
        $pyInstallerProbe = $null
        $pyInstallerReady = $false
        $probeErrorActionPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            for ($probeAttempt = 1; $probeAttempt -le 5 -and -not $pyInstallerReady; $probeAttempt++) {
                $pyInstallerProbe = (& $VenvPython -s -c $pyInstallerProbeScript 2>&1 | Out-String).Trim()
                $pyInstallerReady = $LASTEXITCODE -eq 0
                if (-not $pyInstallerReady -and $probeAttempt -lt 5) { Start-Sleep -Seconds 5 }
            }
        }
        finally {
            $ErrorActionPreference = $probeErrorActionPreference
        }
        if (-not $pyInstallerReady) {
            Write-Info 'Reconciling the pinned PyInstaller toolchain directly in the project environment'
            Invoke-Checked -FilePath $UvExe -ArgumentList @(
                'pip', 'install', '--python', $VenvPython, '--reinstall', '--no-cache',
                'pyinstaller==6.22.2',
                'pyinstaller-hooks-contrib==2026.6',
                'altgraph==0.17.5',
                'packaging==26.2',
                'pefile==2023.2.7',
                'pywin32-ctypes==0.2.3',
                'setuptools==82.0.1'
            ) -WorkingDirectory $ServerDir
            $pyInstallerProbe = $null
            $pyInstallerReady = $false
            $probeErrorActionPreference = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                for ($probeAttempt = 1; $probeAttempt -le 5 -and -not $pyInstallerReady; $probeAttempt++) {
                    $pyInstallerProbe = (& $VenvPython -s -c $pyInstallerProbeScript 2>&1 | Out-String).Trim()
                    $pyInstallerReady = $LASTEXITCODE -eq 0
                    if (-not $pyInstallerReady -and $probeAttempt -lt 5) { Start-Sleep -Seconds 5 }
                }
            }
            finally {
                $ErrorActionPreference = $probeErrorActionPreference
            }
        }
        if (-not $pyInstallerReady) {
            throw "The locked desktop Python environment is missing an importable PyInstaller after dependency synchronization: $pyInstallerProbe"
        }
    }

}

function Get-StudioDependencyFingerprint {
    param([ValidateSet('Standard', 'Cuda')][string]$Profile)

    $inputParts = @(
        "profile=$Profile",
        "python=$PythonVersion",
        (Get-FileHash -LiteralPath (Join-Path $ServerDir 'pyproject.toml') -Algorithm SHA256).Hash.ToLowerInvariant(),
        (Get-FileHash -LiteralPath (Join-Path $ServerDir 'uv.lock') -Algorithm SHA256).Hash.ToLowerInvariant()
    )
    $bytes = [Text.UTF8Encoding]::new($false).GetBytes(($inputParts -join "`n"))
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash($bytes)) -replace '-', '').ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
    }
}

function Read-StudioInstallState {
    if (-not (Test-Path -LiteralPath $StudioInstallStatePath -PathType Leaf)) { return $null }
    try {
        $state = Get-Content -LiteralPath $StudioInstallStatePath -Raw | ConvertFrom-Json
        if ([int]$state.schema_version -ne 1 -or [string]$state.profile -notin @('Standard', 'Cuda')) { return $null }
        return $state
    }
    catch {
        return $null
    }
}

function Test-StudioPythonEnvironment {
    param(
        [ValidateSet('Standard', 'Cuda')][string]$Profile,
        [ref]$ProbeOutput
    )

    if (-not (Test-Path -LiteralPath $StudioVenvPython -PathType Leaf)) { return $false }
    $pythonVersionOutput = (& $StudioVenvPython --version 2>&1 | Out-String).Trim()
    if ($pythonVersionOutput -ne "Python $PythonVersion") { return $false }

    # Windows PowerShell strips embedded double quotes from native arguments,
    # so the probe source must use single-quoted Python strings only.
    $probeScript = @'
import json
import os
os.environ['KERAS_BACKEND'] = 'torch'
import cv2
import fastapi
import keras
import matplotlib
import torch
import torchvision
import uvicorn

print(json.dumps({'torch': torch.__version__, 'torchvision': torchvision.__version__, 'cuda': torch.version.cuda}))
'@
    # Native stderr must not become a terminating error under 'Stop'.
    $probeErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $probeOutput = (& $StudioVenvPython -s -c $probeScript 2>&1 | ForEach-Object { [string]$_ } | Out-String).Trim()
        $probeExitCode = $LASTEXITCODE
        if ($PSBoundParameters.ContainsKey('ProbeOutput')) { $ProbeOutput.Value = $probeOutput }
    }
    finally {
        $ErrorActionPreference = $probeErrorActionPreference
    }
    if ($probeExitCode -ne 0) {
        Write-Warn "XREPORT Studio $Profile runtime probe failed with exit code ${probeExitCode}:`n$probeOutput"
        return $false
    }
    try {
        $probeLine = @($probeOutput -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })[-1]
        $probe = $probeLine | ConvertFrom-Json
    }
    catch {
        Write-Warn "XREPORT Studio $Profile runtime probe returned unreadable output:`n$probeOutput"
        return $false
    }

    $profileMatches = if ($Profile -eq 'Standard') {
        ([string]$probe.torch).EndsWith('+cpu') -and ([string]$probe.torchvision).EndsWith('+cpu') -and $null -eq $probe.cuda
    }
    else {
        ([string]$probe.torch).EndsWith('+cu130') -and ([string]$probe.torchvision).EndsWith('+cu130') -and $null -ne $probe.cuda
    }
    if (-not $profileMatches) {
        Write-Warn "XREPORT Studio environment does not match the $Profile profile: $probeLine"
    }
    return $profileMatches
}

function Test-StudioBackendDependenciesReady {
    param([ValidateSet('Standard', 'Cuda')][string]$Profile)

    $backendEntrypoint = Join-Path $ServerDir 'app.py'
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf) -or
        -not (Test-Path -LiteralPath $UvExe -PathType Leaf) -or
        -not (Test-Path -LiteralPath $backendEntrypoint -PathType Leaf)) {
        return $false
    }
    $portablePythonVersion = (& $PythonExe --version 2>&1 | Out-String).Trim()
    if ($portablePythonVersion -ne "Python $PythonVersion") { return $false }
    & $UvExe --version *> $null
    if ($LASTEXITCODE -ne 0) { return $false }

    $state = Read-StudioInstallState
    if ($null -eq $state -or [string]$state.profile -ne $Profile) { return $false }
    if ([string]$state.dependency_fingerprint -ne (Get-StudioDependencyFingerprint -Profile $Profile)) { return $false }
    return Test-StudioPythonEnvironment -Profile $Profile
}

function Read-StudioProfile {
    param([ValidateSet('Standard', 'Cuda')][string]$DefaultProfile = 'Standard')

    if (-not $script:LauncherInteractive) { return $DefaultProfile }
    $defaultChoice = if ($DefaultProfile -eq 'Cuda') { '2' } else { '1' }
    Clear-LauncherProgress
    Write-Host '  [1] Standard - CPU Torch; works without CUDA hardware'
    Write-Host '  [2] CUDA     - CUDA 13.0 Torch; requires a supported NVIDIA GPU and driver'
    $selection = ([string](Read-Host "  Select XREPORT Studio profile [1-2, default $defaultChoice]")).Trim()
    if ([string]::IsNullOrWhiteSpace($selection)) { return $DefaultProfile }
    switch ($selection) {
        '1' { return 'Standard' }
        '2' { return 'Cuda' }
        default { throw 'Invalid Studio profile. Enter 1 for Standard or 2 for CUDA.' }
    }
}

function Resolve-StudioProfile {
    param([switch]$InstallationAction)

    if ($StudioProfileExplicit) { return $StudioProfile }
    $state = Read-StudioInstallState
    $installedProfile = if ($null -ne $state -and (Test-Path -LiteralPath $StudioVenvPython -PathType Leaf)) { [string]$state.profile } else { $null }
    if ($InstallationAction -and $script:LauncherInteractive) {
        $defaultProfile = if ($installedProfile) { $installedProfile } else { 'Standard' }
        return Read-StudioProfile -DefaultProfile $defaultProfile
    }
    if ($installedProfile) { return $installedProfile }
    if ($script:LauncherInteractive) { return Read-StudioProfile -DefaultProfile 'Standard' }
    return 'Standard'
}

function Install-StudioBackendDependencies {
    param([ValidateSet('Standard', 'Cuda')][string]$Profile)

    Initialize-Environment
    $fingerprint = Get-StudioDependencyFingerprint -Profile $Profile
    $state = Read-StudioInstallState
    $environmentExists = Test-Path -LiteralPath $StudioVenvDir -PathType Container
    $mustRecreate = $environmentExists -and (
        $null -eq $state -or
        [string]$state.profile -ne $Profile -or
        [string]$state.dependency_fingerprint -ne $fingerprint
    )
    if ($mustRecreate) {
        Write-Info 'Recreating the Studio Python environment because its profile or locked dependencies changed.'
        [void](Remove-LauncherPath -Path $StudioVenvDir -Activity 'XREPORT Studio: recreate Python environment' -Strict)
    }

    Remove-Item -LiteralPath $StudioInstallStatePath -Force -ErrorAction SilentlyContinue
    $previousProjectEnvironment = [Environment]::GetEnvironmentVariable('UV_PROJECT_ENVIRONMENT', 'Process')
    $env:UV_PROJECT_ENVIRONMENT = $StudioVenvDir
    $temporaryPath = "$StudioInstallStatePath.$PID.tmp"
    Remove-Item -LiteralPath $temporaryPath -Force -ErrorAction SilentlyContinue
    try {
        $profileExtra = if ($Profile -eq 'Standard') { 'standard' } else { 'cuda' }
        $syncArgs = @('sync', '--locked', '--python', $PythonExe, '--extra', 'studio', '--extra', $profileExtra)
        Write-Step "Synchronizing XREPORT Studio $Profile dependencies"
        Invoke-Checked -FilePath $UvExe -ArgumentList $syncArgs -WorkingDirectory $ServerDir
        $runtimeProbeOutput = $null
        if (-not (Test-StudioPythonEnvironment -Profile $Profile -ProbeOutput ([ref]$runtimeProbeOutput))) {
            if ($runtimeProbeOutput -notmatch 'ModuleNotFoundError: No module named .keras\.') {
                throw "The XREPORT Studio $Profile environment failed its runtime probe. Its profile may be missing required packages."
            }
            Write-Step 'Repairing Keras from the package index and retrying the XREPORT Studio runtime probe'
            $repairArgs = @('sync', '--locked', '--reinstall-package', 'keras', '--no-cache', '--python', $PythonExe, '--extra', 'studio', '--extra', $profileExtra)
            Invoke-Checked -FilePath $UvExe -ArgumentList $repairArgs -WorkingDirectory $ServerDir
            if (-not (Test-StudioPythonEnvironment -Profile $Profile)) {
                throw "The XREPORT Studio $Profile environment failed its runtime probe after reinstalling Keras. Its profile may be missing required packages."
            }
        }

        $state = [ordered]@{
            schema_version = 1
            profile = $Profile
            dependency_fingerprint = $fingerprint
            python_version = $PythonVersion
            installed_utc = [DateTime]::UtcNow.ToString('o')
        }
        $encoding = [Text.UTF8Encoding]::new($false)
        [IO.File]::WriteAllText($temporaryPath, ($state | ConvertTo-Json -Depth 4), $encoding)
        Move-Item -LiteralPath $temporaryPath -Destination $StudioInstallStatePath -Force
    }
    catch {
        Remove-Item -LiteralPath $StudioInstallStatePath -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $temporaryPath -Force -ErrorAction SilentlyContinue
        throw
    }
    finally {
        if ($null -eq $previousProjectEnvironment) { Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue }
        else { $env:UV_PROJECT_ENVIRONMENT = $previousProjectEnvironment }
    }
}

function Install-Dependencies {
    param(
        [switch]$BuildFrontend,
        [switch]$Locked,
        [ValidateSet('Standard', 'Development', 'Desktop')]
        [string]$InstallationType = 'Standard'
    )

    Install-BackendDependencies -InstallationType $InstallationType
    Install-FrontendDependencies -Locked:$Locked
    if ($InstallationType -eq 'Desktop') {
        Install-DesktopDependencies -Locked:$Locked
    }

    if ($BuildFrontend) {
        Invoke-FrontendBuild
    }
}

function Install-FrontendDependencies {
    param([switch]$Locked)
    Write-Step 'Installing frontend dependencies'
    if (-not (Test-Path -LiteralPath (Join-Path $ClientDir 'package-lock.json'))) {
        throw "Locked frontend installation requires $ClientDir\package-lock.json."
    }
    # One stamp for the shared workspace: both apps reuse node_modules, and a
    # missing or unreadable build state can no longer hide a lockfile change.
    $stampPath = Get-FrontendDependencyStampPath
    if (Test-Path -LiteralPath $stampPath) { Remove-Item -LiteralPath $stampPath -Force }
    $dependencyFingerprint = Get-FrontendDependencyFingerprint
    Invoke-Checked -FilePath $NpmCmd -ArgumentList @('ci') -WorkingDirectory $ClientDir
    [IO.File]::WriteAllText($stampPath, $dependencyFingerprint, [Text.UTF8Encoding]::new($false))
}

function Get-FrontendDependencyStampPath {
    return Join-Path $ClientDir 'node_modules\.xreport-dependency-state'
}

function Install-DesktopDependencies {
    param([switch]$Locked)
    Write-Step 'Installing desktop dependencies'
    if (-not (Test-Path -LiteralPath (Join-Path $DesktopDir 'package-lock.json'))) {
        throw "Locked desktop installation requires $DesktopDir\package-lock.json."
    }
    Invoke-Checked -FilePath $NpmCmd -ArgumentList @('ci') -WorkingDirectory $DesktopDir
}

function Get-FrontendBuildScript {
    param([string]$Project = 'client-angular')
    if ($Project -eq 'studio-angular') { return 'build:studio' }
    return 'build'
}

function Invoke-FrontendBuild {
    param(
        [string]$Project = 'client-angular',
        [string]$InputFingerprint
    )

    # Reuse the launch status fingerprint when the caller already computed it.
    $beforeFingerprint = if ($InputFingerprint) { $InputFingerprint } else { Get-FrontendBuildFingerprint -Project $Project }
    $beforeDependencyFingerprint = Get-FrontendDependencyFingerprint
    Write-Step "Building frontend ($Project)"
    Invoke-Checked -FilePath $NpmCmd -ArgumentList @('run', (Get-FrontendBuildScript -Project $Project)) -WorkingDirectory $ClientDir
    $frontendOutput = Join-Path $ClientDir "dist\$Project\browser\index.html"
    if (-not (Test-Path -LiteralPath $frontendOutput)) {
        throw "Angular production output was not created: $frontendOutput"
    }
    $afterFingerprint = Get-FrontendBuildFingerprint -Project $Project
    $afterDependencyFingerprint = Get-FrontendDependencyFingerprint
    if ($beforeFingerprint -ne $afterFingerprint -or $beforeDependencyFingerprint -ne $afterDependencyFingerprint) {
        throw 'Frontend inputs changed while the build was running. The build-state manifest was not written; rerun the frontend build.'
    }
    $outputFiles = @(Get-FrontendOutputManifest -Project $Project)
    if ($outputFiles.Count -eq 0) {
        throw "Angular production output is empty for $Project."
    }
    Write-FrontendBuildState -BuildFingerprint $afterFingerprint -DependencyFingerprint $afterDependencyFingerprint -OutputFiles $outputFiles -Project $Project
}

function Get-FrontendProductionInputRelativePaths {
    param([string]$Project = 'client-angular')

    # Each app builds from its own project plus the shared UI library; edits to
    # the other app must not invalidate this one.
    $projectRoot = if ($Project -eq 'studio-angular') { 'studio' } else { 'inference' }
    $projectPattern = '(?i)^projects/(?:{0}|shared)/' -f $projectRoot
    $relativePaths = @(
        'angular.json',
        'package.json',
        'package-lock.json',
        'tsconfig.json'
    )
    $clientRoot = [IO.Path]::GetFullPath($ClientDir)
    $separators = [char[]]@([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $clientRootPrefix = $clientRoot.TrimEnd($separators) + [IO.Path]::DirectorySeparatorChar
    foreach ($root in @('public', 'projects')) {
        $rootPath = Join-Path $ClientDir $root
        if (-not (Test-Path -LiteralPath $rootPath -PathType Container)) { continue }
        foreach ($file in @(Get-ChildItem -LiteralPath $rootPath -Recurse -File)) {
            $fullPath = [IO.Path]::GetFullPath($file.FullName)
            if (-not $fullPath.StartsWith($clientRootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Frontend production input escaped the client directory: $($file.FullName)"
            }
            $relative = $fullPath.Substring($clientRootPrefix.Length).Replace('\', '/')
            if ($relative -match '(?i)^projects/' -and $relative -notmatch $projectPattern) { continue }
            if ($relative -match '(?i)^projects/.+\.spec\.ts$' -or $relative -match '(?i)^projects/[^/]+/src/proxy(?:\.studio)?\.conf\.cjs$' -or $relative -match '(?i)^projects/[^/]+/tsconfig\.spec\.json$') { continue }
            $relativePaths += $relative
        }
    }
    return @($relativePaths)
}

function Get-FrontendDependencyRelativePaths {
    return @('package.json', 'package-lock.json')
}

function Get-FrontendFingerprint {
    param(
        [Parameter(Mandatory = $true)][string[]]$RelativePaths,
        [string[]]$Context = @()
    )

    $utf8 = [Text.UTF8Encoding]::new($false)
    $stream = [IO.MemoryStream]::new()
    $hash = [Security.Cryptography.SHA256]::Create()
    try {
        $sortedContext = [string[]]@($Context)
        [Array]::Sort($sortedContext, [StringComparer]::Ordinal)
        foreach ($value in $sortedContext) {
            $contextBytes = $utf8.GetBytes("CONTEXT:$value`n")
            $stream.Write($contextBytes, 0, $contextBytes.Length)
        }
        $normalizedPaths = [string[]]@(
            $RelativePaths | ForEach-Object {
                ([string]$_).Replace('\', '/').ToLowerInvariant()
            }
        )
        [Array]::Sort($normalizedPaths, [StringComparer]::Ordinal)
        $previousPath = $null
        foreach ($normalized in $normalizedPaths) {
            if ($null -ne $previousPath -and [StringComparer]::Ordinal.Equals($normalized, $previousPath)) {
                continue
            }
            $previousPath = $normalized
            $pathBytes = $utf8.GetBytes("PATH:$normalized`n")
            $stream.Write($pathBytes, 0, $pathBytes.Length)
            $absolute = Join-Path $ClientDir ($normalized.Replace('/', '\'))
            if (Test-Path -LiteralPath $absolute -PathType Leaf) {
                $contentBytes = [IO.File]::ReadAllBytes($absolute)
                $stream.Write($contentBytes, 0, $contentBytes.Length)
            }
            else {
                $missingBytes = $utf8.GetBytes("MISSING:$normalized`n")
                $stream.Write($missingBytes, 0, $missingBytes.Length)
            }
            $endBytes = $utf8.GetBytes("END:$normalized`n")
            $stream.Write($endBytes, 0, $endBytes.Length)
        }
        return ([BitConverter]::ToString($hash.ComputeHash($stream.ToArray())) -replace '-', '').ToLowerInvariant()
    }
    finally {
        $hash.Dispose()
        $stream.Dispose()
    }
}

function Get-FrontendBuildFingerprint {
    param([string]$Project = 'client-angular')

    $context = @("schema=$FrontendBuildStateSchemaVersion", "node=$NodeVersion", "npm=$NpmVersion")
    # The XREPORT project keeps its original fingerprint; Studio adds its own context.
    if ($Project -ne 'client-angular') { $context += "project=$Project" }
    return Get-FrontendFingerprint -RelativePaths (Get-FrontendProductionInputRelativePaths -Project $Project) -Context $context
}

function Get-FrontendDependencyFingerprint {
    return Get-FrontendFingerprint -RelativePaths (Get-FrontendDependencyRelativePaths) -Context @(
        "schema=$FrontendBuildStateSchemaVersion",
        "node=$NodeVersion",
        "npm=$NpmVersion"
    )
}

function Get-FrontendOutputManifest {
    param([string]$Project = 'client-angular')

    $outputRoot = Join-Path $ClientDir "dist\$Project\browser"
    if (-not (Test-Path -LiteralPath $outputRoot -PathType Container)) { return @() }

    $root = [IO.Path]::GetFullPath($outputRoot)
    $separators = [char[]]@([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $rootPrefix = $root.TrimEnd($separators) + [IO.Path]::DirectorySeparatorChar
    $entries = foreach ($file in @(Get-ChildItem -LiteralPath $outputRoot -Recurse -File)) {
        $fullPath = [IO.Path]::GetFullPath($file.FullName)
        if (-not $fullPath.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Frontend output escaped its browser directory: $($file.FullName)"
        }
        $relative = $fullPath.Substring($rootPrefix.Length).Replace('\', '/')
        # Path and size detect missing or truncated output without hashing every bundle on each launch.
        [pscustomobject]@{
            path = $relative
            size = [long]$file.Length
        }
    }
    return @($entries | Sort-Object -Property path)
}

function Test-FrontendOutputManifestCurrent {
    param(
        [object[]]$ExpectedFiles,
        [string]$Project = 'client-angular'
    )

    if ($null -eq $ExpectedFiles -or $ExpectedFiles.Count -eq 0) { return $false }
    $actualFiles = @(Get-FrontendOutputManifest -Project $Project)
    if ($actualFiles.Count -ne $ExpectedFiles.Count) { return $false }

    for ($index = 0; $index -lt $actualFiles.Count; $index++) {
        if ([string]$ExpectedFiles[$index].path -cne [string]$actualFiles[$index].path -or
            [long]$ExpectedFiles[$index].size -ne [long]$actualFiles[$index].size) {
            return $false
        }
    }
    return $true
}

function Write-FrontendBuildState {
    param(
        [Parameter(Mandatory = $true)][string]$BuildFingerprint,
        [Parameter(Mandatory = $true)][string]$DependencyFingerprint,
        [Parameter(Mandatory = $true)][object[]]$OutputFiles,
        [string]$Project = 'client-angular'
    )

    $stateDirectory = Join-Path $ClientDir "dist\$Project"
    $statePath = Join-Path $stateDirectory '.xreport-build-state.json'
    New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
    $temporaryPath = "$statePath.$PID.tmp"
    $state = [ordered]@{
        schema_version = $FrontendBuildStateSchemaVersion
        production_input_fingerprint = $BuildFingerprint
        dependency_manifest_fingerprint = $DependencyFingerprint
        node_version = $NodeVersion
        npm_version = $NpmVersion
        output_files = @($OutputFiles)
        build_completed_utc = [DateTime]::UtcNow.ToString('o')
    }
    $encoding = [Text.UTF8Encoding]::new($false)
    [IO.File]::WriteAllText($temporaryPath, ($state | ConvertTo-Json -Depth 8), $encoding)
    Move-Item -LiteralPath $temporaryPath -Destination $statePath -Force
    Write-Ok "Frontend build state refreshed: $([IO.Path]::GetFileName($statePath))"
}

function Get-FrontendBuildStatus {
    param([string]$Project = 'client-angular')

    $frontendOutput = Join-Path $ClientDir "dist\$Project\browser\index.html"
    $statePath = Join-Path $ClientDir "dist\$Project\.xreport-build-state.json"
    $buildFingerprint = $null
    $dependencyFingerprint = $null
    $state = $null
    $isCurrent = $false
    $reason = 'OutputMissing'

    if (Test-Path -LiteralPath $frontendOutput -PathType Leaf) {
        $buildFingerprint = Get-FrontendBuildFingerprint -Project $Project
        $dependencyFingerprint = Get-FrontendDependencyFingerprint
        if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
            $reason = 'ManifestMissing'
        }
        else {
            try {
                $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
                if ([int]$state.schema_version -ne $FrontendBuildStateSchemaVersion) {
                    $reason = 'SchemaChanged'
                }
                elseif ([string]$state.node_version -ne $NodeVersion) {
                    $reason = 'NodeVersionChanged'
                }
                elseif ([string]$state.npm_version -ne $NpmVersion) {
                    $reason = 'NpmVersionChanged'
                }
                elseif ([string]$state.dependency_manifest_fingerprint -ne $dependencyFingerprint) {
                    $reason = 'DependencyManifestChanged'
                }
                elseif ([string]$state.production_input_fingerprint -ne $buildFingerprint) {
                    $reason = 'ProductionInputChanged'
                }
                elseif (-not (Test-FrontendOutputManifestCurrent -ExpectedFiles @($state.output_files) -Project $Project)) {
                    $reason = 'OutputChanged'
                }
                else {
                    $isCurrent = $true
                    $reason = 'Current'
                }
            }
            catch {
                $reason = 'ManifestInvalid'
            }
        }
    }

    return [pscustomobject]@{
        IsCurrent = $isCurrent
        Reason = $reason
        OutputPath = $frontendOutput
        StatePath = $statePath
        BuildFingerprint = $buildFingerprint
        DependencyFingerprint = $dependencyFingerprint
        State = $state
    }
}

function Get-FrontendBuildReasonDescription {
    param([Parameter(Mandatory = $true)][string]$Reason)
    $descriptions = @{
        Current = 'the production bundle is current'
        OutputMissing = 'the production bundle is missing'
        ManifestMissing = 'the build state file is missing'
        ManifestInvalid = 'the build state file is unreadable or invalid'
        SchemaChanged = 'the build state format has changed'
        NodeVersionChanged = 'the required Node.js version has changed'
        NpmVersionChanged = 'the required npm version has changed'
        DependencyManifestChanged = 'frontend dependencies have changed'
        ProductionInputChanged = 'frontend source or build settings have changed'
        OutputChanged = 'one or more generated frontend files have changed'
        RebuildRequested = 'a rebuild was requested'
    }
    if ($descriptions.ContainsKey($Reason)) { return $descriptions[$Reason] }
    return $Reason.Replace('_', ' ').ToLowerInvariant()
}

function Ensure-FrontendBuild {
    param(
        [psobject]$Status,
        [string]$Project = 'client-angular'
    )

    $status = if ($null -eq $Status) { Get-FrontendBuildStatus -Project $Project } else { $Status }
    if ($status.IsCurrent) {
        Write-Ok 'Frontend production bundle is current; skipped Angular build.'
        return
    }

    Write-Info "Frontend production bundle needs a rebuild because $(Get-FrontendBuildReasonDescription -Reason $status.Reason)."
    # A stale or missing bundle must be recoverable after runtimes/ is cleared.
    # Restore the pinned Node.js toolchain before invoking npm or Angular.
    if (-not (Test-PortableNodeRuntimeReady)) {
        Ensure-PortableNodeRuntime
    }
    if (-not (Test-FrontendDependenciesReady)) {
        Install-FrontendDependencies -Locked
    }
    # Invoke-FrontendBuild verifies the output and refuses to record a build whose inputs changed meanwhile.
    Invoke-FrontendBuild -Project $Project -InputFingerprint $status.BuildFingerprint
}

function Test-FrontendDependenciesReady {
    $frontendPackage = Join-Path $ClientDir 'package.json'
    $frontendLock = Join-Path $ClientDir 'package-lock.json'
    $frontendModules = Join-Path $ClientDir 'node_modules'
    $frontendInstallState = Join-Path $frontendModules '.package-lock.json'
    $frontendRunner = Join-Path $frontendModules '.bin\ng.cmd'
    $stampPath = Get-FrontendDependencyStampPath

    if (-not ((Test-Path -LiteralPath $NodeExe) -and
        (Test-Path -LiteralPath $NpmCmd) -and
        (Test-Path -LiteralPath $frontendPackage) -and
        (Test-Path -LiteralPath $frontendLock) -and
        (Test-Path -LiteralPath $frontendInstallState) -and
        (Test-Path -LiteralPath $frontendRunner) -and
        (Test-Path -LiteralPath $stampPath -PathType Leaf))) {
        return $false
    }
    return ([IO.File]::ReadAllText($stampPath)).Trim() -eq (Get-FrontendDependencyFingerprint)
}

function Test-PortableNodeRuntimeReady {
    if (-not (Test-Path -LiteralPath $NodeExe) -or -not (Test-Path -LiteralPath $NpmCmd)) {
        return $false
    }
    $nodeVersionOutput = (& $NodeExe --version 2>&1 | Out-String).Trim()
    $npmVersionOutput = (& $NpmCmd --version 2>&1 | Out-String).Trim()
    return $nodeVersionOutput.TrimStart('v').Trim() -eq $NodeVersion -and $npmVersionOutput -eq $NpmVersion
}

function Test-DesktopDependenciesReady {
    $desktopPackage = Join-Path $DesktopDir 'package.json'
    $desktopLock = Join-Path $DesktopDir 'package-lock.json'
    $desktopModules = Join-Path $DesktopDir 'node_modules'
    $desktopInstallState = Join-Path $desktopModules '.package-lock.json'
    $desktopRunner = Join-Path $desktopModules '.bin\tauri.cmd'

    return (Test-Path -LiteralPath $desktopPackage) -and
        (Test-Path -LiteralPath $desktopLock) -and
        (Test-Path -LiteralPath $desktopInstallState) -and
        (Test-Path -LiteralPath $desktopRunner)
}

function Test-BackendDependenciesReady {
    $backendEntrypoint = Join-Path $ServerDir 'app.py'

    if (-not (Test-Path -LiteralPath $PythonExe) -or
        -not (Test-Path -LiteralPath $UvExe) -or
        -not (Test-Path -LiteralPath $VenvPython) -or
        -not (Test-Path -LiteralPath $backendEntrypoint)) {
        return $false
    }

    $pythonVersionOutput = (& $PythonExe --version 2>&1 | Out-String).Trim()
    if ($pythonVersionOutput -ne "Python $PythonVersion") { return $false }
    & $UvExe --version *> $null
    if ($LASTEXITCODE -ne 0) { return $false }
    $venvVersionOutput = (& $VenvPython --version 2>&1 | Out-String).Trim()
    if ($venvVersionOutput -ne "Python $PythonVersion") { return $false }
    & $VenvPython -c 'import fastapi, torch, uvicorn; assert torch.version.cuda is not None' *> $null
    if ($LASTEXITCODE -ne 0) { return $false }

    return $true
}

function Get-PortConflicts {
    param(
        [Parameter(Mandatory = $true)][int[]]$Ports,
        [object[]]$ProcessTable = @()
    )

    $configuredPorts = @($Ports | ForEach-Object { [int]$_ } | Sort-Object -Unique)
    $connections = @()
    $connectionLookupError = $null
    try {
        $connections = @(Get-NetTCPConnection -State Listen -ErrorAction Stop |
            Where-Object { $configuredPorts -contains [int]$_.LocalPort -and [int]$_.OwningProcess -gt 0 })
    }
    catch {
        $connectionLookupError = $_.Exception.Message
    }

    if ($connections.Count -eq 0) {
        try {
            $netstatOutput = @(& netstat.exe -ano -p tcp 2>&1)
            if ($LASTEXITCODE -ne 0) {
                throw "netstat.exe exited with code $LASTEXITCODE."
            }
            $connections = @(
                foreach ($line in $netstatOutput) {
                    if ([string]$line -match '^\s*TCP\s+\S+:(?<localPort>\d+)\s+\S+\s+LISTENING\s+(?<processId>\d+)\s*$') {
                        $localPort = [int]$Matches.localPort
                        $processId = [int]$Matches.processId
                        if ($configuredPorts -contains $localPort -and $processId -gt 0) {
                            [pscustomobject]@{ LocalPort = $localPort; OwningProcess = $processId }
                        }
                    }
                }
            )
        }
        catch {
            $netstatError = $_.Exception.Message
            throw "Unable to inspect configured TCP listeners. Get-NetTCPConnection: $connectionLookupError; netstat.exe: $netstatError"
        }
    }
    if ($connections.Count -eq 0) { return @() }
    if ($ProcessTable.Count -eq 0) {
        try { $ProcessTable = @(Get-XReportProcessTable) } catch { $ProcessTable = @() }
    }

    $conflictsByPid = @{}
    foreach ($connection in $connections) {
        $processId = [int]$connection.OwningProcess
        if (-not $conflictsByPid.ContainsKey($processId)) {
            $conflictsByPid[$processId] = [ordered]@{ ProcessId = $processId; Ports = @() }
        }
        $ports = @(@($conflictsByPid[$processId].Ports) + @([int]$connection.LocalPort) | Sort-Object -Unique)
        $conflictsByPid[$processId].Ports = $ports
    }

    $conflicts = foreach ($processId in @($conflictsByPid.Keys | Sort-Object)) {
        $process = @($ProcessTable | Where-Object { [int]$_.ProcessId -eq $processId } | Select-Object -First 1)
        [pscustomobject]@{
            ProcessId = $processId
            ProcessName = if ($process.Count -gt 0 -and $process[0].Name) { [string]$process[0].Name } else { '<unavailable>' }
            ExecutablePath = if ($process.Count -gt 0) { [string]$process[0].ExecutablePath } else { '' }
            CommandLine = if ($process.Count -gt 0) { [string]$process[0].CommandLine } else { '' }
            Ports = @($conflictsByPid[$processId].Ports)
        }
    }
    return @($conflicts)
}

function Get-ProtectedLauncherProcessIds {
    param([Parameter(Mandatory = $true)][object[]]$ProcessTable)

    $protectedProcessIds = @([int]$PID)
    $currentProcessId = [int]$PID
    while ($true) {
        $currentProcess = @($ProcessTable | Where-Object { [int]$_.ProcessId -eq $currentProcessId } | Select-Object -First 1)
        if ($currentProcess.Count -eq 0) { break }
        $parentProcessId = [int]$currentProcess[0].ParentProcessId
        if ($parentProcessId -le 0 -or $protectedProcessIds -contains $parentProcessId) { break }
        $protectedProcessIds += $parentProcessId
        $currentProcessId = $parentProcessId
    }
    return @($protectedProcessIds | Sort-Object -Unique)
}

function Format-PortConflict {
    param([Parameter(Mandatory = $true)][psobject]$Conflict)

    $ports = (@($Conflict.Ports | Sort-Object) -join ', ')
    $description = "PID $($Conflict.ProcessId) ($($Conflict.ProcessName)) holds port(s) $ports"
    if (-not [string]::IsNullOrWhiteSpace([string]$Conflict.ExecutablePath)) {
        $description += "; executable $($Conflict.ExecutablePath)"
    }
    if (-not [string]::IsNullOrWhiteSpace([string]$Conflict.CommandLine)) {
        $description += "; command $($Conflict.CommandLine)"
    }
    return $description
}

function Wait-ForConfiguredPortsAvailable {
    param(
        [Parameter(Mandatory = $true)][int[]]$Ports,
        [int]$Attempts = 40
    )

    for ($attempt = 0; $attempt -lt $Attempts; $attempt++) {
        $conflicts = @(Get-PortConflicts -Ports $Ports)
        if ($conflicts.Count -eq 0) { return @() }
        Start-Sleep -Milliseconds 250
    }
    return @(Get-PortConflicts -Ports $Ports)
}

function Resolve-LaunchPortConflicts {
    param(
        [Parameter(Mandatory = $true)][hashtable]$Settings,
        [switch]$IncludeUiPort
    )

    $fastApiPort = 0
    if (-not [int]::TryParse([string]$Settings.FASTAPI_PORT, [ref]$fastApiPort) -or $fastApiPort -lt 1 -or $fastApiPort -gt 65535) {
        throw "FASTAPI_PORT must be an integer between 1 and 65535; found '$($Settings.FASTAPI_PORT)'."
    }
    $ports = @($fastApiPort)
    if ($IncludeUiPort) {
        $uiPort = 0
        if (-not [int]::TryParse([string]$Settings.UI_PORT, [ref]$uiPort) -or $uiPort -lt 1 -or $uiPort -gt 65535) {
            throw "UI_PORT must be an integer between 1 and 65535; found '$($Settings.UI_PORT)'."
        }
        if ($fastApiPort -eq $uiPort) {
            throw "FASTAPI_PORT and UI_PORT must be different; both are configured as $fastApiPort."
        }
        $ports += $uiPort
    }
    $ports = @($ports | Sort-Object -Unique)

    $processTable = @()
    $conflicts = @(Get-PortConflicts -Ports $ports)
    if ($conflicts.Count -eq 0) {
        Write-Ok "Launch port(s) $($ports -join ', ') are available."
        return
    }
    try { $processTable = @(Get-XReportProcessTable) }
    catch { Write-Warn "Process metadata is unavailable; conflicts will be displayed by PID and port only: $($_.Exception.Message)" }
    if ($processTable.Count -gt 0) {
        $conflicts = @(Get-PortConflicts -Ports $ports -ProcessTable $processTable)
    }

    Write-Warn 'Configured launch ports are occupied:'
    foreach ($conflict in $conflicts) { Write-Host "  $(Format-PortConflict -Conflict $conflict)" -ForegroundColor Yellow }

    $identifiedXReportPids = if ($processTable.Count -gt 0) {
        @(Get-XReportApplicationProcessIds -ProcessTable $processTable)
    } else { @() }
    $unknownConflicts = @($conflicts | Where-Object { $identifiedXReportPids -notcontains [int]$_.ProcessId })
    if ($unknownConflicts.Count -gt 0) {
        Write-Warn 'The following port owner(s) could not be identified as XREPORT and were left running:'
        foreach ($conflict in $unknownConflicts) { Write-Host "  $(Format-PortConflict -Conflict $conflict)" -ForegroundColor Yellow }
        throw 'A configured launch port is occupied by an unknown process. No unknown process was terminated; stop it manually or change the configured port.'
    }
    if (-not $script:LauncherInteractive) {
        throw 'Launch ports are occupied by identified XREPORT processes and this invocation is non-interactive; no process was terminated. Stop them manually or rerun interactively.'
    }
    $protectedProcessIds = @(Get-ProtectedLauncherProcessIds -ProcessTable $processTable)
    $protectedConflicts = @($conflicts | Where-Object { $protectedProcessIds -contains [int]$_.ProcessId })
    if ($protectedConflicts.Count -gt 0) {
        throw "A launcher or ancestor process owns a configured port. Stop it explicitly before launching: $(($protectedConflicts | ForEach-Object { "PID $($_.ProcessId)" }) -join ', ')."
    }

    Clear-LauncherProgress
    $confirmation = ([string](Read-Host 'Terminate the identified XREPORT process tree(s) once and continue? [y/N]')).Trim()
    if ($confirmation -notmatch '^(?i:y|yes)$') {
        throw [System.OperationCanceledException]::new('Launch cancelled by the user. No process was terminated and no services were started.')
    }

    $approvedProcessIds = @($conflicts | ForEach-Object { [int]$_.ProcessId } | Sort-Object -Unique)
    foreach ($processId in $approvedProcessIds) {
        $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
        if ($null -eq $process) {
            Write-Info "Approved PID $processId exited before termination; treating it as resolved."
            continue
        }
        $taskkillOutput = @(& taskkill.exe /PID $processId /T /F 2>&1)
        $taskkillExitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
        if ($taskkillExitCode -ne 0) {
            if ($null -eq (Get-Process -Id $processId -ErrorAction SilentlyContinue)) { continue }
            $detail = (@($taskkillOutput | ForEach-Object { [string]$_ }) -join ' ').Trim()
            $approvedConflict = @($conflicts | Where-Object { [int]$_.ProcessId -eq $processId } | Select-Object -First 1)
            $approvedName = if ($approvedConflict.Count -gt 0) { [string]$approvedConflict[0].ProcessName } else { '<unavailable>' }
            throw "Unable to terminate approved PID $processId ($approvedName); taskkill exit code $taskkillExitCode. $detail"
        }
    }

    $remainingConflicts = @(Wait-ForConfiguredPortsAvailable -Ports $ports)
    if ($remainingConflicts.Count -gt 0) {
        $unapproved = @($remainingConflicts | Where-Object { $approvedProcessIds -notcontains [int]$_.ProcessId })
        if ($unapproved.Count -gt 0) {
            throw "A new or unapproved process now owns a configured launch port; it was not terminated: $(($unapproved | ForEach-Object { Format-PortConflict -Conflict $_ }) -join ' | ')"
        }
        throw "Approved process(es) still occupy configured launch ports after termination: $(($remainingConflicts | ForEach-Object { Format-PortConflict -Conflict $_ }) -join ' | ')"
    }
    Write-Ok 'Configured launch ports are available after identified XREPORT process cleanup.'
}

function Get-XReportProcessTable {
    try {
        return @(Get-CimInstance -ClassName Win32_Process -ErrorAction Stop |
            Select-Object ProcessId, ParentProcessId, Name, ExecutablePath, CommandLine)
    }
    catch {
        throw "Unable to inspect Windows processes for XREPORT cleanup: $($_.Exception.Message)"
    }
}

function Get-XReportApplicationProcessIds {
    param(
        [Parameter(Mandatory = $true)][object[]]$ProcessTable,
        [ValidateSet('All', 'Xreport', 'Studio')][string]$Scope = 'All'
    )

    $repoPattern = [regex]::Escape(([IO.Path]::GetFullPath($RepoRoot)).TrimEnd('\'))
    $processIds = foreach ($process in $ProcessTable) {
        $commandLine = [string]$process.CommandLine
        $executablePath = [string]$process.ExecutablePath
        $processName = [IO.Path]::GetFileNameWithoutExtension([string]$process.Name)
        $repoScoped = ($commandLine -match $repoPattern) -or ($executablePath -match $repoPattern)
        $isBackend = $repoScoped -and ($commandLine -match '(?i)(?:xreport_(?:studio|inference)\.(?:app|entry)|\buvicorn\b)')
        $isStudioBackend = $isBackend -and ($commandLine -match '(?i)xreport_studio\.(?:app|entry)')
        $isFrontend = $repoScoped -and ($commandLine -match '(?i)(?:\bnpm\b|\bnode(?:\.exe)?\b|\bvite\b).*(?:\bpreview\b|serve-built\.cjs)')
        $isDesktopDevelopment = $repoScoped -and ($commandLine -match '(?i)\b(?:tauri|cargo)\b')
        $isPortableRelease = $processName -match '(?i)^xreport-v\d+\.\d+\.\d+-windows-x64-(?:cpu|cuda)-portable$'
        $isPackagedApplication = $processName -in @('xreport-backend', 'xreport-desktop', 'xreport inference cpu', 'xreport inference cuda') -or $isPortableRelease

        $inScope = switch ($Scope) {
            'Studio' { $isStudioBackend }
            'Xreport' { ($isBackend -and -not $isStudioBackend) -or $isFrontend -or $isDesktopDevelopment -or $isPackagedApplication }
            default { $isBackend -or $isFrontend -or $isDesktopDevelopment -or $isPackagedApplication }
        }
        if ($inScope) {
            [int]$process.ProcessId
        }
    }
    return @($processIds | Sort-Object -Unique)
}

function Get-XReportProcessTreeIds {
    param(
        [Parameter(Mandatory = $true)][object[]]$ProcessTable,
        [Parameter(Mandatory = $true)][int[]]$RootProcessIds
    )

    $processIds = @($RootProcessIds | ForEach-Object { [int]$_ } | Sort-Object -Unique)
    do {
        $childProcessIds = @(
            foreach ($process in $ProcessTable) {
                $processId = [int]$process.ProcessId
                $parentProcessId = [int]$process.ParentProcessId
                if ($processId -gt 0 -and $processIds -contains $parentProcessId -and $processIds -notcontains $processId) {
                    $processId
                }
            }
        )
        $nextProcessIds = @($processIds + $childProcessIds | Sort-Object -Unique)
        $changed = $nextProcessIds.Count -gt $processIds.Count
        $processIds = $nextProcessIds
    } while ($changed)

    return $processIds
}

function Stop-XReportListenersOnPorts {
    param([Parameter(Mandatory = $true)][int[]]$Ports)

    $processTable = Get-XReportProcessTable
    $conflicts = @(Get-PortConflicts -Ports $Ports -ProcessTable $processTable)
    if ($conflicts.Count -eq 0) { return }
    $identifiedPids = @(Get-XReportApplicationProcessIds -ProcessTable $processTable)
    $unknownConflicts = @($conflicts | Where-Object { $identifiedPids -notcontains [int]$_.ProcessId })
    if ($unknownConflicts.Count -gt 0) {
        Write-Warn 'Unknown port owner(s) were left running:'
        foreach ($conflict in $unknownConflicts) { Write-Host "  $(Format-PortConflict -Conflict $conflict)" -ForegroundColor Yellow }
        throw 'An unknown process owns a configured port. It was left running; no XREPORT launch or maintenance process was started.'
    }

    $rootProcessIds = @($conflicts | ForEach-Object { [int]$_.ProcessId } | Sort-Object -Unique)
    foreach ($processId in $rootProcessIds) {
        Write-Info "Stopping identified XREPORT process tree rooted at PID $processId."
        $taskkillOutput = @(& taskkill.exe /PID $processId /T /F 2>&1)
        if ($LASTEXITCODE -ne 0 -and $null -ne (Get-Process -Id $processId -ErrorAction SilentlyContinue)) {
            $detail = (@($taskkillOutput | ForEach-Object { [string]$_ }) -join ' ').Trim()
            throw "Unable to stop XREPORT PID $processId from configured port(s) $($Ports -join ', '): $detail"
        }
    }
    $remaining = @(Wait-ForConfiguredPortsAvailable -Ports $Ports)
    if ($remaining.Count -gt 0) {
        throw "Configured port(s) $($Ports -join ', ') remain occupied after stopping identified XREPORT processes: $(($remaining | ForEach-Object { Format-PortConflict -Conflict $_ }) -join ' | ')"
    }
}

function Stop-XReportProcesses {
    param([ValidateSet('All', 'Xreport', 'Studio')][string]$Scope = 'All')

    $settings = Import-XReportEnvironment
    $processTable = Get-XReportProcessTable
    $protectedProcessIds = @(Get-ProtectedLauncherProcessIds -ProcessTable $processTable)
    $configuredPorts = switch ($Scope) {
        'Studio' { @([int]$settings.STUDIO_FASTAPI_PORT) }
        'Xreport' { @([int]$settings.FASTAPI_PORT, [int]$settings.UI_PORT) | Sort-Object -Unique }
        default { @([int]$settings.FASTAPI_PORT, [int]$settings.UI_PORT, [int]$settings.STUDIO_FASTAPI_PORT) | Sort-Object -Unique }
    }
    $portConflicts = @(Get-PortConflicts -Ports $configuredPorts -ProcessTable $processTable)
    $identifiedPids = @(Get-XReportApplicationProcessIds -ProcessTable $processTable -Scope $Scope)
    $unknownConflicts = @($portConflicts | Where-Object { $identifiedPids -notcontains [int]$_.ProcessId })
    foreach ($conflict in $unknownConflicts) {
        Write-Warn "Leaving unknown port owner running: $(Format-PortConflict -Conflict $conflict)"
    }

    $rootProcessIds = @(
        $identifiedPids |
            Where-Object { $protectedProcessIds -notcontains [int]$_ } |
            ForEach-Object { [int]$_ } |
            Sort-Object -Unique
    )
    if ($rootProcessIds.Count -eq 0) {
        Write-Info 'No identifiable XREPORT application processes were found; unknown listeners remain untouched.'
        return
    }

    $treeProcessIds = @(
        Get-XReportProcessTreeIds -ProcessTable $processTable -RootProcessIds $rootProcessIds |
            Where-Object { $protectedProcessIds -notcontains [int]$_ } |
            ForEach-Object { [int]$_ } |
            Sort-Object -Unique
    )
    Write-Info "Stopping $($treeProcessIds.Count) identified XREPORT process(es)."
    foreach ($rootProcessId in $rootProcessIds) {
        $processInfo = @($processTable | Where-Object { [int]$_.ProcessId -eq $rootProcessId } | Select-Object -First 1)
        $processName = if ($processInfo.Count -gt 0) { [string]$processInfo[0].Name } else { 'process' }
        Write-Info "Stopping $processName (PID $rootProcessId)"
        $null = & taskkill.exe /PID $rootProcessId /T /F 2>$null
    }

    $remainingProcessIds = @()
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        $remainingProcessIds = @(
            $treeProcessIds | Where-Object {
                $null -ne (Get-Process -Id ([int]$_) -ErrorAction SilentlyContinue)
            }
        )
        if ($remainingProcessIds.Count -eq 0) { break }
        Start-Sleep -Milliseconds 250
    }
    if ($remainingProcessIds.Count -gt 0) {
        throw "Unable to stop identified XREPORT process(es): $($remainingProcessIds -join ', ')."
    }
    $remainingListeners = @(Get-PortConflicts -Ports $configuredPorts)
    foreach ($conflict in $remainingListeners) {
        Write-Warn "Configured listener remains running because it is not identified as XREPORT: $(Format-PortConflict -Conflict $conflict)"
    }
    Write-Ok 'Identified XREPORT application processes were stopped.'
}

function Invoke-Launch {
    param([ValidateSet('Xreport', 'Studio')][string]$Application = 'Xreport')

    $studio = $Application -eq 'Studio'
    $displayName = if ($studio) { 'XREPORT Studio' } else { 'XREPORT' }
    $frontendProject = if ($studio) { 'studio-angular' } else { 'client-angular' }
    $launchStopwatch = [Diagnostics.Stopwatch]::StartNew()
    $configurationStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        $settings = Import-XReportEnvironment
        if ($studio) {
            # Studio owns a separate port, database, and process identity.
            $settings = $settings.Clone()
            $settings.FASTAPI_PORT = $settings.STUDIO_FASTAPI_PORT
        }
    } finally {
        Write-LaunchTiming -Phase 'Environment and launch configuration' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $configurationStarted)
    }
    $portPreflightStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        Resolve-LaunchPortConflicts -Settings $settings
    } finally {
        Write-LaunchTiming -Phase 'Port checks' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $portPreflightStarted)
    }

    $dependencyStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        Initialize-Environment
        $backendPython = $VenvPython
        if ($studio) {
            $selectedStudioProfile = Resolve-StudioProfile
            if (-not (Test-StudioBackendDependenciesReady -Profile $selectedStudioProfile)) {
                Write-Step "XREPORT Studio $selectedStudioProfile environment is missing or out of date; installing dependencies."
                Ensure-PortableRuntimes
                Install-StudioBackendDependencies -Profile $selectedStudioProfile
            }
            else {
                Write-Ok "XREPORT Studio $selectedStudioProfile environment is ready; skipped dependency installation."
            }
            $backendPython = $StudioVenvPython
        }
        else {
            if (-not (Test-BackendDependenciesReady)) {
                Write-Step 'Backend environment is missing or unusable; installing backend dependencies.'
                Ensure-PortableRuntimes
                Install-BackendDependencies -InstallationType 'Standard'
            }
            else {
                Write-Ok 'Backend environment is ready; skipped backend dependency installation.'
            }
        }
    } finally {
        Write-LaunchTiming -Phase 'Backend dependency check and setup' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $dependencyStarted)
    }

    $buildCheckStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        $buildStatus = if ($RebuildFrontend) {
            [pscustomobject]@{ IsCurrent = $false; Reason = 'RebuildRequested'; BuildFingerprint = $null }
        } else { Get-FrontendBuildStatus -Project $frontendProject }
        Write-Info "Frontend build status ($frontendProject): $(Get-FrontendBuildReasonDescription -Reason $buildStatus.Reason)."
    } finally {
        Write-LaunchTiming -Phase 'Frontend build check' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $buildCheckStarted)
    }
    $rebuildStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        Ensure-FrontendBuild -Status $buildStatus -Project $frontendProject | Out-Null
    } finally {
        Write-LaunchTiming -Phase 'Frontend build preparation' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $rebuildStarted)
    }

    $backendPreparationStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        if (-not (Test-Path -LiteralPath $backendPython)) {
            throw "Virtual-environment Python was not found at $backendPython."
        }
        $backendAppPath = Join-Path $RepoRoot 'app'
        $entryArguments = if ($studio) { @('-m', 'xreport_studio.entry') } else { @('-m', 'xreport_inference.entry') }
        $appUrl = Get-LocalServiceUrl -HostName ([string]$settings.FASTAPI_HOST) -Port ([int]$settings.FASTAPI_PORT)
        $healthUrl = "$appUrl/api/health"
        $launchToken = New-LauncherToken
        $previousServeClient = [Environment]::GetEnvironmentVariable('XREPORT_SERVE_CLIENT', 'Process')
        $previousApp = [Environment]::GetEnvironmentVariable('XREPORT_APP', 'Process')
        $previousLaunchToken = [Environment]::GetEnvironmentVariable('XREPORT_LAUNCH_TOKEN', 'Process')
        $backendProcess = $null
    } finally {
        Write-LaunchTiming -Phase 'Backend launch preparation' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $backendPreparationStarted)
    }
    $backendStartStarted = $launchStopwatch.ElapsedMilliseconds
    try {
        try {
            $env:XREPORT_SERVE_CLIENT = '1'
            $env:XREPORT_APP = if ($studio) { 'studio' } else { 'xreport' }
            $env:XREPORT_LAUNCH_TOKEN = $launchToken
            Write-Step 'Starting the FastAPI server with the built Angular frontend'
            $backendProcess = Start-Process -FilePath $backendPython `
                -ArgumentList $entryArguments `
                -WorkingDirectory $backendAppPath -NoNewWindow -PassThru
        } finally {
            Write-LaunchTiming -Phase 'Backend process start' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $backendStartStarted)
        }

        Write-Step "Waiting for FastAPI health at $healthUrl"
        $healthStarted = $launchStopwatch.ElapsedMilliseconds
        try {
            Invoke-HealthCheck -Uri $healthUrl -TimeoutSeconds 90 -Process $backendProcess -ProcessLabel 'FastAPI backend' -SuppressProgress
            Write-Ok "FastAPI is healthy at $healthUrl."
        } finally {
            Write-LaunchTiming -Phase 'Backend health readiness' -ElapsedMilliseconds ($launchStopwatch.ElapsedMilliseconds - $healthStarted)
        }
        Write-LaunchTiming -Phase 'Total time to application readiness' -ElapsedMilliseconds $launchStopwatch.ElapsedMilliseconds

        try {
            Start-Process -FilePath $appUrl -ErrorAction Stop | Out-Null
        }
        catch {
            Write-Warn "Automatic browser launch failed. Open the interface manually at $appUrl. $($_.Exception.Message)"
        }

        Write-Ok "$displayName is running from FastAPI. The application can show Database recovery if startup health reports database_recovery."
        Write-Host "Application: $appUrl"
        Write-Host "API health: $healthUrl"
        Write-Host "This launcher owns the backend lifecycle. Press Ctrl+C to stop $displayName."
        while (-not $backendProcess.HasExited) {
            Start-Sleep -Milliseconds 500
        }
        throw "FastAPI backend exited unexpectedly with code $($backendProcess.ExitCode)."
    } finally {
        try {
            if ($backendProcess) {
                if (-not (Request-SourceBackendShutdown -Process $backendProcess -BaseUrl $appUrl -LaunchToken $launchToken -Label 'FastAPI backend')) {
                    Write-Error 'FastAPI backend shutdown failed; inspect the console output and stop the captured backend process tree manually.'
                }
            }
        } finally {
            if ($null -eq $previousApp) { Remove-Item Env:XREPORT_APP -ErrorAction SilentlyContinue }
            else { $env:XREPORT_APP = $previousApp }
            if ($null -eq $previousServeClient) { Remove-Item Env:XREPORT_SERVE_CLIENT -ErrorAction SilentlyContinue }
            else { $env:XREPORT_SERVE_CLIENT = $previousServeClient }
            if ($null -eq $previousLaunchToken) { Remove-Item Env:XREPORT_LAUNCH_TOKEN -ErrorAction SilentlyContinue }
            else { $env:XREPORT_LAUNCH_TOKEN = $previousLaunchToken }
        }
    }
}

function Invoke-InstallOrUpdate {
    Ensure-PortableRuntimes
    Write-Ok 'Portable runtimes ready.'
    $installationType = Read-InstallationType
    $settings = Import-XReportEnvironment
    Stop-XReportListenersOnPorts -Ports @([int]$settings.UI_PORT)
    Install-Dependencies -BuildFrontend -InstallationType $installationType
    Write-Step 'Synchronizing database schema'
    Invoke-InitializeDatabase
    Write-Ok 'Dependencies installed and frontend built successfully'
}

function Invoke-InstallStudio {
    $selectedStudioProfile = Resolve-StudioProfile -InstallationAction
    Stop-XReportProcesses -Scope Studio
    Ensure-PortableRuntimes
    Install-StudioBackendDependencies -Profile $selectedStudioProfile
    $buildStatus = Get-FrontendBuildStatus -Project 'studio-angular'
    Ensure-FrontendBuild -Status $buildStatus -Project 'studio-angular' | Out-Null
    Write-Ok "XREPORT Studio $selectedStudioProfile dependencies and frontend are ready."
}

function Invoke-RebuildFrontend {
    $settings = Import-XReportEnvironment
    Ensure-PortableNodeRuntime
    Initialize-Environment
    if (-not (Test-FrontendDependenciesReady)) {
        Write-Step 'Frontend dependencies are missing or unusable; installing them.'
        Install-FrontendDependencies
    }
    Stop-XReportListenersOnPorts -Ports @([int]$settings.UI_PORT)
    $projects = if (-not $AppExplicit) { @('client-angular', 'studio-angular') } elseif ($App -eq 'Studio') { @('studio-angular') } else { @('client-angular') }
    foreach ($project in $projects) { Invoke-FrontendBuild -Project $project }
    Write-Ok 'Frontend rebuilt successfully'
}

function Get-DesktopVariants {
    param([string]$Runtime = $DesktopRuntime)
    switch ($Runtime) {
        'Cpu' { @('cpu') }
        'Cuda' { @('cuda') }
        default { @('cpu', 'cuda') }
    }
}

function Get-DesktopVersionMetadata {
    $clientVersion = ([string]((Get-Content -LiteralPath (Join-Path $ClientDir 'package.json') -Raw | ConvertFrom-Json).version)).Trim()
    $serverVersion = (Select-String -LiteralPath (Join-Path $ServerDir 'pyproject.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
    $backendVersion = $serverVersion
    $cargoVersion = (Select-String -LiteralPath (Join-Path $DesktopTauriDir 'Cargo.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
    $tauriVersions = @()
    foreach ($config in @('tauri.cpu.conf.json', 'tauri.cuda.conf.json')) {
        $configPath = Join-Path $DesktopTauriDir $config
        $tauriVersions += ([string]((Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json).version)).Trim()
    }
    [pscustomobject]@{
        Client = $clientVersion
        Server = $serverVersion
        Backend = $backendVersion
        Cargo = $cargoVersion
        Tauri = ($tauriVersions -join ',')
    }
}

function Assert-DesktopVersion {
    param([Parameter(Mandatory = $true)][string]$ExpectedVersion)
    $metadata = Get-DesktopVersionMetadata
    $values = @($metadata.Client, $metadata.Server, $metadata.Backend, $metadata.Cargo) + @($metadata.Tauri -split ',')
    if (($values | Where-Object { $_ -ne $ExpectedVersion }).Count -gt 0) {
        throw "Desktop version drift detected. Expected $ExpectedVersion; metadata: $($metadata | ConvertTo-Json -Compress)"
    }
    Write-Ok "Desktop version metadata is synchronized at $ExpectedVersion"
}

function Assert-DesktopSourceState {
    $status = @(git -C $RepoRoot status --porcelain)
    if ($status.Count -gt 0 -and -not $AllowDirtyTree) {
        throw 'Desktop release requires a clean git tree. Use -AllowDirtyTree only for diagnostic builds.'
    }
    if ($status.Count -gt 0) {
        Write-Warn 'Building from a dirty tree because -AllowDirtyTree was supplied.'
    }
    return [pscustomobject]@{
        Dirty = ($status.Count -gt 0)
        Commit = ((git -C $RepoRoot rev-parse HEAD).Trim())
    }
}

function Get-DesktopConfigPath {
    param(
        [Parameter(Mandatory = $true)][string]$Variant,
        [string]$ReleaseVersion = $Version,
        [switch]$Development
    )
    $sourceName = if ($Variant -eq 'cpu') { 'tauri.cpu.conf.json' } else { 'tauri.cuda.conf.json' }
    $sourcePath = Join-Path $DesktopTauriDir $sourceName
    $configPath = Join-Path $DesktopBuildDir "tauri-$Variant-$ReleaseVersion.json"
    New-Item -ItemType Directory -Path $DesktopBuildDir -Force | Out-Null
    $config = Get-Content -LiteralPath $sourcePath -Raw | ConvertFrom-Json
    $capabilityPath = Join-Path $DesktopTauriDir 'capabilities\default.json'
    $capability = Get-Content -LiteralPath $capabilityPath -Raw | ConvertFrom-Json
    if ($config.app.security.PSObject.Properties.Name -contains 'capabilities') {
        $config.app.security.capabilities = @($capability)
    }
    else {
        $config.app.security | Add-Member -MemberType NoteProperty -Name capabilities -Value @($capability)
    }
    $config.version = $ReleaseVersion
    if ($Development) {
        $config.build.devUrl = Get-LocalServiceUrl `
            -HostName ([string]$env:UI_HOST) `
            -Port ([int]$env:UI_PORT)
    }
    if ($Development -and $config.bundle.PSObject.Properties.Name -contains 'resources') {
        $config.bundle.PSObject.Properties.Remove('resources')
    }
    if ($OfflineWebView2) {
        $config.bundle.windows.webviewInstallMode = [pscustomobject]@{ type = 'offlineInstaller' }
    }
    $config | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $configPath -Encoding utf8
    return $configPath
}

function Invoke-DesktopFrontendBuild {
    param([switch]$Strict)
    if ($Strict) {
        Install-FrontendDependencies -Locked
    }
    elseif (-not (Test-FrontendDependenciesReady)) {
        Ensure-PortableNodeRuntime
        foreach ($line in @(Install-FrontendDependencies)) { Write-Host $line }
    }
    foreach ($line in @(Invoke-FrontendBuild)) { Write-Host $line }
    $frontendOutput = Join-Path $ClientDir 'dist\client-angular\browser\index.html'
    if (-not (Test-Path -LiteralPath $frontendOutput)) {
        throw "Angular production output was not created: $frontendOutput"
    }
    $frontendDist = Split-Path -Parent $frontendOutput
    $desktopUi = Join-Path $DesktopTauriDir 'ui'
    if (Test-Path -LiteralPath $desktopUi) { [void](Remove-LauncherPath -Path $desktopUi -Activity 'XREPORT: refresh desktop UI staging' -Strict) }
    New-Item -ItemType Directory -Path $desktopUi -Force | Out-Null
    foreach ($entry in @(Get-ChildItem -LiteralPath $frontendDist -Force)) {
        Copy-Item -LiteralPath $entry.FullName -Destination $desktopUi -Recurse -Force
    }
    return $frontendDist
}

function Invoke-DesktopBackendFreeze {
    param(
        [Parameter(Mandatory = $true)][string]$Variant,
        [Parameter(Mandatory = $true)][string]$SourceCommit,
        [Parameter(Mandatory = $true)][string]$FrontendDist
    )
    $stagingRoot = Join-Path $DesktopBuildDir "runtime-staging\$Variant"
    $distRoot = Join-Path $DesktopBuildDir "pyinstaller\$Variant\dist"
    $workRoot = Join-Path $DesktopBuildDir "pyinstaller\$Variant\work"
    if (Test-Path -LiteralPath $stagingRoot) { [void](Remove-LauncherPath -Path $stagingRoot -Activity 'XREPORT: refresh desktop runtime staging' -Strict) }
    if (Test-Path -LiteralPath $distRoot) { [void](Remove-LauncherPath -Path $distRoot -Activity 'XREPORT: refresh PyInstaller output' -Strict) }
    if (Test-Path -LiteralPath $workRoot) { [void](Remove-LauncherPath -Path $workRoot -Activity 'XREPORT: refresh PyInstaller work area' -Strict) }
    New-Item -ItemType Directory -Path $stagingRoot, $distRoot, $workRoot | Out-Null

    $previousPythonPath = $env:PYTHONPATH
    $cpuOverlay = Join-Path $DesktopBuildDir 'cpu-overlay'
    try {
        if ($Variant -eq 'cpu') {
            if (Test-Path -LiteralPath $cpuOverlay) { [void](Remove-LauncherPath -Path $cpuOverlay -Activity 'XREPORT: refresh CPU overlay' -Strict) }
            New-Item -ItemType Directory -Path $cpuOverlay -Force | Out-Null
            Write-Step 'Preparing isolated CPU Torch overlay (the CUDA development environment is unchanged)'
            foreach ($line in @(Invoke-Checked -FilePath $UvExe -ArgumentList @(
                'pip', 'install', '--python', $VenvPython, '--target', $cpuOverlay,
                '--require-hashes', '--no-deps', '--only-binary', ':all:',
                '--index-url', 'https://download.pytorch.org/whl/cpu',
                '--requirement', $DesktopCpuRequirements
            ) -WorkingDirectory $ServerDir)) { Write-Host $line }
            $env:PYTHONPATH = "$cpuOverlay;$(Join-Path $RepoRoot 'app')"
        }
        else {
            $env:PYTHONPATH = Join-Path $RepoRoot 'app'
        }

        & $VenvPython -s -c 'import PyInstaller' *> $null
        if ($LASTEXITCODE -ne 0) {
            throw 'The locked desktop Python environment is missing PyInstaller. Re-run the desktop dependency synchronization.'
        }
        Write-Step "Freezing $Variant backend with PyInstaller"
        foreach ($line in @(Invoke-Checked -FilePath $VenvPython -ArgumentList @(
            '-s', $DesktopPythonScript, '--spec', $DesktopSpec, '--distpath', $distRoot, '--workpath', $workRoot
        ) -WorkingDirectory $RepoRoot)) { Write-Host $line }
    }
    finally {
        if ($null -eq $previousPythonPath) { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue } else { $env:PYTHONPATH = $previousPythonPath }
    }

    $frozenBackend = Join-Path $distRoot 'XREPORT-backend'
    $frozenExecutable = Join-Path $frozenBackend 'XREPORT-backend.exe'
    if (-not (Test-Path -LiteralPath $frozenExecutable)) { throw "PyInstaller did not produce $frozenExecutable" }
    # Copy the onedir container as a directory so PyInstaller's `_internal`
    # layout and its Python DLL dependency graph remain intact.
    Copy-Item -LiteralPath $frozenBackend -Destination (Join-Path $stagingRoot 'backend') -Recurse -Force
    $stagedBackend = Join-Path $stagingRoot 'backend'
    $pruneDirectoryNames = @('__pycache__', '.pytest_cache', '.ruff_cache', '.cache', 'cache', 'caches', 'tests', 'test')
    $pruneDirectories = @(Get-ChildItem -LiteralPath $stagedBackend -Directory -Recurse -Force -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -in $pruneDirectoryNames -or
        $_.Name -match '^(pytest|playwright|ruff|pyright|jupyter|notebook|pip|setuptools|uv)([-.].*)?\.dist-info$'
    } | Sort-Object @{ Expression = { $_.FullName.Length }; Descending = $false }, @{ Expression = { $_.FullName.ToUpperInvariant() }; Descending = $false })
    $pruneRoots = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($directory in $pruneDirectories) {
        $ancestor = [IO.Path]::GetDirectoryName($directory.FullName)
        $covered = $false
        while (-not [string]::IsNullOrWhiteSpace($ancestor) -and $ancestor.StartsWith("$stagedBackend\", [StringComparison]::OrdinalIgnoreCase)) {
            if ($pruneRoots.Contains($ancestor)) {
                $covered = $true
                break
            }
            $ancestor = [IO.Path]::GetDirectoryName($ancestor)
        }
        if ($covered) { continue }
        [void](Remove-LauncherPath -Path $directory.FullName -Activity "XREPORT: prune frozen backend $($directory.Name)" -Strict)
        [void]$pruneRoots.Add($directory.FullName)
    }
    foreach ($file in @(Get-ChildItem -LiteralPath $stagedBackend -File -Recurse -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Extension -in @('.pyc', '.pyo') } |
            Sort-Object @{ Expression = { $_.FullName.ToUpperInvariant() }; Descending = $false })) {
        [void](Remove-LauncherPath -Path $file.FullName -PreserveNames @() -Activity "XREPORT: remove frozen bytecode $($file.Name)" -Strict)
    }
    Copy-Item -LiteralPath $FrontendDist -Destination (Join-Path $stagingRoot 'client') -Recurse -Force
    New-Item -ItemType Directory -Path (Join-Path $stagingRoot 'settings') -Force | Out-Null
    Copy-Item -LiteralPath $EnvExample -Destination (Join-Path $stagingRoot 'settings\.env.example') -Force
    return $stagingRoot
}

function Add-DesktopRuntimeOverlay {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string]$Archive
    )
    # A CUDA archive is too large for include_bytes!/rustc and for an
    # in-memory PowerShell read.  Append it as a PE overlay with a fixed
    # footer; the Rust shell seeks directly to that bounded ZIP region.
    $temporary = "$Executable.runtime-overlay.tmp"
    if (Test-Path -LiteralPath $temporary) {
        [void](Remove-LauncherPath -Path $temporary -PreserveNames @() -Activity 'XREPORT: remove stale runtime overlay' -Strict)
    }
    $source = $null
    $archiveStream = $null
    $output = $null
    try {
        $source = [IO.File]::OpenRead($Executable)
        $archiveStream = [IO.File]::OpenRead($Archive)
        $output = [IO.File]::Open($temporary, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None)
        $source.CopyTo($output, 4MB)
        $archiveOffset = [UInt64]$output.Position
        $archiveStream.CopyTo($output, 4MB)
        $archiveLength = [UInt64]($output.Position - [Int64]$archiveOffset)
        $magic = [Text.Encoding]::ASCII.GetBytes('XRPZIP01')
        $output.Write($magic, 0, $magic.Length)
        $offsetBytes = [BitConverter]::GetBytes($archiveOffset)
        $lengthBytes = [BitConverter]::GetBytes($archiveLength)
        $output.Write($offsetBytes, 0, $offsetBytes.Length)
        $output.Write($lengthBytes, 0, $lengthBytes.Length)
    }
    finally {
        if ($null -ne $output) { $output.Dispose() }
        if ($null -ne $archiveStream) { $archiveStream.Dispose() }
        if ($null -ne $source) { $source.Dispose() }
    }
    Move-Item -LiteralPath $temporary -Destination $Executable -Force
}

function Invoke-DesktopVariantBuild {
    param(
        [Parameter(Mandatory = $true)][string]$Variant,
        [Parameter(Mandatory = $true)][string]$SourceCommit,
        [Parameter(Mandatory = $true)][bool]$DirtyTree,
        [Parameter(Mandatory = $true)][string]$FrontendDist,
        [ValidateSet('Portable', 'Msi', 'All')][string]$Target = $DesktopTarget,
        [string]$ReleaseVersion = $Version
    )
    $stagingRoot = Invoke-DesktopBackendFreeze -Variant $Variant -SourceCommit $SourceCommit -FrontendDist $FrontendDist
        $archivePath = Join-Path $DesktopTauriDir 'generated\runtime.zip'
        $auditPath = Join-Path $RepoRoot "runtimes\cache\desktop-validation\runtime-$Variant-$ReleaseVersion.json"
        $artifactPrefix = Join-Path $DesktopReleaseDir "XREPORT-v$ReleaseVersion-windows-x64-$Variant"
        foreach ($staleArtifact in @(
            "${artifactPrefix}-portable.exe",
            "${artifactPrefix}.msi",
            "${artifactPrefix}.sha256",
            "${artifactPrefix}-build.json"
        )) {
            if (Test-Path -LiteralPath $staleArtifact) {
                [void](Remove-LauncherPath -Path $staleArtifact -PreserveNames @() -Activity "XREPORT: remove stale release file $([IO.Path]::GetFileName($staleArtifact))" -Strict)
            }
        }
        if (Test-Path -LiteralPath $auditPath) {
            [void](Remove-LauncherPath -Path $auditPath -PreserveNames @() -Activity 'XREPORT: remove stale runtime audit' -Strict)
        }
        New-Item -ItemType Directory -Path (Split-Path -Parent $archivePath), (Split-Path -Parent $auditPath) -Force | Out-Null
        if (Test-Path -LiteralPath $archivePath) {
            [void](Remove-LauncherPath -Path $archivePath -PreserveNames @() -Activity 'XREPORT: remove stale runtime archive' -Strict)
        }
        $bundleArgs = @(
            $DesktopBundleScript, '--staging', $stagingRoot, '--output', $archivePath,
            '--version', $ReleaseVersion, '--variant', $Variant, '--architecture', $DesktopArchitecture,
            '--source-commit', $SourceCommit, '--audit', $auditPath
        )
        if ($DirtyTree) { $bundleArgs += '--dirty' }
        Invoke-Checked -FilePath $VenvPython -ArgumentList $bundleArgs -WorkingDirectory $RepoRoot
        $runtimeManifestJson = Get-Content -LiteralPath $auditPath -Raw
        $runtimeManifest = $runtimeManifestJson | ConvertFrom-Json
        $createdUtcMatch = [regex]::Match($runtimeManifestJson, '"created_utc"\s*:\s*"([^"]+)"')
        if (-not $createdUtcMatch.Success) { throw "Runtime audit is missing a raw created_utc value: $auditPath" }
        $createdUtc = $createdUtcMatch.Groups[1].Value
        Invoke-Checked -FilePath $VenvPython -ArgumentList @(
            $DesktopRuntimeVerifier, '--archive', $archivePath, '--version', $ReleaseVersion,
            '--variant', $Variant, '--architecture', $DesktopArchitecture, '--source-commit', $SourceCommit
        ) -WorkingDirectory $RepoRoot

        $configPath = Get-DesktopConfigPath -Variant $Variant -ReleaseVersion $ReleaseVersion
        $cargoTargetRoot = Join-Path $DesktopBuildDir "cargo-target\$Variant"
        if (Test-Path -LiteralPath $cargoTargetRoot) { [void](Remove-LauncherPath -Path $cargoTargetRoot -Activity "XREPORT: refresh Cargo target $Variant" -Strict) }
        $previousVariant = $env:XREPORT_DESKTOP_VARIANT
        $previousCargoTarget = $env:CARGO_TARGET_DIR
        $env:XREPORT_DESKTOP_VARIANT = $Variant
        $env:CARGO_TARGET_DIR = $cargoTargetRoot
        $releaseTarget = Join-Path $cargoTargetRoot 'release'
        $msiDir = Join-Path $releaseTarget 'bundle\msi'
        try {
            $buildArgs = @('exec', '--', 'tauri', 'build', '--config', $configPath, '--ci', '--no-sign')
            if ($Target -eq 'Msi' -or $Target -eq 'All') { $buildArgs += @('--bundles', 'msi') } else { $buildArgs += '--no-bundle' }
            $buildArgs += @('--', '--locked')
            Write-Step "Building Tauri $Variant release"
            Invoke-Checked -FilePath $NpmCmd -ArgumentList $buildArgs -WorkingDirectory $DesktopDir
        }
        finally {
            if ($null -eq $previousVariant) { Remove-Item Env:XREPORT_DESKTOP_VARIANT -ErrorAction SilentlyContinue } else { $env:XREPORT_DESKTOP_VARIANT = $previousVariant }
            if ($null -eq $previousCargoTarget) { Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue } else { $env:CARGO_TARGET_DIR = $previousCargoTarget }
        }

        New-Item -ItemType Directory -Path $DesktopReleaseDir -Force | Out-Null
        $portablePath = Join-Path $DesktopReleaseDir "XREPORT-v$ReleaseVersion-windows-x64-$Variant-portable.exe"
        $rawExe = Join-Path $releaseTarget 'xreport-desktop.exe'
        if (-not (Test-Path -LiteralPath $rawExe)) { throw "Expected Tauri executable not found: $rawExe" }
        $fileVersion = (Get-Item -LiteralPath $rawExe).VersionInfo.FileVersion
        if (-not $fileVersion -or $fileVersion -notlike "$ReleaseVersion*") { throw "Tauri executable version mismatch or missing file metadata: $fileVersion" }
        if ($Target -eq 'Portable' -or $Target -eq 'All') {
            Add-DesktopRuntimeOverlay -Executable $rawExe -Archive $archivePath
            Copy-Item -LiteralPath $rawExe -Destination $portablePath -Force
        }

        $msiPath = Join-Path $DesktopReleaseDir "XREPORT-v$ReleaseVersion-windows-x64-$Variant.msi"
        if ($Target -eq 'Msi' -or $Target -eq 'All') {
            $variantToken = if ($Variant -eq 'cpu') { '(?i)cpu' } else { '(?i)cuda' }
            $candidates = @(Get-ChildItem -LiteralPath $msiDir -File -Filter '*.msi' | Where-Object { $_.Name -match [regex]::Escape($ReleaseVersion) -and $_.Name -match '(?i)xreport' -and $_.Name -match $variantToken })
            if ($candidates.Count -ne 1) { throw "Expected exactly one versioned $Variant MSI; found $($candidates.Count): $($candidates.Name -join ', ')" }
            Copy-Item -LiteralPath $candidates[0].FullName -Destination $msiPath -Force
        }

        $artifactPaths = @()
        if (Test-Path -LiteralPath $portablePath) { $artifactPaths += $portablePath }
        if (Test-Path -LiteralPath $msiPath) { $artifactPaths += $msiPath }
        if ($artifactPaths.Count -eq 0) { throw "No $Variant desktop artifacts were produced" }
        $checksumPath = Join-Path $DesktopReleaseDir "XREPORT-v$ReleaseVersion-windows-x64-$Variant.sha256"
        $checksumLines = foreach ($artifact in $artifactPaths) {
            $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $artifact).Hash.ToLowerInvariant()
            "$hash  $([IO.Path]::GetFileName($artifact))"
        }
        $checksumLines | Set-Content -LiteralPath $checksumPath -Encoding ascii
        $metadataPath = Join-Path $DesktopReleaseDir "XREPORT-v$ReleaseVersion-windows-x64-$Variant-build.json"
        [pscustomobject]@{
            format = 2
            application = 'XREPORT'
            version = $ReleaseVersion
            variant = $Variant
            architecture = $DesktopArchitecture
            source_commit = $SourceCommit
            dirty_tree = $DirtyTree
            # Windows PowerShell converts ISO timestamps to DateTime values while
            # deserializing JSON. Preserve the source string so release metadata
            # stays locale-independent and matches the runtime audit exactly.
            created_utc = $createdUtc
            payload_sha256 = [string]$runtimeManifest.payload_sha256
            webview2 = if ($OfflineWebView2) { 'offlineInstaller' } else { 'embedBootstrapper' }
            artifacts = @($artifactPaths | ForEach-Object { [IO.Path]::GetFileName($_) })
            checksums = [IO.Path]::GetFileName($checksumPath)
        } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $metadataPath -Encoding utf8
        Write-Ok "$Variant desktop artifacts written under $DesktopReleaseDir"
}

function Invoke-BuildDesktopRelease {
    param(
        [string[]]$Variants,
        [ValidateSet('Portable', 'Msi', 'All')][string]$Target = $DesktopTarget,
        [string]$ReleaseVersion = $Version
    )
    $selectedVariants = if ($Variants -and $Variants.Count -gt 0) { @($Variants) } else { @(Get-DesktopVariants) }
        $invalidVariants = @($selectedVariants | Where-Object { $_ -notin @('cpu', 'cuda') })
        if ($invalidVariants.Count -gt 0) { throw "Unsupported desktop runtime variant: $($invalidVariants -join ', ')" }

        Assert-DesktopVersion -ExpectedVersion $ReleaseVersion
        $sourceState = Assert-DesktopSourceState
        if ($Force -and (Test-Path -LiteralPath $DesktopReleaseDir)) {
            if (-not (Confirm-DestructiveAction 'replace the existing desktop release output')) { return }
            [void](Remove-LauncherPath -Path $DesktopReleaseDir -PreserveNames @() -Activity 'XREPORT: remove existing desktop release' -Strict)
        }
        foreach ($generatedPath in @(
            (Join-Path $DesktopTauriDir 'ui'),
            (Join-Path $DesktopTauriDir 'generated\runtime.zip')
        )) {
            if (Test-Path -LiteralPath $generatedPath) {
                [void](Remove-LauncherPath -Path $generatedPath -PreserveNames @() -Activity "XREPORT: remove generated release path $([IO.Path]::GetFileName($generatedPath))" -Strict)
            }
        }
        try {
            Ensure-PortableRuntimes -IncludeRust
            Install-Dependencies -Locked -InstallationType 'Desktop'
            $frontendDist = Invoke-DesktopFrontendBuild
            foreach ($variant in @($selectedVariants)) {
                Invoke-DesktopVariantBuild -Variant $variant -SourceCommit $sourceState.Commit -DirtyTree $sourceState.Dirty -FrontendDist $frontendDist -Target $Target -ReleaseVersion $ReleaseVersion
            }
        }
        finally {
            Remove-Item Env:XREPORT_DESKTOP_VARIANT -ErrorAction SilentlyContinue
        }
    Write-Ok 'Desktop release build completed. Unsigned artifacts require WebView2 on the target machine.'
}

function Get-DesktopArtifactDefinitions {
    param([string]$ReleaseVersion = $Version)
    $prefix = "XREPORT-v$ReleaseVersion-windows-x64"
    @(
        [pscustomobject]@{
            Key = 'CpuPortable'
            Label = 'CPU portable executable'
            Variant = 'cpu'
            Target = 'Portable'
            Path = (Join-Path $DesktopReleaseDir "$prefix-cpu-portable.exe")
        }
        [pscustomobject]@{
            Key = 'CpuMsi'
            Label = 'CPU MSI installer'
            Variant = 'cpu'
            Target = 'Msi'
            Path = (Join-Path $DesktopReleaseDir "$prefix-cpu.msi")
        }
        [pscustomobject]@{
            Key = 'CudaPortable'
            Label = 'CUDA portable executable'
            Variant = 'cuda'
            Target = 'Portable'
            Path = (Join-Path $DesktopReleaseDir "$prefix-cuda-portable.exe")
        }
        [pscustomobject]@{
            Key = 'CudaMsi'
            Label = 'CUDA MSI installer'
            Variant = 'cuda'
            Target = 'Msi'
            Path = (Join-Path $DesktopReleaseDir "$prefix-cuda.msi")
        }
    )
}

function Read-DesktopReleaseVersion {
    param([ValidateSet('Create', 'Remove')][string]$Operation)
    Clear-LauncherProgress
    $candidate = ([string](Read-Host "Release version to $Operation [$Version]")).Trim()
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        Clear-LauncherProgress
        return $Version
    }
    if ($candidate -notmatch '^\d+\.\d+\.\d+$') {
        throw "Invalid release version: $candidate. Use semantic version format such as 3.1.0."
    }
    Clear-LauncherProgress
    return $candidate
}

function Read-DesktopArtifactSelection {
    param(
        [Parameter(Mandatory = $true)][ValidateSet('Create', 'Remove')][string]$Operation,
        [string]$ReleaseVersion = $Version
    )
    $definitions = if ($Operation -eq 'Create') {
        @(Get-DesktopArtifactDefinitions -ReleaseVersion $ReleaseVersion)
    }
    else {
        @(
            [pscustomobject]@{ Key = 'CpuPortable'; Label = 'CPU portable executable' }
            [pscustomobject]@{ Key = 'CpuMsi'; Label = 'CPU MSI installer' }
            [pscustomobject]@{ Key = 'CudaPortable'; Label = 'CUDA portable executable' }
            [pscustomobject]@{ Key = 'CudaMsi'; Label = 'CUDA MSI installer' }
        )
    }
    while ($true) {
        Clear-LauncherProgress
        if ($script:LauncherInteractive) { try { Clear-Host } catch { } }
        Write-Host ''
        Write-Host "  DESKTOP RELEASE / $Operation" -ForegroundColor Cyan
        if ($Operation -eq 'Create') { Write-Host "  Version: v$ReleaseVersion" -ForegroundColor DarkGray }
        Write-MenuRule
        $entries = @(
            for ($index = 0; $index -lt $definitions.Count; $index++) {
                $definition = $definitions[$index]
                if ($Operation -eq 'Remove') {
                    $description = 'Remove this package for a selected version'
                }
                else {
                    $description = 'Build or rebuild this package'
                }
                [pscustomobject]@{
                    Key = $definition.Key
                    Label = $definition.Label
                    Description = $description
                    Definition = $definition
                    Destructive = $Operation -eq 'Remove'
                }
            }
            [pscustomobject]@{
                Key = 'All'
                Label = if ($Operation -eq 'Remove') { 'All artifacts for one version' } else { 'All desktop artifacts' }
                Description = if ($Operation -eq 'Remove') { 'Remove every package for a selected version' } else { 'Build all four packages' }
                Definition = $definitions
                Destructive = $Operation -eq 'Remove'
            }
            if ($Operation -eq 'Remove') {
                [pscustomobject]@{
                    Key = 'AllVersions'
                    Label = 'All versions and artifacts'
                    Description = 'Remove every release and generated desktop build state'
                    Definition = $null
                    Destructive = $true
                }
            }
            [pscustomobject]@{
                Key = 'Back'
                Label = 'Back'
                Description = 'Return to the main menu'
                Definition = $null
                Destructive = $false
            }
        )
        for ($index = 0; $index -lt $entries.Count; $index++) {
            $entries[$index] | Add-Member -NotePropertyName Number -NotePropertyValue ($index + 1) -Force
        }
        $numberWidth = ([string]$entries.Count).Length
        $labelWidth = ($entries | ForEach-Object { $_.Label.Length } | Measure-Object -Maximum).Maximum
        foreach ($entry in $entries) {
            Write-MenuItem -Entry $entry -NumberWidth $numberWidth -LabelWidth $labelWidth
        }
        Write-Host ''

        $selection = ([string](Read-Host "  Select an option (1-$($entries.Count))")).Trim()
        $selectedNumber = 0
        if (-not [int]::TryParse($selection, [ref]$selectedNumber) -or $selectedNumber -lt 1 -or $selectedNumber -gt $entries.Count) {
            Write-Warn "Invalid option. Select a number from 1 through $($entries.Count)."
            Wait-ForMenu
            continue
        }
        $selectedEntry = $entries[$selectedNumber - 1]
        if ($selectedEntry.Key -eq 'Back') {
            Clear-LauncherProgress
            return $null
        }
        if ($Operation -eq 'Remove') {
            Clear-LauncherProgress
            if ($selectedEntry.Key -eq 'AllVersions') {
                return [pscustomobject]@{ AllVersions = $true; Keys = @() }
            }
            $keys = if ($selectedEntry.Key -eq 'All') { @($definitions | Select-Object -ExpandProperty Key) } else { @($selectedEntry.Key) }
            return [pscustomobject]@{ AllVersions = $false; Keys = $keys }
        }
        if ($selectedEntry.Key -eq 'All') {
            Clear-LauncherProgress
            return @($definitions)
        }
        Clear-LauncherProgress
        return @($selectedEntry.Definition)
    }
}

function Invoke-CreateDesktopArtifactsMenu {
    $releaseVersion = Read-DesktopReleaseVersion -Operation 'Create'
    $selected = Read-DesktopArtifactSelection -Operation 'Create' -ReleaseVersion $releaseVersion
    if ($null -eq $selected) {
        Clear-LauncherProgress
        return
    }

    $selectedDefinitions = @($selected)
    $plan = foreach ($variant in @($selectedDefinitions | Select-Object -ExpandProperty Variant -Unique)) {
        $variantTargets = @($selectedDefinitions | Where-Object { $_.Variant -eq $variant } | Select-Object -ExpandProperty Target -Unique)
        [pscustomobject]@{
            Variant = $variant
            Target = if ($variantTargets.Count -gt 1) { 'All' } else { $variantTargets[0] }
        }
    }
    foreach ($targetGroup in @($plan | Group-Object -Property Target)) {
        $variants = @($targetGroup.Group | Select-Object -ExpandProperty Variant)
        Write-Step "Creating $($targetGroup.Name) artifact(s) for $($variants -join ', ') at v$releaseVersion"
        Invoke-BuildDesktopRelease -Variants $variants -Target $targetGroup.Name -ReleaseVersion $releaseVersion
    }
}

function Update-DesktopVariantReleaseMetadata {
    param(
        [Parameter(Mandatory = $true)][string]$Variant,
        [Parameter(Mandatory = $true)][string]$ReleaseVersion
    )
    $definitions = @(Get-DesktopArtifactDefinitions -ReleaseVersion $ReleaseVersion | Where-Object { $_.Variant -eq $Variant } | Sort-Object Target)
    $payloads = @($definitions | Where-Object { Test-Path -LiteralPath $_.Path })
    $prefix = "XREPORT-v$ReleaseVersion-windows-x64-$Variant"
    $checksumPath = Join-Path $DesktopReleaseDir "$prefix.sha256"
    $metadataPath = Join-Path $DesktopReleaseDir "$prefix-build.json"

    if ($payloads.Count -eq 0) {
        foreach ($sidecar in @($checksumPath, $metadataPath)) {
            if (Test-Path -LiteralPath $sidecar) {
                [void](Remove-LauncherPath -Path $sidecar -PreserveNames @() -Activity "XREPORT: remove stale release manifest $([IO.Path]::GetFileName($sidecar))" -Strict)
            }
        }
        return
    }

    $checksumLines = foreach ($payload in $payloads) {
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $payload.Path).Hash.ToLowerInvariant()
        "$hash  $([IO.Path]::GetFileName($payload.Path))"
    }
    $checksumLines | Set-Content -LiteralPath $checksumPath -Encoding ascii

    if (Test-Path -LiteralPath $metadataPath) {
        try {
            $metadata = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
            $metadata.artifacts = @($payloads | ForEach-Object { [IO.Path]::GetFileName($_.Path) })
            $metadata.checksums = [IO.Path]::GetFileName($checksumPath)
            $metadata | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $metadataPath -Encoding utf8
        }
        catch {
            Write-Warn "Could not update release metadata ${metadataPath}: $($_.Exception.Message)"
        }
    }
}

function Invoke-RemoveDesktopArtifacts {
    param(
        [Parameter(Mandatory = $true)][object[]]$Selections,
        [Parameter(Mandatory = $true)][string]$ReleaseVersion
    )
    $targets = @($Selections | ForEach-Object { [pscustomobject]@{ Path = $_.Path; Label = 'Selected desktop release artifact'; KeepRoot = $false; PreserveNames = @() } })
    $plan = New-XReportCleanupPlan -Targets $targets -AllowedRoots @(Get-CleanupAllowedRoots)
    Write-CleanupPlan -Plan $plan
    if ($DryRun) {
        Write-CleanupResult -Result (Invoke-XReportCleanupPlan -Plan $plan -DryRun -Verbose:($VerbosePreference -eq 'Continue'))
        return
    }
    Assert-XReportStoppedForCleanup
    if (-not (Confirm-DestructiveAction 'remove the selected desktop release artifacts')) { return }
    $result = Invoke-XReportCleanupPlan -Plan $plan -Verbose:($VerbosePreference -eq 'Continue')
    Write-CleanupResult -Result $result
    if ($result.FailedCount -gt 0) { throw "Desktop release removal failed for $($result.FailedCount) target(s)." }

    foreach ($variant in @($Selections | Select-Object -ExpandProperty Variant -Unique)) {
        Update-DesktopVariantReleaseMetadata -Variant $variant -ReleaseVersion $ReleaseVersion
    }
    if ((Test-Path -LiteralPath $DesktopReleaseDir -PathType Container) -and -not (Get-ChildItem -LiteralPath $DesktopReleaseDir -Force)) {
        [void](Remove-LauncherPath -Path $DesktopReleaseDir -PreserveNames @() -Activity 'XREPORT: remove empty release directory' -Strict)
    }
    Write-Ok "Removed $($result.CleanedCount) selected release path(s); remaining manifests were synchronized."
}

function Invoke-RemoveDesktopArtifactsMenu {
    $selected = Read-DesktopArtifactSelection -Operation 'Remove'
    if ($null -eq $selected) {
        Clear-LauncherProgress
        return
    }
    if ($selected.AllVersions) {
        Invoke-RemoveAllDesktopReleaseArtifacts
        return
    }

    $releaseVersion = Read-DesktopReleaseVersion -Operation 'Remove'
    $selections = @(Get-DesktopArtifactDefinitions -ReleaseVersion $releaseVersion | Where-Object { $_.Key -in $selected.Keys })
    if ($selections.Count -eq 0) { throw "No desktop release selections resolved for version $releaseVersion" }
    Invoke-RemoveDesktopArtifacts -Selections $selections -ReleaseVersion $releaseVersion
}

function Invoke-LaunchDesktopDev {
    $settings = Import-XReportEnvironment
    Resolve-LaunchPortConflicts -Settings $settings -IncludeUiPort
    Ensure-PortableRuntimes
    Initialize-Environment
    if (-not (Test-BackendDependenciesReady)) {
        Install-BackendDependencies -InstallationType 'Standard'
    }
    if (-not (Test-FrontendDependenciesReady)) { Install-FrontendDependencies }
    if (-not (Test-DesktopDependenciesReady)) { Install-DesktopDependencies }
    Invoke-DesktopFrontendBuild | Out-Null

    $backendAppPath = Join-Path $RepoRoot 'app'
    $launchToken = New-LauncherToken
    $appUrl = Get-LocalServiceUrl -HostName ([string]$settings.FASTAPI_HOST) -Port ([int]$settings.FASTAPI_PORT)
    $uiUrl = Get-LocalServiceUrl -HostName ([string]$settings.UI_HOST) -Port ([int]$settings.UI_PORT)
    $backendProxyHost = Get-LoopbackHost -HostName ([string]$settings.FASTAPI_HOST)
    $logDirectory = Get-XReportLogDirectory
    $logStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $backendStdout = Join-Path $logDirectory "tauri-dev-backend-$logStamp.stdout.log"
    $backendStderr = Join-Path $logDirectory "tauri-dev-backend-$logStamp.stderr.log"
    $frontendStdout = Join-Path $logDirectory "tauri-dev-bundle-$logStamp.stdout.log"
    $frontendStderr = Join-Path $logDirectory "tauri-dev-bundle-$logStamp.stderr.log"
    $previousLaunchToken = [Environment]::GetEnvironmentVariable('XREPORT_LAUNCH_TOKEN', 'Process')
    $previousServeClient = [Environment]::GetEnvironmentVariable('XREPORT_SERVE_CLIENT', 'Process')
    $previousDesktopDev = [Environment]::GetEnvironmentVariable('XREPORT_DESKTOP_DEV', 'Process')
    $backendProcess = $null
    $frontendProcess = $null
    try {
        $env:XREPORT_LAUNCH_TOKEN = $launchToken
        Remove-Item Env:XREPORT_SERVE_CLIENT -ErrorAction SilentlyContinue
        Write-Info "Development logs will be retained under $logDirectory"
        Write-Step 'Starting the source FastAPI backend and built-bundle development server'
        $backendProcess = Start-Process -FilePath $VenvPython `
            -ArgumentList @('-m', 'xreport_inference.entry') `
            -WorkingDirectory $backendAppPath -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput $backendStdout -RedirectStandardError $backendStderr
        $quotedFrontendServerScript = '"' + $FrontendServerScript + '"'
        $frontendProcess = Start-Process -FilePath $NodeExe `
            -ArgumentList @($quotedFrontendServerScript, '--host', $settings.UI_HOST, '--port', $settings.UI_PORT, '--api-base-url', $settings.UI_API_BASE_URL, '--backend-host', $backendProxyHost, '--backend-port', $settings.FASTAPI_PORT) `
            -WorkingDirectory $ClientDir -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput $frontendStdout -RedirectStandardError $frontendStderr

        Invoke-HealthCheck -Uri "$appUrl/api/health" -TimeoutSeconds 90 -Process $backendProcess -ProcessLabel 'Tauri development backend'
        Invoke-HealthCheck -Uri "$uiUrl/" -TimeoutSeconds 60 -Process $frontendProcess -ProcessLabel 'Built-bundle development server'
        Write-Info "Backend logs: $backendStdout; $backendStderr"
        Write-Info "Built-bundle logs: $frontendStdout; $frontendStderr"

        $env:XREPORT_DESKTOP_DEV = '1'
        $devConfigPath = Get-DesktopConfigPath -Variant 'cpu' -ReleaseVersion $Version -Development
        Write-Step 'Launching the debug Tauri shell in this launcher console.'
        Invoke-Checked -FilePath $NpmCmd -ArgumentList @('exec', '--', 'tauri', 'dev', '--config', $devConfigPath) -WorkingDirectory $DesktopDir
    }
    finally {
        $shutdownSucceeded = $true
        try {
            if ($backendProcess) {
                try {
                    if (-not (Request-SourceBackendShutdown `
                        -Process $backendProcess -BaseUrl $appUrl -LaunchToken $launchToken `
                        -Label 'Tauri development backend')) {
                        $shutdownSucceeded = $false
                    }
                } catch {
                    $shutdownSucceeded = $false
                    Write-Warn "Tauri development backend cleanup failed: $($_.Exception.Message)"
                }
            }
            if ($frontendProcess) {
                try {
                    if (-not (Stop-OwnedProcessTree -Process $frontendProcess -Label 'Built-bundle development server' -GraceSeconds 2)) {
                        $shutdownSucceeded = $false
                    }
                } catch {
                    $shutdownSucceeded = $false
                    Write-Warn "Built-bundle development server cleanup failed: $($_.Exception.Message)"
                }
            }
        } finally {
            if ($null -eq $previousDesktopDev) { Remove-Item Env:XREPORT_DESKTOP_DEV -ErrorAction SilentlyContinue }
            else { $env:XREPORT_DESKTOP_DEV = $previousDesktopDev }
            if ($null -eq $previousServeClient) { Remove-Item Env:XREPORT_SERVE_CLIENT -ErrorAction SilentlyContinue }
            else { $env:XREPORT_SERVE_CLIENT = $previousServeClient }
            if ($null -eq $previousLaunchToken) { Remove-Item Env:XREPORT_LAUNCH_TOKEN -ErrorAction SilentlyContinue }
            else { $env:XREPORT_LAUNCH_TOKEN = $previousLaunchToken }
            Write-Info "Tauri development logs retained at $logDirectory"
        }
        if (-not $shutdownSucceeded) {
            Write-Warn "Tauri development shutdown was incomplete. Logs remain available under $logDirectory."
        }
    }
}

function Get-DesktopGeneratedStateTargets {
    $generatedConfigs = @(Get-ChildItem -LiteralPath $DesktopBuildDir -File -Filter 'tauri-*.json' -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    $targets = @(
        (Join-Path $DesktopDir 'node_modules'),
        (Join-Path $DesktopBuildDir '__pycache__'),
        (Join-Path $DesktopBuildDir 'runtime-staging'),
        (Join-Path $DesktopBuildDir 'pyinstaller'),
        (Join-Path $DesktopBuildDir 'cpu-overlay'),
        (Join-Path $DesktopBuildDir 'cargo-target'),
        $DesktopTargetDir,
        # This ignored tree contains obsolete nested build output from early desktop builds.
        (Join-Path $DesktopTauriDir 'app'),
        (Join-Path $DesktopTauriDir 'gen'),
        (Join-Path $DesktopTauriDir 'ui')
    ) + $generatedConfigs
    foreach ($target in $targets) {
        [pscustomobject]@{ Path = $target; Label = 'Generated desktop build state'; KeepRoot = $false; PreserveNames = @() }
    }
    $generatedDir = Join-Path $DesktopTauriDir 'generated'
    [pscustomobject]@{ Path = $generatedDir; Label = 'Generated Tauri runtime state'; KeepRoot = $false; PreserveNames = @() }
}

function Invoke-RemoveAllDesktopReleaseArtifacts {
    $artifactPattern = '^XREPORT-v\d+\.\d+\.\d+-windows-x64-(?:cpu|cuda)(?:-portable\.exe|\.msi|\.sha256|-build\.json)$'
    $targets = [Collections.Generic.List[object]]::new()
    if (Test-Path -LiteralPath $DesktopReleaseDir) {
        $artifacts = @(Get-ChildItem -LiteralPath $DesktopReleaseDir -File | Where-Object { $_.Name -match $artifactPattern })
        foreach ($artifact in $artifacts) {
            [void]$targets.Add([pscustomobject]@{ Path = $artifact.FullName; Label = 'Generated desktop release artifact'; KeepRoot = $false; PreserveNames = @() })
        }
    }
    foreach ($target in @(Get-DesktopGeneratedStateTargets)) { [void]$targets.Add($target) }
    Invoke-MaintenanceCleanup -Targets @($targets) -Description 'remove all desktop release artifacts and generated build state' | Out-Null
    if (-not $DryRun) { Write-Ok 'Desktop release artifacts and generated build state were removed; installed applications and user data were preserved.' }
}

function Invoke-RemoveDesktopRelease {
    if ($script:AllDesktopReleases) {
        Invoke-RemoveAllDesktopReleaseArtifacts
        return
    }
    if ([string]::IsNullOrWhiteSpace($Version)) {
        throw 'RemoveDesktopRelease requires -Version for one release or -AllDesktopReleases to remove all releases and generated build state.'
    }
    if ($Version -notmatch '^\d+\.\d+\.\d+$') {
        throw "Invalid release version: $Version. Use semantic version format such as 3.2.0."
    }

    $variants = if ($DesktopRuntime -eq 'All') { @('cpu', 'cuda') } else { @($DesktopRuntime.ToLowerInvariant()) }
    $targets = if ($DesktopTarget -eq 'All') { @('Portable', 'Msi') } else { @($DesktopTarget) }
    $selections = @(Get-DesktopArtifactDefinitions -ReleaseVersion $Version | Where-Object { $_.Variant -in $variants -and $_.Target -in $targets })
    if ($selections.Count -eq 0) { throw "No desktop release artifacts resolved for version $Version" }
    Invoke-RemoveDesktopArtifacts -Selections $selections -ReleaseVersion $Version
}

function Read-InstallationType {
    Clear-LauncherProgress
    Write-Host '  [1] Development - include test, Studio, and desktop build dependencies'
    Write-Host '  [2] Standard    - install XREPORT Inference runtime dependencies only'
    $selection = (Read-Host '  Select installation profile [1-2]').Trim()
    switch ($selection) {
        '1' { Clear-LauncherProgress; return 'Development' }
        '2' { Clear-LauncherProgress; return 'Standard' }
        default { throw 'Invalid installation profile. Enter 1 for Development or 2 for Standard.' }
    }
}

function Invoke-InitializeDatabase {
    Ensure-PortableRuntimes
    Initialize-Environment
    if (-not (Test-Path -LiteralPath $InitDatabaseScript)) { throw "Missing database script: $InitDatabaseScript" }
    $appProfile = if ($App -eq 'Studio') { 'studio' } else { 'xreport' }
    $previousPythonPath = $env:PYTHONPATH
    $previousApp = [Environment]::GetEnvironmentVariable('XREPORT_APP', 'Process')
    $env:PYTHONPATH = Join-Path $RepoRoot 'app'
    $env:XREPORT_APP = $appProfile
    try {
        Invoke-Checked -FilePath $UvExe -ArgumentList @(
            'run', '--project', 'app/server', '--python', $PythonExe, 'python',
            'app/scripts/initialize_database.py', '--app', $appProfile
        ) -WorkingDirectory $RepoRoot
    } finally {
        if ($null -eq $previousPythonPath) {
            Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONPATH = $previousPythonPath
        }
        if ($null -eq $previousApp) { Remove-Item Env:XREPORT_APP -ErrorAction SilentlyContinue }
        else { $env:XREPORT_APP = $previousApp }
    }
    Write-Ok "Database initialization completed for $(Get-AppLabel)"
}

function Invoke-TestSuite {
    if (-not (Test-Path -LiteralPath $TestsBat)) { throw "Missing test script: $TestsBat" }
    Write-Step "Executing test suite: $TestsBat"
    & $TestsBat
    $testExitCode = $LASTEXITCODE
    if ($testExitCode -ne 0) { throw "Test suite failed with exit code $testExitCode." }
    Write-Ok 'Test suite completed successfully'
}

function Assert-ConfiguredResourceRoot {
    param([Parameter(Mandatory = $true)][string]$Path)
    $fullPath = [IO.Path]::GetFullPath($Path)
    $filesystemRoot = [IO.Path]::GetPathRoot($fullPath)
    $repositoryRoot = [IO.Path]::GetFullPath($RepoRoot).TrimEnd('\', '/')
    $normalized = $fullPath.TrimEnd('\', '/')
    if ([string]::IsNullOrWhiteSpace($filesystemRoot) -or $normalized.Equals($filesystemRoot.TrimEnd('\', '/'), [StringComparison]::OrdinalIgnoreCase) -or
        $normalized.Equals($repositoryRoot, [StringComparison]::OrdinalIgnoreCase) -or
        $repositoryRoot.StartsWith($normalized + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
        $repositoryRoot.StartsWith($normalized + [IO.Path]::AltDirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to use unsafe configured resource root '$fullPath'."
    }
    return $normalized
}

function Get-ConfiguredResourceRoot {
    $processResourceOverride = [string]$env:XREPORT_RESOURCES_DIR
    $settings = Import-XReportEnvironment
    $configuredRoot = if (-not [string]::IsNullOrWhiteSpace($processResourceOverride)) {
        $processResourceOverride
    } elseif ($settings.ContainsKey('XREPORT_RESOURCES_DIR')) {
        [string]$settings['XREPORT_RESOURCES_DIR']
    } else {
        $null
    }
    if ([string]::IsNullOrWhiteSpace($configuredRoot)) {
        $pointerPath = Join-Path $RepoRoot 'settings\storage-location.json'
        if (Test-Path -LiteralPath $pointerPath -PathType Leaf) {
            try {
                $pointer = Get-Content -LiteralPath $pointerPath -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
                if ($pointer -and $pointer.storage_root -is [string] -and -not [string]::IsNullOrWhiteSpace($pointer.storage_root)) {
                    $configuredRoot = [string]$pointer.storage_root
                }
            } catch { Write-Warn "Could not read storage-location pointer '$pointerPath': $($_.Exception.Message)" }
        }
    }
    if ([string]::IsNullOrWhiteSpace($configuredRoot)) {
        $configuredRoot = 'data'
    }
    $expandedRoot = [Environment]::ExpandEnvironmentVariables($configuredRoot.Trim())
    if (-not [IO.Path]::IsPathRooted($expandedRoot)) {
        $expandedRoot = Join-Path $RepoRoot $expandedRoot
    }
    return Assert-ConfiguredResourceRoot -Path $expandedRoot
}

function Get-LocalAppDataRoot {
    if ([string]::IsNullOrWhiteSpace([string]$env:LOCALAPPDATA)) { return $null }
    return [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'XREPORT\data'))
}

function Resolve-StoragePointerRoot {
    param([Parameter(Mandatory = $true)][string]$BootstrapRoot)
    $pointerPath = Join-Path $BootstrapRoot 'storage-location.json'
    if (-not (Test-Path -LiteralPath $pointerPath -PathType Leaf)) { return $null }
    try {
        $value = Resolve-XReportStoragePointer -BootstrapRoot $BootstrapRoot
        if (-not $value) { return $null }
        return Assert-ConfiguredResourceRoot -Path $value
    } catch {
        Write-Warn "Could not read storage-location pointer '$pointerPath': $($_.Exception.Message)"
        return $null
    }
}

function Get-ConfiguredResourceRoots {
    $roots = [Collections.Generic.List[string]]::new()
    [void]$roots.Add((Get-ConfiguredResourceRoot))
    $localDataRoot = Get-LocalAppDataRoot
    if ($localDataRoot) {
        $packagedRoot = Resolve-StoragePointerRoot -BootstrapRoot $localDataRoot
        if (-not $packagedRoot) { $packagedRoot = $localDataRoot }
        [void]$roots.Add($packagedRoot)
    }
    return @($roots | Select-Object -Unique)
}

function Get-CleanupAllowedRoots {
    $roots = [Collections.Generic.List[string]]::new()
    [void]$roots.Add($RepoRoot)
    $localDataRoot = Get-LocalAppDataRoot
    if ($localDataRoot) { [void]$roots.Add($localDataRoot) }
    foreach ($resourceRoot in @(Get-ConfiguredResourceRoots)) { [void]$roots.Add($resourceRoot) }
    return @($roots | Select-Object -Unique)
}

function Get-XReportUserDataTargets {
    param([switch]$CheckpointsOnly)
    return @(Get-XReportApplicationDataTargets -ResourceRoots @(Get-ConfiguredResourceRoots) -App $App -CheckpointsOnly:$CheckpointsOnly)
}

function Get-AppLabel {
    if ($App -eq 'Studio') { return 'XREPORT Studio' }
    return 'XREPORT Inference'
}

function Select-LauncherApplication {
    if ($AppExplicit -or -not $script:LauncherInteractive) { return }
    $answer = ([string](Read-Host 'Which application? [1] XREPORT Inference  [2] XREPORT Studio')).Trim()
    $script:App = if ($answer -eq '2') { 'Studio' } else { 'Xreport' }
}

function Write-CleanupPlan {
    param([Parameter(Mandatory = $true)][pscustomobject]$Plan)
    $ready = @($Plan.Items | Where-Object Status -eq 'Ready')
    Write-Host "[PLAN] Validated cleanup targets ($($ready.Count)); contents are counted or removed after confirmation:" -ForegroundColor Cyan
    foreach ($item in $ready) { Write-Host "  [$($item.Label)] $($item.Path)" -ForegroundColor Gray }
    $missing = @($Plan.Items | Where-Object { $_.Status -eq 'Skipped' -and $_.Message -eq 'Target does not exist.' })
    if ($missing.Count -gt 0) { Write-Info "$($missing.Count) optional target(s) do not exist." }
    foreach ($item in $Plan.Items | Where-Object { $_.Status -ne 'Ready' -and -not ($_.Status -eq 'Skipped' -and $_.Message -eq 'Target does not exist.') }) {
        $color = if ($item.Status -eq 'Failed') { [ConsoleColor]::Red } else { [ConsoleColor]::Yellow }
        Write-Host "  [$($item.Status)] $($item.Path): $($item.Message)" -ForegroundColor $color
    }
    if ($Plan.Items.Count -eq 0) { Write-Info 'No matching cleanup targets were found.' }
}

function Write-CleanupResult {
    param([Parameter(Mandatory = $true)][pscustomobject]$Result)
    if ($Result.DryRun) {
        Write-Ok "Dry run: $($Result.PlannedCount) item(s) would be removed; $($Result.SkippedCount) skipped, $($Result.FailedCount) failed, $($Result.PreservedCount) preserved. No files were changed."
    } else {
        Write-Info "Cleanup result: $($Result.CleanedCount) cleaned, $($Result.SkippedCount) skipped, $($Result.FailedCount) failed, $($Result.PreservedCount) preserved."
    }
    foreach ($item in $Result.TargetResults | Where-Object { $_.PlannedCount -gt 0 -or $_.CleanedCount -gt 0 -or $_.SkippedCount -gt 0 -or $_.FailedCount -gt 0 -or $_.PreservedCount -gt 0 }) {
        $actionCount = if ($Result.DryRun) { $item.PlannedCount } else { $item.CleanedCount }
        $actionLabel = if ($Result.DryRun) { 'would remove' } else { 'removed' }
        Write-Host "  [$($item.Label)] $($item.Path): $actionCount $actionLabel, $($item.SkippedCount) skipped, $($item.FailedCount) failed, $($item.PreservedCount) preserved" -ForegroundColor Gray
    }
    foreach ($item in $Result.Errors) {
        Write-Host "  [Failed] $($item.Path): $($item.Message)" -ForegroundColor Red
    }
}

function Assert-XReportStoppedForCleanup {
    $processTable = Get-XReportProcessTable
    $processIds = @(Get-XReportApplicationProcessIds -ProcessTable $processTable -Scope All)
    if ($processIds.Count -gt 0) {
        throw "XREPORT process(es) are still running (PID $($processIds -join ', ')). Stop them with -Action KillProcesses, then retry cleanup. No cleanup was started."
    }
}

function Invoke-MaintenanceCleanup {
    param(
        [Parameter(Mandatory = $true)][object[]]$Targets,
        [Parameter(Mandatory = $true)][string]$Description,
        [string[]]$ExtraAllowedRoots = @()
    )
    $allowedRoots = @(Get-CleanupAllowedRoots) + @($ExtraAllowedRoots)
    $plan = New-XReportCleanupPlan -Targets $Targets -AllowedRoots $allowedRoots
    Write-CleanupPlan -Plan $plan
    if ($DryRun) {
        $dryRunResult = Invoke-XReportCleanupPlan -Plan $plan -DryRun -Verbose:($VerbosePreference -eq 'Continue')
        Write-CleanupResult -Result $dryRunResult
        return $dryRunResult
    }
    Assert-XReportStoppedForCleanup
    if (-not (Confirm-DestructiveAction $Description)) { return $null }
    $result = Invoke-XReportCleanupPlan -Plan $plan -Verbose:($VerbosePreference -eq 'Continue')
    Write-CleanupResult -Result $result
    if ($result.FailedCount -gt 0) { throw "Cleanup was incomplete: $($result.FailedCount) target(s) failed. Review the reported paths and retry." }
    return $result
}

function Remove-Checkpoints {
    Invoke-MaintenanceCleanup -Targets @(Get-XReportUserDataTargets -CheckpointsOnly) -Description "remove all saved checkpoints of $(Get-AppLabel)" | Out-Null
}

function Remove-AllData {
    $sharedNote = if ($App -eq 'Studio') { '' } else { ' (including the shared models folder that XREPORT Studio also uses)' }
    Invoke-MaintenanceCleanup -Targets @(Get-XReportUserDataTargets) -Description "remove all local user-generated data of $(Get-AppLabel)$sharedNote" | Out-Null
}

function Get-XReportLogTargets {
    param([switch]$AllApplications)
    $directories = [Collections.Generic.List[string]]::new()
    foreach ($resourceRoot in @(Get-ConfiguredResourceRoots)) {
        if ($AllApplications) {
            [void]$directories.Add((Join-Path $resourceRoot 'logs'))
            [void]$directories.Add((Join-Path $resourceRoot 'studio\logs'))
        } elseif ($App -eq 'Studio') {
            [void]$directories.Add((Join-Path $resourceRoot 'studio\logs'))
        } else {
            [void]$directories.Add((Join-Path $resourceRoot 'logs'))
        }
    }
    if (($AllApplications -or $App -ne 'Studio') -and (Get-LocalAppDataRoot)) {
        [void]$directories.Add((Join-Path (Get-LocalAppDataRoot) 'logs'))
    }
    $targets = [Collections.Generic.List[object]]::new()
    foreach ($directory in @($directories | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $directory -PathType Container)) { continue }
        try {
            foreach ($entry in Get-ChildItem -LiteralPath $directory -File -Force -ErrorAction Stop | Where-Object { $_.Name -match '(?i)\.log(?:\.\d+)?$' }) {
                [void]$targets.Add([pscustomobject]@{ Path = $entry.FullName; Label = 'Application log'; KeepRoot = $false; PreserveNames = @() })
            }
        } catch { [void]$targets.Add([pscustomobject]@{ Path = $directory; Label = 'Inaccessible application log directory'; KeepRoot = $true; PreserveNames = @(); PlanError = $_.Exception.Message }) }
    }
    return @($targets | Sort-Object Path -Unique)
}

function Remove-Logs {
    $targets = @(Get-XReportLogTargets)
    if ($targets.Count -eq 0) { Write-Info 'No application log files were found.'; return }
    Invoke-MaintenanceCleanup -Targets $targets -Description "remove application log files of $(Get-AppLabel)" | Out-Null
}

function Remove-LauncherPath {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$KeepRoot,
        [string[]]$PreserveNames = @('.gitkeep'),
        [switch]$Strict,
        [switch]$WhatIf,
        [string]$Activity = 'XREPORT: remove files'
    )

    $spec = [pscustomobject]@{ Path = $Path; Label = $Activity; KeepRoot = [bool]$KeepRoot; PreserveNames = @($PreserveNames) }
    $plan = New-XReportCleanupPlan -Targets @($spec) -AllowedRoots @(Get-CleanupAllowedRoots)
    $result = Invoke-XReportCleanupPlan -Plan $plan -DryRun:$WhatIf -Verbose:($VerbosePreference -eq 'Continue')
    $enumerationErrors = @($result.Errors | Where-Object { $_.Kind -eq 'Enumeration' } | ForEach-Object { "$($_.Path) ($($_.Message))" })
    $strictIssueCount = $result.FailedCount + $result.SkippedCount - $result.MissingTargetCount
    if ($Strict -and $strictIssueCount -gt 0) {
        throw "Removal of '$Path' was incomplete: $strictIssueCount path(s) failed or were protected."
    }
    return [pscustomobject]@{
        Target = [IO.Path]::GetFullPath($Path)
        Path = [IO.Path]::GetFullPath($Path)
        Planned = $result.PlannedCount
        PlannedCount = $result.PlannedCount
        Removed = $result.CleanedCount
        RemovedCount = $result.CleanedCount
        Preserved = $result.PreservedCount
        PreservedCount = $result.PreservedCount
        Skipped = $result.SkippedCount
        SkippedCount = $result.SkippedCount
        Failed = $result.FailedCount
        FailedCount = $result.FailedCount
        EnumerationErrors = $enumerationErrors
        EnumerationErrorCount = $enumerationErrors.Count
        WhatIf = [bool]$WhatIf
    }
}
function Clear-ApplicationCache {
    $resourceRoots = @(Get-ConfiguredResourceRoots)
    $targets = @(Get-XReportCacheTargets -RepoRoot $RepoRoot -LocalAppData $env:LOCALAPPDATA -ResourceRoots $resourceRoots)
    $appDataRoot = Get-LocalAppDataRoot
    if ($appDataRoot) {
        foreach ($stateName in @('desktop-ready.json', 'desktop-session.json')) {
            $targets += [pscustomobject]@{ Path = (Join-Path $appDataRoot "state\$stateName"); Label = 'Packaged transient desktop state'; KeepRoot = $false; PreserveNames = @() }
        }
    }
    Invoke-MaintenanceCleanup -Targets $targets -Description 'clear application caches and regenerable build output' | Out-Null
}

function Get-XReportMsiProducts {
    $uninstallRoots = @(
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall',
        'HKCU:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall'
    )
    $entries = [Collections.Generic.List[object]]::new()
    foreach ($uninstallRoot in $uninstallRoots) {
        if (-not (Test-Path -LiteralPath $uninstallRoot)) { continue }
        try { $registryKeys = @(Get-ChildItem -LiteralPath $uninstallRoot -ErrorAction Stop) } catch { Write-Warn "Could not inspect MSI uninstall registrations at '$uninstallRoot': $($_.Exception.Message)"; continue }
        foreach ($registryKey in $registryKeys) {
            try { $entry = Get-ItemProperty -LiteralPath $registryKey.PSPath -ErrorAction Stop } catch { Write-Warn "Could not inspect MSI registration '$($registryKey.PSChildName)': $($_.Exception.Message)"; continue }
            [void]$entries.Add($entry)
        }
    }
    return @(Select-XReportMsiProducts -RegistryEntries $entries.ToArray())
}

function Get-UninstallTargets {
    return @(Get-XReportUninstallTargets `
        -RepoRoot $RepoRoot `
        -LocalAppData $env:LOCALAPPDATA `
        -ResourceRoots @(Get-ConfiguredResourceRoots) `
        -AdditionalTargets @(Get-XReportLogTargets -AllApplications) `
        -PortableInstallPaths $PortableInstallPath)
}

function Uninstall-Application {
    $products = @(Get-XReportMsiProducts)
    $targets = @(Get-UninstallTargets)
    $extraAllowedRoots = @($PortableInstallPath | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } | ForEach-Object { [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($_)) } | Select-Object -Unique)
    $plan = New-XReportCleanupPlan -Targets $targets -AllowedRoots (@(Get-CleanupAllowedRoots) + $extraAllowedRoots)
    Write-CleanupPlan -Plan $plan
    Write-Host '[PLAN] Registered XREPORT MSI products:' -ForegroundColor Cyan
    if ($products.Count -eq 0) { Write-Info 'No matching XREPORT CPU/CUDA MSI registrations were found.' }
    foreach ($product in $products) {
        $location = if ($product.InstallLocation) { "; install location: $($product.InstallLocation)" } else { '' }
        Write-Host "  [$($product.DisplayName)] $($product.ProductCode)$location" -ForegroundColor Gray
    }
    if ($DryRun) {
        $result = Invoke-XReportCleanupPlan -Plan $plan -DryRun -Verbose:($VerbosePreference -eq 'Continue')
        Write-CleanupResult -Result $result
        Write-Ok 'Dry run: MSI products and listed files were left unchanged.'
        return
    }
    Assert-XReportStoppedForCleanup
    if (-not (Confirm-DestructiveAction 'uninstall registered XREPORT MSI products and remove launcher-managed runtimes, caches, logs, and build outputs')) { return }

    $msiFailures = [Collections.Generic.List[string]]::new()
    foreach ($product in $products) {
        $outcome = Invoke-XReportMsiUninstall -Product $product
        if (-not $outcome.Success) { [void]$msiFailures.Add("$($product.DisplayName) $($product.ProductCode) ($($outcome.Message))") }
        elseif ($outcome.RestartRequired) { Write-Warn "Uninstalled $($product.DisplayName); Windows reports that a restart is required." }
        else { Write-Ok "Uninstalled $($product.DisplayName)." }
    }
    $result = Invoke-XReportCleanupPlan -Plan $plan -Verbose:($VerbosePreference -eq 'Continue')
    Write-CleanupResult -Result $result
    foreach ($failure in $msiFailures) { Write-Fatal "MSI uninstall failed: $failure" }
    if ($result.FailedCount -gt 0 -or $msiFailures.Count -gt 0) {
        throw "Uninstall was incomplete: $($result.FailedCount) filesystem target(s) and $($msiFailures.Count) MSI product(s) failed. Persistent user data and shared settings were preserved."
    }
    Write-Ok 'XREPORT MSI registrations, launcher runtimes, generated build outputs, packaged caches, and application logs were removed. Persistent user data and shared settings were preserved.'
}
function Write-MenuRule {
    param([ConsoleColor]$Color = [ConsoleColor]::DarkCyan)
    Write-Host ('  ' + ('-' * 68)) -ForegroundColor $Color
}

function Write-MenuItem {
    param(
        [Parameter(Mandatory = $true)][pscustomobject]$Entry,
        [Parameter(Mandatory = $true)][int]$NumberWidth,
        [Parameter(Mandatory = $true)][int]$LabelWidth
    )

    $color = if ($Entry.Destructive) { [ConsoleColor]::Yellow } elseif ($Entry.Key -in @('Exit', 'Back')) { [ConsoleColor]::DarkGray } else { [ConsoleColor]::White }
    Write-Host ("  {0,$NumberWidth}. {1,-$LabelWidth}  {2}" -f $Entry.Number, $Entry.Label, $Entry.Description) -ForegroundColor $color
}

function Wait-ForMenu {
    Clear-LauncherProgress
    if (-not $script:LauncherInteractive) { return }
    Write-Host ''
    Write-Host '  Press any key to return to the menu...' -ForegroundColor DarkGray
    try { [void][Console]::ReadKey($true) } catch { }
}

function Get-LauncherMenuEntries {
    @(
        [pscustomobject]@{ Section = 'APPLICATION'; Key = 'KillProcesses'; Label = 'Kill app processes'; Description = 'Stop XREPORT Inference, Studio and desktop shells'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Key = 'Install'; Label = 'Install / update dependencies'; Description = 'Sync runtimes and packages'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Key = 'InstallStudio'; Label = 'Install / update Studio'; Description = 'Choose Standard CPU or CUDA dependencies'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Key = 'Rebuild'; Label = 'Rebuild frontend'; Description = 'Build client without launching services'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Key = 'Database'; Label = 'Initialize database'; Description = 'Prepare local data store'; Destructive = $false }
        [pscustomobject]@{ Section = 'SETUP & VALIDATION'; Key = 'Tests'; Label = 'Run test suite'; Description = 'Execute project checks'; Destructive = $false }
        [pscustomobject]@{ Section = 'SOURCE CONTROL'; Key = 'Update'; Label = 'Update application'; Description = 'Pull origin/main (clean main branch required)'; Destructive = $false }
        [pscustomobject]@{ Section = 'BUILD & DISTRIBUTION'; Key = 'CreateRelease'; Label = 'Create release artifacts'; Description = 'Build selected desktop packages'; Destructive = $false }
        [pscustomobject]@{ Section = 'BUILD & DISTRIBUTION'; Key = 'RemoveRelease'; Label = 'Remove release artifacts'; Description = 'Remove selected packages or all releases and build state'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Key = 'Logs'; Label = 'Remove logs'; Description = 'Delete logs of one application'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Key = 'Cache'; Label = 'Clear cache'; Description = 'Remove temporary caches'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Key = 'Checkpoints'; Label = 'Remove checkpoints'; Description = 'Delete saved checkpoints of one application'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Key = 'AllData'; Label = 'Remove all data'; Description = 'Delete local database and data of one application'; Destructive = $true }
        [pscustomobject]@{ Section = 'DATA & MAINTENANCE'; Key = 'Uninstall'; Label = 'Uninstall application'; Description = 'Remove generated files'; Destructive = $true }
        [pscustomobject]@{ Section = 'EXIT'; Key = 'Exit'; Label = 'Exit'; Description = 'Close launcher'; Destructive = $false }
    )
}

function Show-Menu {
    Clear-LauncherProgress
    if ($script:LauncherInteractive) { try { Clear-Host } catch { } }
    $entries = @(Get-LauncherMenuEntries)
    for ($index = 0; $index -lt $entries.Count; $index++) {
        $entries[$index] = [pscustomobject]@{
            Number = $index + 1
            Section = $entries[$index].Section
            Key = $entries[$index].Key
            Label = $entries[$index].Label
            Description = $entries[$index].Description
            Destructive = $entries[$index].Destructive
        }
    }
    $numberWidth = ([string]$entries.Count).Length
    $labelWidth = ($entries | ForEach-Object { $_.Label.Length } | Measure-Object -Maximum).Maximum
    Write-Host ''
    Write-Host '  XREPORT' -ForegroundColor Cyan -NoNewline
    Write-Host '  /  RADIOLOGICAL REPORTS' -ForegroundColor White
    Write-Host '  Local workspace console' -ForegroundColor DarkGray
    Write-MenuRule
    $lastSection = $null
    foreach ($entry in $entries) {
        if ($entry.Section -ne $lastSection) {
            if ($null -ne $lastSection) { Write-Host '' }
            Write-Host ("  {0}" -f $entry.Section) -ForegroundColor DarkCyan
            $lastSection = $entry.Section
        }
        Write-MenuItem -Entry $entry -NumberWidth $numberWidth -LabelWidth $labelWidth
    }
    Write-MenuRule -Color DarkGray
    Write-Host ''
    return $entries
}

if ($Launch -and $Action) {
    throw 'Use either -Launch or -Action, not both.'
}
if ($RebuildFrontend -and -not $Launch -and $Action -notin @('Launch', 'LaunchStudio')) {
    throw 'Use -RebuildFrontend together with -Launch.'
}
if ($AllDesktopReleases -and $Action -ne 'RemoveDesktopRelease') {
    throw '-AllDesktopReleases requires -Action RemoveDesktopRelease.'
}

if ($Launch) {
    Invoke-TrackedLauncherAction -Name 'launch application' -Operation { Invoke-Launch -Application $App }
    exit 0
}

if ($Action) {
    Invoke-TrackedLauncherAction -Name "action $Action" -Operation {
        switch ($Action) {
            'Launch' { Invoke-Launch -Application $App }
            'LaunchStudio' { Invoke-Launch -Application Studio }
            'LaunchDesktopDev' { Invoke-LaunchDesktopDev }
            'BuildDesktopRelease' { Invoke-BuildDesktopRelease }
            'RemoveDesktopRelease' { Invoke-RemoveDesktopRelease }
            'Install' { Invoke-InstallOrUpdate }
            'InstallStudio' { Invoke-InstallStudio }
            'RebuildFrontend' { Invoke-RebuildFrontend }
            'InitializeDatabase' { Invoke-InitializeDatabase }
            'Test' { Invoke-TestSuite }
            'RemoveLogs' { Remove-Logs }
            'ClearCache' { Clear-ApplicationCache }
            'RemoveCheckpoints' { Remove-Checkpoints }
            'RemoveAllData' { Remove-AllData }
            'Uninstall' { Uninstall-Application }
            'KillProcesses' { if ($AppExplicit) { Stop-XReportProcesses -Scope $App } else { Stop-XReportProcesses } }
            'Update' { Invoke-Update }
        }
    }
    exit 0
}

while ($true) {
    $entries = @(Show-Menu)
    $maxOption = $entries.Count
    if (-not $script:LauncherInteractive) { break }
    Clear-LauncherProgress
    $selection = ([string](Read-Host "  Select an option (1-$maxOption)")).Trim()
    $selectedNumber = 0
    if (-not [int]::TryParse($selection, [ref]$selectedNumber) -or $selectedNumber -lt 1 -or $selectedNumber -gt $maxOption) {
        Write-Warn "Invalid option. Select a number from 1 through $maxOption."
        Wait-ForMenu
        continue
    }
    $entry = $entries[$selectedNumber - 1]
    if ($entry.Key -eq 'Exit') {
        Clear-LauncherProgress
        break
    }

    try {
        Invoke-TrackedLauncherAction -Name "menu option $($entry.Number): $($entry.Label)" -Operation {
            switch ($entry.Key) {
                'KillProcesses' { Stop-XReportProcesses }
                'Install' { Invoke-InstallOrUpdate }
                'InstallStudio' { Invoke-InstallStudio }
                'Rebuild' { Invoke-RebuildFrontend }
                'Database' { Select-LauncherApplication; Invoke-InitializeDatabase }
                'Tests' { Invoke-TestSuite }
                'Update' { Invoke-Update }
                'CreateRelease' { Invoke-CreateDesktopArtifactsMenu }
                'RemoveRelease' { Invoke-RemoveDesktopArtifactsMenu }
                'Logs' { Select-LauncherApplication; Remove-Logs }
                'Cache' { Clear-ApplicationCache }
                'Checkpoints' { Select-LauncherApplication; Remove-Checkpoints }
                'AllData' { Select-LauncherApplication; Remove-AllData }
                'Uninstall' { Uninstall-Application }
            }
        }
    } catch {
        Write-Fatal $_.Exception.Message
        Clear-LauncherProgress
    }
    if (-not $script:LauncherInteractive) { exit 0 }
    Wait-ForMenu
}
