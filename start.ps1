<#
.SYNOPSIS
    PhysicsResearch AI -- One-click setup and launch script.

.DESCRIPTION
    Checks and installs all dependencies (Python, Node, Ollama models, PostgreSQL DB,
    Python packages, npm packages), then starts the FastAPI backend on port 8000 and
    the Vite frontend on port 3000.

.PARAMETER PgPassword
    PostgreSQL 'postgres' superuser password. Auto-detected from common defaults if omitted.

.PARAMETER Stop
    Stop running backend and frontend processes and exit.

.EXAMPLE
    .\start.ps1
    .\start.ps1 -PgPassword mypassword
    .\start.ps1 -Stop
#>
param(
    [string]$PgPassword = "",
    [switch]$Stop
)

Set-StrictMode -Off
$ErrorActionPreference = "Continue"

$Root     = $PSScriptRoot
$Backend  = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"
$Venv     = Join-Path $Backend ".venv"
$Python   = Join-Path $Venv "Scripts\python.exe"
$Pip      = Join-Path $Venv "Scripts\pip.exe"
$BLog     = Join-Path $Backend "server.log"
$BErr     = Join-Path $Backend "server.err"
$FLog     = Join-Path $Frontend "frontend.log"
$FErr     = Join-Path $Frontend "frontend.err"

# ---- Helpers ----------------------------------------------------------------
function Step { param($msg) Write-Host "`n[>>] $msg" -ForegroundColor Cyan }
function OK   { param($msg) Write-Host "     OK  $msg" -ForegroundColor Green }
function Warn { param($msg) Write-Host "     !!  $msg" -ForegroundColor Yellow }
function Fail { param($msg) Write-Host "     XX  $msg" -ForegroundColor Red; exit 1 }

function Refresh-Path {
    $env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("PATH","User")
}

function Kill-Port {
    param([int]$Port)
    $found = netstat -ano 2>$null | Select-String (":$Port\s")
    foreach ($line in $found) {
        $pid_ = ($line.Line.Trim() -split "\s+")[-1]
        if ($pid_ -match "^\d+$") {
            Stop-Process -Id $pid_ -Force -ErrorAction SilentlyContinue
        }
    }
}

function Wait-Http {
    param([string]$Url, [int]$Seconds = 30)
    for ($i = 0; $i -lt $Seconds; $i++) {
        Start-Sleep 1
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction SilentlyContinue
            if ($r.StatusCode -eq 200) { return $true }
        } catch {}
    }
    return $false
}

# ---- Stop mode --------------------------------------------------------------
if ($Stop) {
    Write-Host "Stopping PhysicsResearch AI..." -ForegroundColor Yellow
    Kill-Port 8000
    Kill-Port 3000
    Write-Host "Stopped." -ForegroundColor Green
    exit 0
}

# ---- Banner -----------------------------------------------------------------
Write-Host ""
Write-Host "  PhysicsResearch AI -- Setup and Launch" -ForegroundColor Cyan
Write-Host "  =======================================" -ForegroundColor Cyan
Write-Host ""

Refresh-Path

# =============================================================================
# 1. PYTHON
# =============================================================================
Step "Python 3.12+"
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    Warn "Python not found -- installing via winget..."
    winget install Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    Refresh-Path
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        Fail "Python install failed. Install Python 3.12 from https://python.org and re-run."
    }
}
$pyVer = python --version 2>&1
if ($pyVer -notmatch "Python 3") { Fail "Python 3.10+ required. Found: $pyVer" }
OK $pyVer

# =============================================================================
# 2. NODE.JS
# =============================================================================
Step "Node.js"
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Warn "Node.js not found -- installing via winget..."
    winget install OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements
    Refresh-Path
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        Fail "Node.js install failed. Install from https://nodejs.org and re-run."
    }
}
$nodeDir = Split-Path (Get-Command node).Source
$npmCmd  = Join-Path $nodeDir "npm.cmd"
OK "Node $(node --version)  /  npm $(& $npmCmd --version 2>$null)"

# =============================================================================
# 3. OLLAMA + MODELS
# =============================================================================
Step "Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Fail "Ollama not found. Install from https://ollama.ai, then re-run."
}
OK "$(ollama --version 2>&1)"

$pulledModels = (ollama list 2>&1) -join " "
foreach ($model in @("qwen2.5:latest", "bge-m3")) {
    $modelBase = $model.Split(":")[0]
    if ($pulledModels -notmatch [regex]::Escape($modelBase)) {
        Warn "Pulling $model (may take several minutes)..."
        ollama pull $model
        if ($LASTEXITCODE -ne 0) { Warn "Failed to pull $model -- AI features may be degraded." }
        else                     { OK "Pulled $model" }
    } else {
        OK "Model ready: $model"
    }
}

# =============================================================================
# 4. POSTGRESQL
# =============================================================================
Step "PostgreSQL"

$pgRunning = (tasklist /FI "IMAGENAME eq postgres.exe" 2>$null) -match "postgres\.exe"
if (-not $pgRunning) {
    Warn "PostgreSQL not running -- attempting to start service..."
    $svc = Get-Service -ErrorAction SilentlyContinue |
           Where-Object { $_.Name -match "^postgresql" } |
           Select-Object -First 1
    if ($svc) {
        Start-Service $svc.Name -ErrorAction SilentlyContinue
        Start-Sleep 3
        $pgRunning = (tasklist /FI "IMAGENAME eq postgres.exe" 2>$null) -match "postgres\.exe"
    }
    if (-not $pgRunning) {
        Fail "PostgreSQL is not running. Install from https://www.postgresql.org/download/windows/ and re-run."
    }
}
OK "PostgreSQL is running"

# Locate psql.exe
$psql = $null
foreach ($ver in @(18, 17, 16, 15, 14)) {
    $c = "C:\Program Files\PostgreSQL\$ver\bin\psql.exe"
    if (Test-Path $c) { $psql = $c; break }
}
if (-not $psql) { Fail "psql.exe not found. Ensure PostgreSQL is installed in Program Files." }
OK "psql: $psql"

# Auto-detect postgres superuser password
$pgAuthOK  = $false
$tryPwds   = if ($PgPassword) { @($PgPassword) } else { @("user","postgres","password","admin","") }
foreach ($p in $tryPwds) {
    $env:PGPASSWORD = $p
    $result = & $psql -U postgres -t -c "SELECT 1" 2>&1
    $env:PGPASSWORD = ""
    if ($result -match "1") { $PgPassword = $p; $pgAuthOK = $true; break }
}
if (-not $pgAuthOK) {
    $secPwd = Read-Host "Enter the PostgreSQL 'postgres' superuser password" -AsSecureString
    $PgPassword = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto(
        [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secPwd))
    $env:PGPASSWORD = $PgPassword
    $result = & $psql -U postgres -t -c "SELECT 1" 2>&1
    $env:PGPASSWORD = ""
    if ($result -notmatch "1") { Fail "Cannot connect to PostgreSQL -- wrong password?" }
}
OK "Connected to PostgreSQL (password detected)"

# Create user + database if needed
$env:PGPASSWORD = $PgPassword
$userExists = (& $psql -U postgres -t -c "SELECT 1 FROM pg_roles WHERE rolname='research'" 2>$null) -match "1"
if (-not $userExists) {
    Warn "Creating user 'research'..."
    & $psql -U postgres -c "CREATE USER research WITH PASSWORD 'research123';" 2>$null | Out-Null
    OK "User 'research' created"
} else {
    OK "User 'research' exists"
}

$dbExists = (& $psql -U postgres -t -c "SELECT 1 FROM pg_database WHERE datname='researchdb'" 2>$null) -match "1"
if (-not $dbExists) {
    Warn "Creating database 'researchdb'..."
    & $psql -U postgres -c "CREATE DATABASE researchdb OWNER research;" 2>$null | Out-Null
    & $psql -U postgres -c "GRANT ALL PRIVILEGES ON DATABASE researchdb TO research;" 2>$null | Out-Null
    OK "Database 'researchdb' created"
} else {
    OK "Database 'researchdb' exists"
}
$env:PGPASSWORD = ""

# =============================================================================
# 5. PYTHON VENV + PACKAGES
# =============================================================================
Step "Python virtual environment"
if (-not (Test-Path $Python)) {
    Warn "Creating venv..."
    python -m venv $Venv
    if (-not (Test-Path $Python)) { Fail "Failed to create venv." }
}
OK "venv: $Venv"

# Check if core packages are already installed
$fastApiCheck = & $Python -c "import fastapi" 2>&1
$packagesOK   = ($fastApiCheck -notmatch "ModuleNotFoundError")

if (-not $packagesOK) {
    Step "Installing Python packages (first run -- takes 2-5 min)..."

    & $Python -m pip install --upgrade pip --quiet

    $packages = @(
        "fastapi==0.115.0",
        "uvicorn[standard]==0.30.6",
        "websockets==13.0",
        "python-multipart==0.0.12",
        "pydantic==2.9.0",
        "pydantic-settings==2.5.2",
        "sqlalchemy==2.0.35",
        "asyncpg==0.29.0",
        "neo4j==5.25.0",
        "httpx==0.27.2",
        "aiohttp==3.10.9",
        "aiofiles==24.1.0",
        "python-dotenv==1.0.1",
        "loguru==0.7.2",
        "tenacity==9.0.0",
        "arxiv==2.1.3",
        "pymupdf==1.24.11",
        "pytesseract==0.3.13",
        "Pillow",
        "pandas>=2.0,<3.0",
        "numpy",
        "scipy",
        "alembic==1.13.3",
        "rich==13.9.2"
    )
    & $Pip install @packages
    if ($LASTEXITCODE -ne 0) { Fail "Package install failed. Check errors above." }

    # chromadb: 0.6+ ships pre-built Windows wheels; 0.5.x needs MSVC build tools
    Write-Host "     Installing chromadb..." -ForegroundColor Gray
    & $Pip install "chromadb>=0.6.0" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Warn "chromadb install failed -- vector search disabled."
        Warn "To fix: winget install Microsoft.VisualStudio.2022.BuildTools, then re-run."
    } else {
        OK "chromadb installed"
    }
    OK "Python packages installed"
} else {
    OK "Python packages already installed"
}

# Ensure uploads directory exists
New-Item -ItemType Directory -Force -Path (Join-Path $Backend "uploads") | Out-Null

# =============================================================================
# 6. FRONTEND NPM PACKAGES
# =============================================================================
Step "Frontend npm packages"
$nodeModules = Join-Path $Frontend "node_modules"
if (-not (Test-Path $nodeModules)) {
    Warn "Running npm install (first run)..."
    Push-Location $Frontend
    & $npmCmd install
    Pop-Location
    if ($LASTEXITCODE -ne 0) { Fail "npm install failed." }
    OK "npm packages installed"
} else {
    OK "node_modules present"
}

# =============================================================================
# 7. START BACKEND
# =============================================================================
Step "Starting backend (port 8000)..."
Kill-Port 8000
Start-Sleep 1

$backendProc = Start-Process `
    -FilePath $Python `
    -ArgumentList @("-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000") `
    -WorkingDirectory $Backend `
    -NoNewWindow `
    -RedirectStandardOutput $BLog `
    -RedirectStandardError  $BErr `
    -PassThru

if (-not $backendProc) { Fail "Failed to start backend process." }

Write-Host "     Waiting for backend to be ready..." -ForegroundColor Gray
$backendReady = Wait-Http "http://localhost:8000/health" 30
if ($backendReady) {
    OK "Backend running at http://localhost:8000  (PID $($backendProc.Id))"
} else {
    Warn "Backend did not start in 30s -- last errors:"
    Get-Content $BErr -Tail 15 -ErrorAction SilentlyContinue |
        ForEach-Object { Write-Host "     $_" -ForegroundColor Red }
    Fail "Backend startup failed. Fix errors above and re-run."
}

# =============================================================================
# 8. START FRONTEND
# =============================================================================
Step "Starting frontend (port 3000)..."
Kill-Port 3000
Start-Sleep 1

$nodeExe = (Get-Command node).Source
$npmCli  = Join-Path $nodeDir "node_modules\npm\bin\npm-cli.js"

$frontendProc = Start-Process `
    -FilePath $nodeExe `
    -ArgumentList @($npmCli, "run", "dev") `
    -WorkingDirectory $Frontend `
    -NoNewWindow `
    -RedirectStandardOutput $FLog `
    -RedirectStandardError  $FErr `
    -PassThru

if (-not $frontendProc) { Fail "Failed to start frontend process." }

Write-Host "     Waiting for frontend to be ready..." -ForegroundColor Gray
$frontendReady = Wait-Http "http://localhost:3000" 20
if ($frontendReady) {
    OK "Frontend running at http://localhost:3000  (PID $($frontendProc.Id))"
} else {
    Warn "Frontend did not respond in 20s (may still be bundling)."
    Get-Content $FErr -Tail 5 -ErrorAction SilentlyContinue |
        ForEach-Object { Write-Host "     $_" -ForegroundColor Yellow }
}

# =============================================================================
# 9. DONE
# =============================================================================
Write-Host ""
Write-Host "  ================================================" -ForegroundColor Green
Write-Host "   PhysicsResearch AI is running!" -ForegroundColor Green
Write-Host "  ================================================" -ForegroundColor Green
Write-Host "   Frontend : http://localhost:3000"
Write-Host "   Backend  : http://localhost:8000"
Write-Host "   API Docs : http://localhost:8000/docs"
Write-Host ""
Write-Host "   Backend log : $BErr"
Write-Host "   Frontend log: $FLog"
Write-Host ""
Write-Host "   To stop : .\start.ps1 -Stop" -ForegroundColor DarkGray
Write-Host "  ================================================" -ForegroundColor Green
Write-Host ""

Start-Process "http://localhost:3000"

# Keep alive -- Ctrl+C shuts down both servers cleanly
try {
    while ($true) {
        if ($backendProc.HasExited) {
            Warn "Backend process exited unexpectedly -- last errors:"
            Get-Content $BErr -Tail 10 | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
            break
        }
        if ($frontendProc.HasExited) {
            Warn "Frontend process exited unexpectedly."
            Get-Content $FErr -Tail 5 | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
            break
        }
        Start-Sleep 5
    }
} finally {
    Write-Host "`nShutting down..." -ForegroundColor Yellow
    $backendProc  | Stop-Process -Force -ErrorAction SilentlyContinue
    $frontendProc | Stop-Process -Force -ErrorAction SilentlyContinue
    Kill-Port 8000
    Kill-Port 3000
    Write-Host "Done." -ForegroundColor Green
}
