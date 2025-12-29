# Build all documentation artifacts and Docusaurus site
# Usage: .\scripts\build-docs.ps1

$ErrorActionPreference = "Stop"

Write-Host "Building documentation..." -ForegroundColor Green

# Create output directories
$null = New-Item -ItemType Directory -Force -Path "docs\_generated\typedoc"
$null = New-Item -ItemType Directory -Force -Path "docs\_generated"
$null = New-Item -ItemType Directory -Force -Path "docs\static\backend"

# 1. Generate TypeDoc (requires backend to be running or use pre-generated)
Write-Host "Generating TypeDoc..." -ForegroundColor Yellow
Set-Location frontend
try {
    npm run docs:typedoc
} catch {
    Write-Host "TypeDoc generation skipped (backend may not be running)" -ForegroundColor Yellow
}
Set-Location ..

# 2. Build Ladle
Write-Host "Building Ladle..." -ForegroundColor Yellow
Set-Location frontend
try {
    npm run ladle:build
    # Copy Ladle build to Docusaurus static
    if (Test-Path "build\ladle") {
        $null = New-Item -ItemType Directory -Force -Path "..\docs\static\ladle"
        Copy-Item -Path "build\ladle\*" -Destination "..\docs\static\ladle\" -Recurse -Force
        Write-Host "Ladle copied to docs\static\ladle\" -ForegroundColor Green
    }
} catch {
    Write-Host "Ladle build skipped" -ForegroundColor Yellow
}
Set-Location ..

# 3. Generate Redoc (requires backend to be running)
Write-Host "Generating Redoc..." -ForegroundColor Yellow
try {
    & .\scripts\generate-redoc.ps1 -OpenApiUrl "http://localhost:8000/openapi.json" -OutputPath "docs\_generated\redoc.html"
} catch {
    Write-Host "Redoc generation skipped (backend may not be running)" -ForegroundColor Yellow
}

# 4. Copy Redoc to Docusaurus static
if (Test-Path "docs\_generated\redoc.html") {
    Copy-Item "docs\_generated\redoc.html" "docs\static\backend\api.html" -Force
    Write-Host "Redoc copied to docs\static\backend\api.html" -ForegroundColor Green
}

# 5. Copy Sphinx documentation (if built)
Write-Host "Copying Sphinx documentation..." -ForegroundColor Yellow
if (Test-Path "backend\docs\build\html") {
    $null = New-Item -ItemType Directory -Force -Path "docs\static\backend\sphinx"
    Copy-Item -Path "backend\docs\build\html\*" -Destination "docs\static\backend\sphinx\" -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "Sphinx documentation copied to docs\static\backend\sphinx\" -ForegroundColor Green
} else {
    Write-Host "Sphinx documentation not found (run 'cd backend && uv run sphinx-build docs/source docs/build/html' to generate)" -ForegroundColor Yellow
}

# 6. Generate ER diagram (optional, requires database)
Write-Host "Generating ER diagram..." -ForegroundColor Yellow
try {
    & .\scripts\generate-er-diagram.ps1 -ConnectionString "postgresql://gis:gis@localhost:5432/gis" -OutputPath "docs\_generated\er_diagram.png"
} catch {
    Write-Host "ER diagram generation skipped (database may not be accessible)" -ForegroundColor Yellow
}

# 7. Copy TypeDoc to Docusaurus docs
Write-Host "Copying TypeDoc documentation..." -ForegroundColor Yellow
if (Test-Path "docs\_generated\typedoc") {
    $null = New-Item -ItemType Directory -Force -Path "docs\docs\frontend"
    # Copy TypeDoc markdown files
    Get-ChildItem -Path "docs\_generated\typedoc" -Filter "*.md" -Recurse | ForEach-Object {
        $relativePath = $_.FullName.Replace((Resolve-Path "docs\_generated\typedoc").Path + "\", "")
        $destPath = Join-Path "docs\docs\frontend" $relativePath
        $destDir = Split-Path $destPath -Parent
        $null = New-Item -ItemType Directory -Force -Path $destDir
        Copy-Item $_.FullName $destPath -Force
    }
    Write-Host "TypeDoc copied to docs\docs\frontend\" -ForegroundColor Green
}

# 8. Copy database docs
Write-Host "Copying database documentation..." -ForegroundColor Yellow
if (Test-Path "docs\database") {
    Copy-Item -Path "docs\database\*" -Destination "docs\docs\database\" -Recurse -Force -ErrorAction SilentlyContinue
}

# 9. Copy infrastructure docs
Write-Host "Copying infrastructure documentation..." -ForegroundColor Yellow
if (Test-Path "infra\docs") {
    $null = New-Item -ItemType Directory -Force -Path "docs\docs\infrastructure"
    Copy-Item -Path "infra\docs\*" -Destination "docs\docs\infrastructure\" -Recurse -Force -ErrorAction SilentlyContinue
}
if (Test-Path "infra\playbooks") {
    Copy-Item -Path "infra\playbooks" -Destination "docs\docs\infrastructure\" -Recurse -Force -ErrorAction SilentlyContinue
}

# 10. Build Docusaurus
Write-Host "Building Docusaurus site..." -ForegroundColor Yellow
Set-Location docs
npm install
npm run build
Set-Location ..

Write-Host "Documentation build complete!" -ForegroundColor Green
Write-Host "Output: docs\build\" -ForegroundColor Green

