# Start all services for local development and testing
# This script starts PostGIS, Tegola, backend, and frontend services

$ErrorActionPreference = "Stop"

# Colors for output
function Write-Info {
    Write-Host "[INFO] $args" -ForegroundColor Green
}

function Write-Warn {
    Write-Host "[WARN] $args" -ForegroundColor Yellow
}

function Write-Error {
    Write-Host "[ERROR] $args" -ForegroundColor Red
}

# Check if .env file exists
if (-not (Test-Path .env)) {
    Write-Warn ".env file not found. Creating from .env.example..."
    if (Test-Path .env.example) {
        Copy-Item .env.example .env
        Write-Info ".env file created. Please update it with your configuration."
    } else {
        Write-Error ".env.example not found. Please create .env manually."
        exit 1
    }
}

# Check if docker-compose is available
$dockerComposeAvailable = $false
if (Get-Command docker -ErrorAction SilentlyContinue) {
    try {
        docker compose version | Out-Null
        $dockerComposeAvailable = $true
        $COMPOSE_CMD = "docker compose"
    } catch {
        try {
            docker-compose version | Out-Null
            $dockerComposeAvailable = $true
            $COMPOSE_CMD = "docker-compose"
        } catch {
            $dockerComposeAvailable = $false
        }
    }
}

if (-not $dockerComposeAvailable) {
    Write-Error "Docker Compose is not installed. Please install Docker first."
    exit 1
}

Write-Info "Starting Map Viewer services..."
Write-Info "Using: $COMPOSE_CMD"

# Navigate to infra directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$infraDir = Join-Path $scriptDir "..\infra"
Set-Location $infraDir

# Start services
Write-Info "Starting PostGIS, Tegola, Backend, and Frontend..."
& docker compose -f docker-compose.dev.yml up -d

# Wait for services to be healthy
Write-Info "Waiting for services to be ready..."
Start-Sleep -Seconds 5

# Check service health
Write-Info "Checking service health..."

# Check PostGIS
try {
    & docker compose exec -T postgres pg_isready -U gis | Out-Null
    Write-Info "✓ PostGIS is ready"
} catch {
    Write-Warn "PostGIS is not ready yet"
}

# Check Backend
$maxAttempts = 30
$attempt = 0
$backendReady = $false
while ($attempt -lt $maxAttempts) {
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        Write-Info "✓ Backend is ready"
        $backendReady = $true
        break
    } catch {
        $attempt++
        Start-Sleep -Seconds 2
    }
}

if (-not $backendReady) {
    Write-Warn "Backend health check timed out"
}

# Check Frontend
try {
    $response = Invoke-WebRequest -Uri "http://localhost:5173" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
    Write-Info "✓ Frontend is ready"
} catch {
    Write-Warn "Frontend is not ready yet"
}

# Check Tegola
try {
    $response = Invoke-WebRequest -Uri "http://localhost:8080/capabilities" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
    Write-Info "✓ Tegola is ready"
} catch {
    Write-Warn "Tegola is not ready yet"
}

Write-Info ""
Write-Info "Services are starting up!"
Write-Info ""
Write-Info "Access points:"
Write-Info "  - Backend API:    http://localhost:8000/docs"
Write-Info "  - Frontend:        http://localhost:5173"
Write-Info "  - Tegola:          http://localhost:8080"
Write-Info ""
Write-Info "To view logs: docker compose -f infra/docker-compose.dev.yml logs -f"
Write-Info "To stop services: docker compose -f infra/docker-compose.dev.yml down"
Write-Info ""

