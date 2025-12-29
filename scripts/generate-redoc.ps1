# Generate Redoc HTML documentation from OpenAPI spec
# Usage: .\scripts\generate-redoc.ps1 [openapi-url] [output-path]

param(
    [string]$OpenApiUrl = "http://localhost:8000/openapi.json",
    [string]$OutputPath = "docs\_generated\redoc.html"
)

# Create output directory if it doesn't exist
$outputDir = Split-Path -Parent $OutputPath
if (-not (Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}

# Generate Redoc HTML
npx --yes redoc-cli bundle $OpenApiUrl -o $OutputPath

Write-Host "Redoc documentation generated at: $OutputPath"

