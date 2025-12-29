# Generate ER diagram from database
# Usage: .\scripts\generate-er-diagram.ps1 [database-url] [output-path]

param(
    [string]$DatabaseUrl = "postgresql://gis:gis@localhost:5432/gis",
    [string]$OutputPath = "docs\_generated\er_diagram.png"
)

# Create output directory if it doesn't exist
$outputDir = Split-Path -Parent $OutputPath
if (-not (Test-Path $outputDir)) {
    New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
}

# Generate ER diagram using ERAlchemy
# Note: Requires Graphviz to be installed on the system
# Download from https://graphviz.org/download/
# Add Graphviz bin directory to PATH

Write-Host "Generating ER diagram..."
Write-Host "Note: This requires Graphviz to be installed. If it fails, install Graphviz from https://graphviz.org/download/"

python -m eralchemy -i $DatabaseUrl -o $OutputPath

if ($LASTEXITCODE -eq 0) {
    Write-Host "ER diagram generated at: $OutputPath"
} else {
    Write-Host "Failed to generate ER diagram. Ensure Graphviz is installed and in PATH."
}

