#!/bin/bash
# Start all services for local development and testing
# This script starts PostGIS, Tegola, backend, and frontend services

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if .env file exists
if [ ! -f .env ]; then
    warn ".env file not found. Creating from .env.example..."
    if [ -f .env.example ]; then
        cp .env.example .env
        info ".env file created. Please update it with your configuration."
    else
        error ".env.example not found. Please create .env manually."
        exit 1
    fi
fi

# Check if docker-compose is available
if ! command -v docker-compose &> /dev/null && ! command -v docker &> /dev/null; then
    error "Docker Compose is not installed. Please install Docker first."
    exit 1
fi

# Use docker compose (v2) if available, otherwise docker-compose (v1)
if docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
else
    COMPOSE_CMD="docker-compose"
fi

info "Starting Map Viewer services..."
info "Using: $COMPOSE_CMD"

# Navigate to infra directory
cd "$(dirname "$0")/../infra" || exit 1

# Start services
info "Starting PostGIS, Tegola, Backend, and Frontend..."
$COMPOSE_CMD -f docker-compose.dev.yml up -d

# Wait for services to be healthy
info "Waiting for services to be ready..."
sleep 5

# Check service health
info "Checking service health..."

# Check PostGIS
if $COMPOSE_CMD exec -T postgres pg_isready -U gis > /dev/null 2>&1; then
    info "✓ PostGIS is ready"
else
    warn "PostGIS is not ready yet"
fi

# Check Backend
max_attempts=30
attempt=0
while [ $attempt -lt $max_attempts ]; do
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        info "✓ Backend is ready"
        break
    fi
    attempt=$((attempt + 1))
    sleep 2
done

if [ $attempt -eq $max_attempts ]; then
    warn "Backend health check timed out"
fi

# Check Frontend
if curl -f http://localhost:5173 > /dev/null 2>&1; then
    info "✓ Frontend is ready"
else
    warn "Frontend is not ready yet"
fi

# Check Tegola
if curl -f http://localhost:8080/capabilities > /dev/null 2>&1; then
    info "✓ Tegola is ready"
else
    warn "Tegola is not ready yet"
fi

info ""
info "Services are starting up!"
info ""
info "Access points:"
info "  - Backend API:    http://localhost:8000/docs"
info "  - Frontend:        http://localhost:5173"
info "  - Tegola:          http://localhost:8080"
info ""
info "To view logs: $COMPOSE_CMD -f infra/docker-compose.dev.yml logs -f"
info "To stop services: $COMPOSE_CMD -f infra/docker-compose.dev.yml down"
info ""

