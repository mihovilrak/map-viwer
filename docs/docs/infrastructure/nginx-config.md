# Nginx Configuration

## Overview

Nginx can be used as a reverse proxy in front of the FastAPI backend and to serve static frontend files in production.

## Basic Configuration

```nginx
upstream backend {
    server localhost:8000;
}

upstream tegola {
    server localhost:8080;
}

server {
    listen 80;
    server_name yourdomain.com;

    # Frontend static files
    location / {
        root /var/www/map-viewer/frontend/dist;
        try_files $uri $uri/ /index.html;
    }

    # Backend API
    location /api/ {
        proxy_pass http://backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Increase timeout for large file uploads
        proxy_read_timeout 300s;
        proxy_connect_timeout 300s;
    }

    # Vector tiles (proxied to Tegola)
    location /tiles/vector/ {
        proxy_pass http://tegola/maps/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        
        # Cache vector tiles
        proxy_cache_valid 200 1h;
        add_header X-Cache-Status $upstream_cache_status;
    }

    # Raster tiles (from FastAPI)
    location /tiles/raster/ {
        proxy_pass http://backend;
        proxy_set_header Host $host;
        
        # Cache raster tiles
        proxy_cache_valid 200 1h;
        add_header X-Cache-Status $upstream_cache_status;
    }

    # Health check
    location /health {
        proxy_pass http://backend/health;
        access_log off;
    }
}
```

## SSL/TLS Configuration

```nginx
server {
    listen 443 ssl http2;
    server_name yourdomain.com;

    ssl_certificate /etc/ssl/certs/yourdomain.com.crt;
    ssl_certificate_key /etc/ssl/private/yourdomain.com.key;

    # SSL configuration
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;
    ssl_prefer_server_ciphers on;

    # ... rest of configuration from above
}

# Redirect HTTP to HTTPS
server {
    listen 80;
    server_name yourdomain.com;
    return 301 https://$server_name$request_uri;
}
```

## CORS Configuration

If Nginx is handling CORS (instead of FastAPI):

```nginx
location /api/ {
    proxy_pass http://backend;
    
    # CORS headers
    add_header 'Access-Control-Allow-Origin' '*' always;
    add_header 'Access-Control-Allow-Methods' 'GET, POST, OPTIONS' always;
    add_header 'Access-Control-Allow-Headers' 'DNT,User-Agent,X-Requested-With,If-Modified-Since,Cache-Control,Content-Type,Range' always;
    
    if ($request_method = 'OPTIONS') {
        return 204;
    }
}
```

## File Upload Configuration

For large file uploads:

```nginx
location /api/layers/upload {
    proxy_pass http://backend;
    
    # Increase body size limit (default is 1MB)
    client_max_body_size 512M;
    
    # Increase timeouts
    proxy_read_timeout 600s;
    proxy_connect_timeout 600s;
    proxy_send_timeout 600s;
}
```

## Caching Configuration

### Tile Caching

```nginx
# Cache zone for tiles
proxy_cache_path /var/cache/nginx/tiles levels=1:2 keys_zone=tiles_cache:10m max_size=1g inactive=24h use_temp_path=off;

location /tiles/ {
    proxy_cache tiles_cache;
    proxy_cache_valid 200 24h;
    proxy_cache_use_stale error timeout updating http_500 http_502 http_503 http_504;
    proxy_cache_background_update on;
    proxy_cache_lock on;
    
    add_header X-Cache-Status $upstream_cache_status;
    
    proxy_pass http://backend;
}
```

## Rate Limiting

```nginx
# Define rate limit zone
limit_req_zone $binary_remote_addr zone=api_limit:10m rate=10r/s;

location /api/ {
    limit_req zone=api_limit burst=20 nodelay;
    proxy_pass http://backend;
}
```

## Logging

```nginx
# Access logs
access_log /var/log/nginx/map-viewer-access.log;
error_log /var/log/nginx/map-viewer-error.log;

# Separate logs for tiles
location /tiles/ {
    access_log /var/log/nginx/tiles-access.log;
    proxy_pass http://backend;
}
```

## Security Headers

```nginx
server {
    # ... other configuration
    
    # Security headers
    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-XSS-Protection "1; mode=block" always;
    add_header Referrer-Policy "no-referrer-when-downgrade" always;
    add_header Content-Security-Policy "default-src 'self' http: https: data: blob: 'unsafe-inline'" always;
}
```

## Gzip Compression

```nginx
gzip on;
gzip_vary on;
gzip_min_length 1024;
gzip_types text/plain text/css text/xml text/javascript application/json application/javascript application/xml+rss;

location /api/ {
    gzip_types application/json;
    proxy_pass http://backend;
}
```

## Complete Example

See `infra/nginx.conf.example` for a complete production-ready configuration.

