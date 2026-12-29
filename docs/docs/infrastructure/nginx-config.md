# Nginx Configuration

There are two nginx layers:

| File                          | Where it runs                     | Role                                              |
| ----------------------------- | --------------------------------- | ------------------------------------------------- |
| `frontend/nginx.conf`         | `frontend` container (prod stack) | Serves the SPA, proxies the backend, caches tiles |
| `infra/nginx.conf.example`    | Host (optional)                   | Terminates TLS in front of the prod stack         |

## Container config (`frontend/nginx.conf`)

The image is `nginxinc/nginx-unprivileged`: nginx runs as uid 101 and listens
on port 8080 inside the container. Compose publishes it as `HTTP_PORT`
(default 80), so nothing changes for clients.

### Routing

| Location                     | Behaviour                                                         |
| ---------------------------- | ----------------------------------------------------------------- |
| `/assets/`                   | Hashed build output, `Cache-Control: public, max-age=31536000, immutable` |
| `/`                          | SPA fallback to `index.html`, `Cache-Control: no-cache`           |
| `= /api/layers/upload`       | Backend; request body streamed (`proxy_request_buffering off`), 600 s timeouts, rate limit burst 5 |
| `= /api/tools/uploads`       | The same as `/api/layers/upload`                                  |
| `/api/tools/runs/`           | Backend; state and files of tool runs, with a rate limit of its own (burst 20), so polling does not hold up other requests |
| `/api/`                      | Backend; 60 s timeout, rate limit burst 20                        |
| `/tiles/`                    | Backend through the tile cache                                    |
| `= /health`                  | Backend, no access log                                            |
| `/docs`, `/redoc`, `/openapi.json` | Backend with a relaxed CSP for Swagger UI / ReDoc assets    |

### Limits

- `client_max_body_size 512m` — matches the backend's `MAX_UPLOAD_SIZE_BYTES`.
  Raise both together.
- `limit_req_zone ... zone=api_limit rate=10r/s` per client IP, and the same again
  for `/api/tools/runs/` (`zone=runs_limit`).

### Tile cache

```nginx
proxy_cache_path /var/cache/nginx/tiles levels=1:2 keys_zone=tiles_cache:10m
                 max_size=1g inactive=24h use_temp_path=off;

location /tiles/ {
    proxy_cache tiles_cache;
    proxy_cache_valid 200 204 24h;
    proxy_cache_valid 404 1m;
    proxy_cache_use_stale error timeout updating http_500 http_502 http_503 http_504;
    proxy_cache_lock on;
    add_header X-Cache-Status $upstream_cache_status always;
}
```

The cache lives in the `tile_cache` volume. Layer ids are never reused,
so cached tiles cannot be served for a different layer, but tiles of a deleted
layer stay in the cache until they expire.

### Security headers

`frontend/nginx-security-headers.conf` is included in every location that sets
its own headers (nginx's `add_header` in a location replaces the server-level
ones instead of extending them):

```nginx
add_header X-Frame-Options "DENY" always;
add_header X-Content-Type-Options "nosniff" always;
add_header Referrer-Policy "strict-origin-when-cross-origin" always;
add_header Content-Security-Policy $csp always;
```

The default `$csp` allows only same-origin scripts, no workers, and images
from the basemap hosts (`tile.openstreetmap.org`, `*.tile.opentopomap.org`,
`server.arcgisonline.com`). If you add a basemap in
`frontend/src/map/basemaps.ts`, add its host to `img-src` and `connect-src`.

### Compression

`gzip` is enabled for text, JSON, JavaScript, SVG and vector tiles
(`application/vnd.mapbox-vector-tile`, `application/x-protobuf`).

## TLS in front of the stack (`infra/nginx.conf.example`)

Run the prod stack on a private port and proxy to it:

```bash
HTTP_PORT=8088 POSTGRES_PASSWORD=... make prod-up
sudo cp infra/nginx.conf.example /etc/nginx/conf.d/map-viewer.conf   # set server_name and certificates
sudo nginx -t && sudo systemctl reload nginx
```

The example redirects HTTP to HTTPS, adds HSTS, sets `client_max_body_size 512m`,
streams uploads, and forwards `X-Forwarded-For` / `X-Forwarded-Proto`. All other
headers, caching and rate limiting stay in the container.

There is no CORS configuration: the app and the API share one origin. For a
separate frontend origin, set the backend's `ALLOW_ORIGINS` instead of adding
CORS headers in nginx.
