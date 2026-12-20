# syntax=docker/dockerfile:1.7
FROM node:26-alpine AS builder

WORKDIR /app

# Install dependencies first so they are cached unless the lockfile changes.
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund

COPY . .
# Leave VITE_API_BASE_URL empty to call the same origin (nginx proxies /api).
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

# Official nginx build that runs as the unprivileged `nginx` user (uid 101)
# and therefore listens on 8080 instead of 80.
FROM nginxinc/nginx-unprivileged:1.31-alpine AS production

COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY nginx-security-headers.conf /etc/nginx/snippets/security-headers.conf
# Created as uid 101 so a fresh tile cache volume inherits that owner.
RUN mkdir -p /var/cache/nginx/tiles

USER 101
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -q --spider http://127.0.0.1:8080/ || exit 1
