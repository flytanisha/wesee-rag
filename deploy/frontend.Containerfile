# Frontend image: the built web page (chat + document library) served by nginx on port 8080.
# nginx forwards /api/* to the backend container, so the page needs no API address at build time.
# Build from the repo root:
#   podman build --platform linux/amd64 -f deploy/frontend.Containerfile -t wesee-rag-frontend:<version> .

FROM docker.io/library/node:20-alpine AS build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
ENV VITE_API_URL=/api
RUN npx tsc -b && npx vite build

FROM docker.io/nginxinc/nginx-unprivileged:1.27-alpine
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 8080
