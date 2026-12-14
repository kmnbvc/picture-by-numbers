FROM node:22-alpine AS deps
WORKDIR /app/apps/web
# Install deps from the web app package manifest.
COPY apps/web/package.json apps/web/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi

FROM node:22-alpine AS builder
WORKDIR /app
COPY --from=deps /app/apps/web/node_modules ./apps/web/node_modules
# Copy web app and shared package (DTOs) from repo root build context.
COPY apps/web ./apps/web
COPY packages/shared ./packages/shared
WORKDIR /app/apps/web
ARG NEXT_PUBLIC_API_BASE=""
ENV NEXT_PUBLIC_API_BASE=$NEXT_PUBLIC_API_BASE
RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
# Next standalone output layout depends on tracing root; support both shapes.
COPY --from=builder /app/apps/web/.next/standalone ./
COPY --from=builder /app/apps/web/.next/static /tmp/next-static
COPY --from=builder /app/apps/web/public /tmp/next-public
RUN set -eux; \
    if [ -f apps/web/server.js ]; then \
      mkdir -p apps/web/.next; \
      cp -r /tmp/next-static apps/web/.next/static; \
      cp -r /tmp/next-public apps/web/public; \
    elif [ -f server.js ]; then \
      mkdir -p .next; \
      cp -r /tmp/next-static .next/static; \
      cp -r /tmp/next-public public; \
    else \
      echo "server.js not found in standalone output"; \
      find . -maxdepth 5 -name server.js || true; \
      exit 1; \
    fi; \
    rm -rf /tmp/next-static /tmp/next-public
EXPOSE 3000
CMD ["sh", "-c", "if [ -f server.js ]; then exec node server.js; elif [ -f apps/web/server.js ]; then exec node apps/web/server.js; else echo 'server.js not found'; find /app -maxdepth 5 -name server.js || true; exit 1; fi"]
