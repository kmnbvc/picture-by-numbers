# Monitoring (Prometheus + Grafana)

The FastAPI backend exposes Prometheus-format text metrics at `GET /metrics` on
port 8000. Prometheus and Grafana run as an optional Docker Compose overlay, so
the base stack in `infra/docker-compose.yml` is unchanged.

## Start

```bash
cd /home/user/work/picture-by-numbers
export GRAFANA_ADMIN_PASSWORD="<strong-password>"
docker compose -f infra/docker-compose.yml -f infra/monitoring/docker-compose.yml up -d --build
```

- Prometheus: <http://127.0.0.1:9090> (`PROMETHEUS_PORT`)
- Grafana: <http://127.0.0.1:3001> (`GRAFANA_PORT`, user `admin` / `GRAFANA_ADMIN_PASSWORD`)

Both ports are bound to `127.0.0.1` by default. Put them behind TLS/auth (for
example via Caddy) before exposing them remotely. `/metrics` is intentionally
**not** public: `infra/Caddyfile` returns `403` for it, and Prometheus scrapes
`api:8000` over the internal Compose network.

## Configuration

| File | Purpose |
|---|---|
| `infra/monitoring/prometheus.yml` | Scrapes `api:8000/metrics` every 15s (7-day TSDB retention) |
| `infra/monitoring/docker-compose.yml` | `prometheus` and `grafana` services + volumes |
| `infra/monitoring/grafana/provisioning/datasources/prometheus.yml` | Default `Prometheus` datasource (`http://prometheus:9090`) |
| `infra/monitoring/grafana/provisioning/dashboards/dashboards.yml` | Loads dashboard JSON from the provisioning directory |
| `infra/monitoring/grafana/provisioning/dashboards/pbs-metrics.json` | **Picture by Numbers - API & Worker** dashboard |

Run `docker compose -f infra/docker-compose.yml -f infra/monitoring/docker-compose.yml config`
to inspect the merged configuration before starting.

## Verify

1. Prometheus **Status → Targets**: `pbs-api` should be `UP`.
2. Prometheus **Graph**: query `pbs_http_requests_total`, then hit
   `http://127.0.0.1:8080/healthz` (or use the app) to generate traffic.
3. Grafana: the **Picture by Numbers - API & Worker** dashboard appears under
   the `Picture by Numbers` folder with auto-provisioned Prometheus queries.

## Important caveats

- Request/upload counters and duration histograms are **in-memory per process**
  and reset on restart; with multiple API replicas a scrape only sees the
  instance it hits. `pbs_jobs`, `pbs_scans`, `pbs_templates_total`,
  `pbs_regions_needs_review_total`, and disk gauges are recomputed from
  Postgres/disk on each scrape, so they are global.
- With `PBS_WORKER=0` + standalone `pbs-worker` (the Compose default),
  `pbs_scan_jobs_total` and `pbs_scan_job_duration_seconds` are recorded in the
  worker process, which has no HTTP endpoint and therefore does not appear on
  `/metrics`. Use `pbs_jobs{status}` for queue/job visibility, or run with the
  in-process worker (`PBS_WORKER=1`) to get job counters/histograms.
- Prometheus + Grafana add roughly 300–500 MB RAM, which fits alongside the
  stack on a 2 vCPU / 4 GB host; the 7-day retention keeps disk growth modest.
- `./scripts/run-local.sh` runs the API on the host (`127.0.0.1:8000`), not inside
  Compose. To monitor local dev, either add
  `extra_hosts: ["host.docker.internal:host-gateway"]` to Prometheus and target
  `host.docker.internal:8000`, or run `prometheus --config.file=infra/monitoring/prometheus.yml`
  on the host.

See `services/api/README.md` for the full list of exported metric names and labels.
