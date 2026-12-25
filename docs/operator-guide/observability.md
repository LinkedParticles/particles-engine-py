# Observability (OpenTelemetry)

Particles can emit **traces, metrics, and trace-correlated logs** via
[OpenTelemetry](https://opentelemetry.io/). It is **off by default**
and is an **opt-in optional dependency**: a stock install ships only the no-op
OTel API and pays nothing.

The motivating case: on the client-server topology (the
[remote engine](remote-engine.md)) a request runs in a different
process from the CLI that issued it. When a client `deposit` hangs while the
engine is busy, the engine logs nothing until the request *finishes*, so a hung
request is invisible. With observability on, the request is a `traceparent`-
propagated **span tree** that shows exactly where its time went (URL fetch vs
write-lock wait vs blob write vs LLM call) across the process boundary.

## Turn it on

1. **Install the extra** (the base install does not include the OTel SDK):

   ```bash
   pip install 'particles[otel]'      # or: uv sync --extra otel
   ```

   The engine's container image already carries it; skip this step
   there and see [In a container](#in-a-container).

2. **Enable it in `config.yaml`:**

   ```yaml
   observability:
     enabled: true
     exporter: console          # print spans/metrics to the log (zero infra)
     # exporter: otlp           # or ship to a collector / SaaS backend
     # endpoint: "http://localhost:4318"
     service_name: "particles"
     traces: true
     metrics: true
     logs: true
     sample_ratio: 1.0          # always-on (correct for single-operator volume)
   ```

   Or per-process, without editing the file:

   ```bash
   export PARTICLES_OBSERVABILITY_ENABLED=true
   export PARTICLES_OBSERVABILITY_EXPORTER=console
   ```

The bootstrap runs at every process entry point: the CLI, the MCP server, and
the FastAPI engine (`particles engine serve` wires the FastAPI server span). With
`enabled: false` **or** the `otel` extra absent, every span/metric call is a
cheap no-op.

## Exporters

`exporter` selects where signals go. One OTLP code path, three targets:

| `exporter` | Where it goes | Use |
|---|---|---|
| `console` | printed to the log | zero-infra, diagnose-now (resolves the hung-request case) |
| `otlp` | `endpoint` (OTLP/HTTP) | a local [collector](https://opentelemetry.io/docs/collector/) (`http://localhost:4318`) or a SaaS backend |
| `none` | nowhere (provider only) | tests / pure no-op |

The collector and SaaS cases are the **same** `otlp` setting pointed at a
different `endpoint`.

## The exporter credential is a secret

`endpoint` (a URL) is non-secret and lives in `config.yaml`. The credential an
authenticated collector or SaaS backend requires is a **secret** and is read
from the environment; never put it in `config.yaml`:

```bash
export PARTICLES_OTEL_EXPORTER_HEADERS="authorization=Bearer <token>"
```

Headers are never sent over `http://` to a collector that is not loopback.
For such an endpoint no OTLP exporter is installed and one warning names the
reason. Use `https://` or a loopback collector, or set
`observability.allow_plaintext_headers: true` for a network you trust end to
end. The same rule covers headers set through the SDK's own
`OTEL_EXPORTER_OTLP_HEADERS`.

With `endpoint` unset, the exporter sends where the OpenTelemetry SDK would:
`OTEL_EXPORTER_OTLP_<SIGNAL>_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`,
then `http://localhost:4318`. That resolved URL is the one `network.egress`
checks and the one the exporter is given.

## What you get

- **Traces**: auto-instrumented FastAPI (server spans, recorded by route
  template such as `/particles/{particle_id}`), httpx (client spans, plus
  `traceparent` propagation), and hand-rolled `extract.snapshot` → `embed.batch` /
  `llm.complete` spans on the extraction path. [SECURITY.md](https://github.com/LinkedParticles/particles-engine-py/blob/main/SECURITY.md#outbound-connections) states
  what a span may and may not carry (paths, queries, exception messages,
  bound values), and what an httpx client span carries when traces are off.
  The SQLAlchemy instrumentation is installed too, but with the SQLAlchemy
  release the project locks it exports no database span.
- **Metrics**: LLM- and embed-call duration histograms, the
  `particles.extracted` throughput counter, and the **`particles.sqlite.busy`**
  counter, incremented on every `database is locked` at the DB boundary, so it
  measures cross-process write-lock contention (a direct-I/O CLI verb on the
  engine host vs. the always-on engine) regardless of which writer lost the
  lock; plus the engine's per-request `http.server` duration from the FastAPI
  instrumentation.
- **Nightly consolidation gauges**, set once at the end of each run, where the
  run happens (the engine's daemon, or `particles memory consolidate`): the
  pending-snapshot backlog the run left (`particles_consolidation_backlog`),
  snapshots it extracted, its LLM cost, the extraction pass's spend, budget and
  rounds, which reason stopped the pass (`particles_consolidation_extract_stop`,
  1 for that reason and 0 for the others), and when it finished. Three
  `*_to_date` gauges sum cost, extraction spend and snapshots over every stored
  run record, so a panel can read what a span of nights spent even across an
  engine restart, and two `*_30d` gauges sum cost and extraction spend over the
  runs that finished in the 30 days up to this one.
  `particles_consolidation_added` counts the snapshots that joined the backlog
  since the previous run listed it. Each carries a `store` label. A night that
  skipped extraction leaves the backlog unset rather than reporting zero.
  Three gauges watch the capped sweeps, labelled `sweep` (`update`,
  `reconcile` and the weekly contradiction `census`):
  `particles_consolidation_probes_run`, the probes the sweep ran;
  `particles_consolidation_probes_left`, the qualifying pairs its cap left
  unprobed (for the census, pairs a stored verdict already cleared are not
  counted); and
  `particles_consolidation_capped_streak`, how many runs in a row the sweep
  left pairs unprobed. The streak is counted from the stored run records, so a
  night the sweep did not run neither breaks nor extends it, and a gauge that
  holds its value between runs is never counted twice. A streak of three or
  more on the `update` or `reconcile` sweep means the cap stops the sweep
  every night rather than on a busy one: raise its cap
  (`consolidation.max_update_probes`, `consolidation.max_reconcile_probes`)
  or read why the queue grows. The census samples by design, so its streak is
  informational. A sweep that does not run sets none of the three, so a sweep
  switched off keeps its last values on the graph.
  Four gauges follow the subject graph the `stitch` pass measures:
  `particles_consolidation_island_subject_share`, the share of subjects
  outside the main body; `particles_consolidation_new_subject_island_rate_30d`,
  the share of subjects first placed in the last 30 days that started on an
  island, deleted subjects counted back in; `particles_consolidation_load_bearing_10plus`,
  the beliefs whose removal would cut 10 or more beliefs off the main body;
  and `particles_consolidation_regions_with_admitted_candidate`, the regions
  an admitted check found a link for, which stays 0 while every check is in
  shadow. A night the pass did not run sets none
  of them. See
  [Scheduled consolidation → The subject graph](scheduled-consolidation.md#the-subject-graph).
- **Store gauges**, set by the engine's daemon every
  `daemon.store_metrics_minutes` (default 15) while observability is on: the
  figures `particles quality` prints, read by the same function. Particles by
  status (`particles_store_particles`, labelled `status`), ACTIVE particles by
  calibration source, ACTIVE particles with no embedding, structured claims,
  corpus entries, snapshots by extraction state (`particles_store_snapshots`,
  labelled `status`; the `PENDING` series is the extraction backlog between
  nightly runs), refused snapshots held, subjects and subjects with no ACTIVE
  particle, and recorded LLM spend. Once the store has a curation collection,
  `particles_curation_cards` counts the open cards by `kind` and `state`
  (`awake`, offered by the queue; `dormant`, no session reached their beliefs;
  `on_request`, listed only when the kind is asked for), and
  `particles_curation_rulings` counts the operator's rulings in the precision
  window by `kind` and `outcome` (`acted`, `dismissed`). Every label value the
  SDK knows is set on each read, zero included, so a count that empties reads
  zero rather than its last value. Each carries a `store` label;
  `particles_store_read_at_seconds` says when they were read.
- **Logs**: the existing stdlib logs, with the active trace/span ID injected so
  a log line ties back to its span.

## Grafana dashboard

A ready-made dashboard ships alongside this page:
[`particles-dashboard.json`](particles-dashboard.json). It covers HTTP RED
(request rate, errors, and latency by route), the **Particles-internal metrics**
(extraction throughput, SQLite write-lock contention, LLM + embedding call
latency), the **store** (particles by status, snapshots waiting or failed, the
open curation cards by kind and by whether the queue offers them, queue
precision by kind, coverage of ACTIVE particles), the **nightly consolidation**
(backlog, snapshots read, spend against the budget, why extraction stopped),
outbound httpx calls, a recent-traces table, log volume + a live log panel, and
host CPU / memory / load / network / disk. The store and nightly rows read the
gauges above, so they fill in once an engine in daemon mode with
observability on has read the store or finished a run; their time series show
the last 7 and 30 days respectively, whatever range the dashboard is set to.

**Import it:** Grafana → Dashboards → New → Import → upload the JSON, then pick
your Prometheus, Tempo, and Loki data sources when prompted. The dashboard uses
data source *variables*, so it adapts to your setup rather than hard-coding UIDs.

**Assumptions.** The metric panels expect OTLP metrics to reach **Prometheus via
a collector** (Grafana Alloy or the OTel Collector) that renders them in the
Prometheus idiom (`http_server_duration_milliseconds_*`,
`particles_sqlite_busy_total`, `particles_llm_duration_seconds_*`, …) and maps
`service.name` onto the `job` label (so `job="particles"`, the default
`service_name`). A pipeline that keeps dotted OTLP names, or exports straight to
a non-Prometheus backend, will name things differently and the queries won't
match. Host panels read `node_exporter` (`node_*`) metrics.

**What lights up when.** The HTTP-server and Particles-internal metrics come from
the **engine** (`particles engine serve`) and its extraction / LLM paths; the CLI
and MCP server emit traces and logs but not those metrics. OTLP metrics export
every 60 s by default; set `OTEL_METRIC_EXPORT_INTERVAL` (milliseconds) lower if
you want the `rate()` panels to fill in sooner. The live-logs panel needs a logs
pipeline into Loki; since OTLP log *export* is deferred (above), that means
tailing the engine's log file into Loki today.

For network exposure of the engine itself, see
[Remote engine](remote-engine.md); observability rides whatever channel
(Tailscale / SSH tunnel) that uses. The longest-running spans you will see
belong to the nightly passes; what they are is
[Scheduled consolidation](scheduled-consolidation.md).

## In a container

The engine image carries the `otel` extra, with observability off in its baked
config. Turning it on is a configuration change, not a rebuild:
add an `observability` block to the config you mount over
`/etc/particles/config.yaml`, or set the `PARTICLES_OBSERVABILITY_*`
overrides in the container's environment
([Overriding configuration](container-deployment.md#overriding-configuration)).

Inside the container, `localhost` is the container itself, so point
`endpoint` at a collector the container can reach:

```yaml
observability:
  enabled: true
  exporter: otlp
  # Docker Desktop: the host's own ports, including ones bound to 127.0.0.1.
  endpoint: "http://host.docker.internal:4318"
  # Or a collector on the same Docker network:  "http://alloy:4318"
  service_name: particles-engine
```

On Linux Docker Engine, `host.docker.internal` needs
`extra_hosts: ["host.docker.internal:host-gateway"]` in the compose service,
and reaches only host ports bound to the bridge address, not to 127.0.0.1;
a shared Docker network is the simpler route there. A collector that is down
costs nothing but the dropped telemetry: the engine starts and serves either
way.

A distinct `service_name` keeps the engine's spans and metrics apart from the
client's (the client keeps the default, `particles`). The dashboard above
selects `job="particles"`; widen it to `job=~"particles.*"` to show both. The
OTLP metric export interval defaults to 60 s; set `OTEL_METRIC_EXPORT_INTERVAL`
(milliseconds) in the container's environment to fill the `rate()` panels
sooner.

Logs are not exported over OTLP (above), so the engine's logs are its container
stdout. A collector that reads the container runtime's logs ships them to Loki,
for example Grafana Alloy's `loki.source.docker` with the Docker socket mounted
read-only. Label the engine's stream with `service_name` equal to its
`service.name`, so Grafana's trace-to-logs link finds it. The engine's log
lines do not carry the trace id today, so that link matches by service and
time window (`filterByTraceID: false` on the Tempo data source).

To check whether an image carries the SDK:

```bash
docker run --rm --network none --entrypoint python IMAGE -c "import importlib.util as u; print(u.find_spec('opentelemetry.sdk') is not None)"
```

It prints `True` for an image that carries the extra. An image built from a
release before the extra was added prints `False`, and `observability.enabled`
in its config does nothing there.
