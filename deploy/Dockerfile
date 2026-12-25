# Particles Engine — the OCI image.
#
# One image, built from this repo: the wheel plus its locked dependency
# closure with the `otel` extra (telemetry stays off until the
# config turns it on), the web-UI bundle, the embedding encoder baked at build time, and a
# baked /etc/particles/config.yaml whose every store-adjacent path is pinned
# absolute under a single /data volume. That last part is the point: it closes
# the §2-Correction trap class *by construction* — inside the image
# there is no cwd-relative default left to mis-fire, so the "successful cycle
# against an empty store" failure cannot happen the way it did on 2026-08-05.
#
# The entrypoint binds 0.0.0.0, which means the fail-closed gate
# refuses to start without a real PARTICLES_API_KEY. The image cannot come up
# open by accident; that refusal is a tested property, not a hope.
#
# Build (from the repo root), naming the version the image installs: the
# project's version is read from the release tag and the build context has
# no git metadata (D1), so the build refuses to guess one:
#   docker build -f deploy/Dockerfile --build-arg VERSION=1.2.3 -t ghcr.io/linkedparticles/engine:dev .
#
# Publication: the public image is pushed by the PUBLIC engine
# repository's publish-image workflow, built with `--build-arg SOURCE=pypi`
# so its code is the released PyPI pair; this repository never pushes images.
# The default `SOURCE=tree` build below stays the local/CI path.

# Which builder feeds the runtime stage:
#   tree — the default: build the wheel from THIS tree via the lockfile.
#          The dev/CI path; works only where uv.lock and the full package
#          exist (the private monorepo).
#   pypi — the publication path: install the released pair from PyPI
#          (`linkedparticles==$VERSION`, which resolves its exactly-pinned
#          linkedparticles-core). The public image is the release,
#          containerized; requires VERSION and a resolvable index.
ARG SOURCE=tree

# Every base is pinned by digest, so a rebuild of the same tree starts from the
# same bytes; Dependabot's docker entry moves the digests as a reviewable PR.
# uv comes from its own release image by digest rather than from a `pip
# install` that checks no hash, and is the version the publish workflows pin.
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

# ---------------------------------------------------------------------------
# Stage 1a — builder-tree: resolve the locked closure into a self-contained
# venv and bake the encoder weights.
# ---------------------------------------------------------------------------
# Stage 1a0 — closure-key: the inputs of the closure and encoder layers below,
# with the release version taken out (deploy/closure_key.py). Every release
# changes the project's own version in pyproject.toml and uv.lock; copied as
# they are, either change rebuilt the whole closure and re-downloaded the
# encoder, about two and a half minutes of every upgrade. This stage reruns on
# every build (it is cheap), and the layers that copy its output come from the
# cache whenever that output is unchanged, which is whenever only the code or
# the version changed.
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS closure-key
COPY deploy/closure_key.py pyproject.toml uv.lock /in/
COPY particles/embeddings.py /in/embeddings.py
RUN python /in/closure_key.py /in/pyproject.toml /in/uv.lock /in/embeddings.py /key

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS builder-tree

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    HF_HOME=/opt/huggingface

COPY --from=uv /uv /uvx /bin/

WORKDIR /src

# The locked closure, from the version-free manifest and lockfile. --frozen:
# install exactly the locked closure, never re-resolve. --no-dev: the dev group
# (pytest, mypy, mkdocs) has no business in a runtime image. --extra otel:
# the image carries the OpenTelemetry SDK, exporter and
# instrumentation, and the baked config keeps observability off, so an
# operator turns telemetry on with a config change instead of a rebuild. The
# uv cache mount keeps downloaded wheels between builds, so a lock change
# fetches only what it changed; it is never part of a layer or the image.
COPY --from=closure-key /key/pyproject.toml /key/uv.lock ./
RUN --mount=type=cache,id=particles-uv,target=/root/.cache/uv,sharing=locked \
    uv sync --frozen --no-dev --no-editable --extra otel --no-install-project

# Bake the embedding encoder (the bake-vs-download question,
# routed here in favour of bake): predictable cold start, air-gap friendly, and
# the image is pulled far less often than the daemon restarts. There is no
# slim/no-encoder variant in v1 — rejected until a measured need exists; the
# size cost is disclosed in docs/operator-guide/container-deployment.md.
# The model id and revision come from particles/embeddings.py by way of the
# closure-key stage, so this layer is cached until the pin moves; the check
# after the package is installed loads it offline, the way the engine does,
# and fails the build if the two ever disagree.
# The download authenticates when the builder passes `--secret id=hf_token`
# (scripts/build_engine_image.py does when HF_TOKEN is set): a secret mount is
# never written to a layer or the image history, unlike a build argument.
# Without it the download is anonymous, as before. The download runs the
# library directly rather than the package's loader, which is not installed
# yet; the TLS key-log guard that loader adds has nothing to guard here, since
# a build step inherits no environment from the host but what this file sets.
COPY --from=closure-key /key/encoder.txt /tmp/encoder.txt
RUN --mount=type=secret,id=hf_token \
    if [ -s /run/secrets/hf_token ]; then export HF_TOKEN="$(cat /run/secrets/hf_token)"; fi; \
    /opt/venv/bin/python -c "\
import pathlib; \
from sentence_transformers import SentenceTransformer; \
model, revision = pathlib.Path('/tmp/encoder.txt').read_text().split(); \
SentenceTransformer(model, revision=revision); \
print('baked encoder:', model, revision)"

# Everything `uv sync --no-editable` needs to build and install the project:
# the manifest + lockfile, the package, and the trees the wheel force-includes
# (artifacts/, the Alembic migrations that land under particles/_alembic, and
# design/tokens.css — the design tokens the graph exporter inlines, which
# land under particles/_artifacts/design), plus the metadata files pyproject
# references. Only the one design file: the rest of design/ (previews, the
# card build tool) is not an SDK resource.
COPY pyproject.toml uv.lock README.md LICENSE NOTICE constraints.txt alembic.ini ./
COPY particles ./particles
COPY artifacts ./artifacts
COPY alembic ./alembic
COPY design/tokens.css ./design/tokens.css
# The benchmark fixtures the wheel force-includes under
# particles/_artifacts/benchmarks (`particles benchmark trip-vs-move` and
# `update-gate`): the notes of both cases and the four registered pair sets.
COPY tests/fixtures/trip_vs_move/session-04.md tests/fixtures/trip_vs_move/session-11.md tests/fixtures/trip_vs_move/session-12-moved.md tests/fixtures/trip_vs_move/reader-01.md tests/fixtures/trip_vs_move/reader-02-moved.md ./tests/fixtures/trip_vs_move/
COPY tests/fixtures/update_probe/gate_pairs.json tests/fixtures/update_probe/gate_pairs_heldout.json tests/fixtures/update_probe/past_value_pairs.json tests/fixtures/update_probe/past_marker_heldout.json ./tests/fixtures/update_probe/

# The project itself, over the closure above: --no-editable builds and installs
# the real wheel, so the image carries the same artifact a `pip install` would.
# The project's version is read from the release tag (D1), and the
# build context has no git metadata, so the version comes in as VERSION and
# reaches hatch-vcs as SETUPTOOLS_SCM_PRETEND_VERSION; the build refuses to
# guess one. Declared here, after the cached layers, so a new version
# invalidates only the layers from this point on.
#
# --reinstall-package rebuilds the project's wheel on every build. uv keys its
# cached build of a local project on pyproject.toml and the git commit and tags
# (`[tool.uv] cache-keys`), and this context has no git metadata, so a release
# that leaves pyproject.toml alone would otherwise get the previous release's
# wheel from the shared cache mount: its code and its version. The builder's
# version check caught exactly that on v1.280.0.
ARG VERSION=""
RUN --mount=type=cache,id=particles-uv,target=/root/.cache/uv,sharing=locked \
    test -n "$VERSION" || { echo "builder-tree requires --build-arg VERSION=<the release version>" >&2; exit 1; }; \
    SETUPTOOLS_SCM_PRETEND_VERSION="$VERSION" uv sync --frozen --no-dev --no-editable --extra otel \
      --reinstall-package linkedparticles

# The baked encoder is the one the package pins: loaded offline, as the engine
# loads it, so a revision the bake above did not fetch fails here.
RUN HF_HUB_OFFLINE=1 /opt/venv/bin/python -c "\
from particles.embeddings import get_embedding_model, EMBEDDING_MODEL_ID; \
m = get_embedding_model(); \
assert m is not None, 'the baked encoder is not the revision particles/embeddings.py pins'; \
print('baked encoder:', EMBEDDING_MODEL_ID)"

# The otel extra is present: a lock or layout change that drops it
# fails here instead of shipping an image whose observability switch does
# nothing.
RUN /opt/venv/bin/python -c "\
import opentelemetry.sdk, opentelemetry.exporter.otlp.proto.http.trace_exporter, opentelemetry.instrumentation.fastapi; \
print('otel SDK present')"

# ---------------------------------------------------------------------------
# Stage 1b — builder-pypi: the publication path. Same venv layout and
# encoder bake as builder-tree, but the code comes from the index — so the
# published image carries exactly the artifacts a `pip install` user gets.
# ---------------------------------------------------------------------------
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS builder-pypi

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface

COPY --from=uv /uv /uvx /bin/

# The exact released version, required: an unpinned install here would bake
# whatever the index served that minute, which is not a publishable artifact.
ARG VERSION=""
RUN test -n "$VERSION" || { echo "builder-pypi requires --build-arg VERSION=<released version>" >&2; exit 1; }
# The instant the released pair finished uploading, as an RFC 3339 UTC time:
# the closure resolves nothing published after the release itself, so a
# dependency released later cannot reach a rebuild of this version. The
# publish-image workflow reads it from the index; it is required, like VERSION.
ARG CLOSURE_CUTOFF=""
RUN echo "$CLOSURE_CUTOFF" | grep -Eq '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$' \
 || { echo "builder-pypi requires --build-arg CLOSURE_CUTOFF=<YYYY-MM-DDTHH:MM:SSZ>" >&2; exit 1; }
# --torch-backend cpu: the index-path twin of pyproject's `[tool.uv.sources]`
# torch routing, which a `uv pip install` of the released wheel
# never sees. uv sends only the PyTorch-ecosystem packages (torch, triton, …)
# to https://download.pytorch.org/whl/cpu and resolves everything else from
# PyPI — no index-strategy fallthrough lets another package come from the
# torch index. Without it this stage bakes PyPI's default Linux torch and its
# ~3 GB CUDA closure into an image with no GPU. The CPU index
# carries both x86_64 and aarch64 Linux wheels, so both platforms resolve.
RUN uv venv /opt/venv \
 && uv pip install --python /opt/venv/bin/python --torch-backend cpu \
    --exclude-newer "${CLOSURE_CUTOFF}" \
    "linkedparticles[otel]==${VERSION}"

# Same bake and the same otel assertion as builder-tree (kept in step by
# tests/test_publish_export.py): predictable cold start, air-gap friendly, and
# the published engine distribution's `otel` extra really installed.
RUN --mount=type=secret,id=hf_token \
    if [ -s /run/secrets/hf_token ]; then export HF_TOKEN="$(cat /run/secrets/hf_token)"; fi; \
    /opt/venv/bin/python -c "\
from particles.embeddings import get_embedding_model, EMBEDDING_MODEL_ID; \
m = get_embedding_model(); \
assert m is not None, 'embedding encoder failed to load at build time'; \
print('baked encoder:', EMBEDDING_MODEL_ID)"
RUN /opt/venv/bin/python -c "\
import opentelemetry.sdk, opentelemetry.exporter.otlp.proto.http.trace_exporter, opentelemetry.instrumentation.fastapi; \
print('otel SDK present')"

# The selector: `--build-arg SOURCE=pypi` swaps the code source; everything
# downstream (runtime layout, bakes, labels) is identical either way.
FROM builder-${SOURCE} AS builder

# ---------------------------------------------------------------------------
# Stage 2 — runtime.
# ---------------------------------------------------------------------------
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS runtime

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/huggingface \
    # The encoder is on disk; forbid any reach to HuggingFace so a network
    # blip or an outage can never stall or fail a container start.
    HF_HUB_OFFLINE=1 \
    # The baked config below. Absolute, so nothing depends on the working
    # directory — PARTICLES_CONFIG is the loader's own bootstrap override and
    # is read directly by particles/config.py.
    PARTICLES_CONFIG=/etc/particles/config.yaml \
    # The read routes need the bearer even when a mounted config replaces the
    # baked one, which sets the same flag (security review 2026-10-24, N9). An
    # environment override wins over the file; pass
    # -e PARTICLES_API_REQUIRE_AUTH_FOR_READS=false to open them on purpose.
    PARTICLES_API_REQUIRE_AUTH_FOR_READS=true

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/huggingface /opt/huggingface

# The web-UI bundle is committed but excluded from the wheel, so the
# image has to put it back: `particles.api.web_app` resolves it three parents up
# from its own file, which for an installed package is the site-packages root.
# The move is followed by an assertion, so a layout change breaks the build here
# rather than surfacing as a silently missing /app mount in production.
#
# The Alembic migrations need no such move — the wheel force-includes them under
# `particles/_alembic` and `particles.db.alembic_paths()` prefers that
# copy. Asserted here too: `create_tables()` runs in the FastAPI lifespan, so a
# migrations dir the image cannot find is a crash on first boot.
COPY clients/web-ui/dist /tmp/web-ui-dist
RUN root="$(python -c 'import pathlib, particles; print(pathlib.Path(particles.__file__).resolve().parent.parent)')" \
 && mkdir -p "$root/clients/web-ui" \
 && mv /tmp/web-ui-dist "$root/clients/web-ui/dist" \
 && python -c "\
from particles.api.web_app import build_web_ui_static_app as build; \
assert build() is not None, 'the /app web-UI mount would not register'" \
 && python -c "\
from particles.db import alembic_paths; \
ini, scripts = alembic_paths(); \
assert ini.is_file(), f'alembic.ini not found at {ini}'; \
assert (scripts / 'versions').is_dir(), f'no migrations under {scripts}'"

COPY deploy/config.container.yaml /etc/particles/config.yaml

# Non-root by default. /data is the single mount point every store-adjacent
# path in the baked config points into.
RUN useradd --create-home --uid 10001 particles \
 && mkdir -p /data \
 && chown -R particles:particles /data
VOLUME ["/data"]
WORKDIR /data
USER particles

EXPOSE 8000

# /health carries no auth gate, so the probe needs no key. In daemon mode it
# also reports the background tasks; `status` flips to "degraded" when one has
# crashed, which this probe deliberately does NOT fail on — a dead consolidation
# tick must not restart a container that is still serving requests. Alert on the
# body, restart on the connection.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["particles"]
# Binding non-loopback is what arms the gate: no PARTICLES_API_KEY,
# no startup. --daemon turns on the in-process scheduler, which is the
# whole reason a container needs neither launchd nor cron.
CMD ["engine", "serve", "0.0.0.0:8000", "--daemon"]

# --- Provenance ------------------------------------------------------------
#
# Deliberately LAST: BUILD_DATE and VCS_REF change on every build, and an ARG
# invalidates the cache for everything after it. Down here that costs one
# metadata layer; anywhere above the encoder bake it would cost a full rebuild.
#
# The build context is a strict allowlist that does not admit `.git`, so the
# revision cannot be discovered inside the build — it has to be passed in.
# BUILD_DATE and VCS_REF default to empty, and an image built without them
# declines to say when and from what; VERSION is required by the builder-tree
# stage above, and here it only stamps the label. See
# docs/operator-guide/container-deployment.md for the stamping build command.
ARG BUILD_DATE=""
ARG VCS_REF=""
ARG VERSION=""

# Standard OCI keys, so `docker inspect` answers "what is this, and when was it
# made?" without the image having to run. The three variable ones are the
# question an operator asks of a container they found running weeks later.
LABEL org.opencontainers.image.title="Particles Engine" \
      org.opencontainers.image.description="Provenance-tracked belief store with an HTTP + MCP surface and a same-origin web UI." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.created="$BUILD_DATE" \
      org.opencontainers.image.revision="$VCS_REF" \
      org.opencontainers.image.version="$VERSION"

# The date again, this time where the *running* process can read it: labels are
# invisible from inside the container, and GET /health is what the web UI asks.
# Config, not a raw env read — `build.date` is the field, and this is its
# registered override.
ENV PARTICLES_BUILD_DATE="$BUILD_DATE"
