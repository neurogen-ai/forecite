# MLflow in the Cloud for neurogen

This guide sets up a single-person MLflow stack for about $10 per month. It
runs neurogen training and evaluation on Modal and keeps the local workflow
intact.

## Why this stack

| Component | Choice | Reason |
|---|---|---|
| MLflow server | Cheap VPS (Hetzner CX21 / DigitalOcean $6 droplet) | Always-on, reliable, well under budget |
| Public access | Cloudflare Tunnel | HTTPS on your own domain without opening firewall ports |
| Tracking DB | Postgres on the same VPS | Handles concurrent Modal runs safely; SQLite risks corruption |
| Artifact store | Cloudflare R2 | S3-compatible, no egress fees, cheap storage, good for large checkpoints later |
| Local backup | Download small artifacts into your mutagen-synced Dropbox folder | Manual or scripted; big model checkpoints stay in R2 |

## What you need before starting

- A domain whose DNS is managed by Cloudflare.
- A Cloudflare account (free).
- A VPS with Ubuntu 24.04 LTS, SSH access, and Docker + Docker Compose installed.
- Roughly $6/month for the VPS.

---

## Step 1: Create the VPS

Recommended options:

- **Hetzner CX21**: 2 vCPU / 4 GB RAM / ~€5.90/month
- **DigitalOcean Basic droplet**: 1 vCPU / 1 GB RAM / $6/month (upgrade if needed)

During setup:

1. Add your SSH key.
2. Choose **Ubuntu 24.04 LTS**.
3. Note the server IP.

Connect:

```bash
ssh root@<vps-ip>
```

Update the system:

```bash
apt update && apt upgrade -y
```

---

## Step 2: Install Docker and Docker Compose

On the VPS:

```bash
# Install Docker
apt install -y ca-certificates curl gnupg lsb-release
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" \
  > /etc/apt/sources.list.d/docker.list

apt update
apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Verify:

```bash
docker compose version
```

---

## Step 3: Create the MLflow directory

On the VPS:

```bash
mkdir -p /opt/mlflow-cloud
mkdir -p /opt/mlflow-cloud/mlflow-server
```

You will place three files inside `/opt/mlflow-cloud`:

1. `docker-compose.yml`
2. `mlflow-server/Dockerfile`
3. `.env`

---

## Step 4: Create the MLflow Dockerfile

Create `/opt/mlflow-cloud/mlflow-server/Dockerfile`:

```dockerfile
FROM python:3.13-slim

# Build deps for psycopg2
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libpq-dev \
 && rm -rf /var/lib/apt/lists/*

# Pin to the same version used by neurogen (see pyproject.toml)
ARG MLFLOW_VERSION=3.18.0
RUN pip install --no-cache-dir \
    mlflow==${MLFLOW_VERSION} \
    psycopg2-binary \
    boto3

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
```

> If the version in `pyproject.toml` is not available as a server image, replace
> the `ARG` with the closest MLflow 3.x release.

---

## Step 5: Create the Docker Compose file

Create `/opt/mlflow-cloud/docker-compose.yml`:

```yaml
services:
  postgres:
    image: postgres:16-alpine
    restart: unless-stopped
    environment:
      POSTGRES_USER: mlflow
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: mlflow
    volumes:
      - pgdata:/var/lib/postgresql/data
    networks:
      - mlflow

  mlflow:
    build:
      context: ./mlflow-server
      args:
        MLFLOW_VERSION: ${MLFLOW_VERSION}
    restart: unless-stopped
    environment:
      MLFLOW_TRACKING_URI: postgresql://mlflow:${POSTGRES_PASSWORD}@postgres/mlflow
      MLFLOW_ARTIFACT_ROOT: s3://${R2_BUCKET}/
      MLFLOW_S3_ENDPOINT_URL: ${R2_ENDPOINT_URL}
      AWS_ACCESS_KEY_ID: ${R2_ACCESS_KEY_ID}
      AWS_SECRET_ACCESS_KEY: ${R2_SECRET_ACCESS_KEY}
      AWS_REGION: auto
    depends_on:
      - postgres
    networks:
      - mlflow

  cloudflared:
    image: cloudflare/cloudflared:latest
    restart: unless-stopped
    command: tunnel run
    environment:
      TUNNEL_TOKEN: ${TUNNEL_TOKEN}
    networks:
      - mlflow

volumes:
  pgdata:

networks:
  mlflow:
```

---

## Step 6: Create the VPS environment file

Create the VPS environment file `/opt/mlflow-cloud/.env`. It is separate from
the repo-root `.env` in Step 11.

```bash
# MLflow version: match pyproject.toml
MLFLOW_VERSION=3.18.0

# Postgres
POSTGRES_PASSWORD=<long-random-password>

# Cloudflare R2
R2_BUCKET=citef-mlflow-artifacts
R2_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com
R2_ACCESS_KEY_ID=<r2-access-key-id>
R2_SECRET_ACCESS_KEY=<r2-secret-access-key>

# Cloudflare Tunnel token (from Zero Trust dashboard)
TUNNEL_TOKEN=<tunnel-token>
```

Protect it:

```bash
chmod 600 /opt/mlflow-cloud/.env
```

The VPS file holds the server settings. Client credentials go in the repo-root
`.env`.

---

## Step 7: Create the Cloudflare R2 bucket

1. Open the Cloudflare dashboard, then **R2**.
2. Click **Create bucket**.
3. Name it `citef-mlflow-artifacts` or another name of your choice.
4. Open **R2**, then **Manage R2 API Tokens**.
5. Create a token with **Object Read & Write** permissions.
6. Copy the **Access Key ID** and **Secret Access Key** into
   `/opt/mlflow-cloud/.env`.
7. Copy your **Account ID** for the endpoint URL:
   `https://<account-id>.r2.cloudflarestorage.com`.

---

## Step 8: Create the Cloudflare Tunnel

1. Open Cloudflare Zero Trust, then **Networks**, then **Tunnels**.
2. Click **Create a tunnel**, then choose **Cloudflared**.
3. Give it a name such as `mlflow`.
4. Choose **Docker** as the connector.
5. Copy the token, a long string, into `/opt/mlflow-cloud/.env` as
   `TUNNEL_TOKEN`.
6. Add a **Public Hostname**:
   - Subdomain: `mlflow` (or any subdomain you want)
   - Domain: your Cloudflare-managed domain
   - Service type: **HTTP**
   - URL: `http://mlflow:5000`
7. Save.

Because `cloudflared` is on the same Docker network as the MLflow container, it
can reach it by the service name `mlflow` on port 5000.

---

## Step 8b: Protect the hostname with Cloudflare Access

The tunnel gives you HTTPS, not authentication. Add a Cloudflare Access
application so only your identity and a service token can reach MLflow. Open
Zero Trust, then **Access**, then **Applications**.

1. Click **Add an application**, then **Self-hosted**.
2. Set the application domain to `mlflow.yourdomain.com`.
3. Add two policies:
   - An **Allow** policy for your own email, for browser and UI access.
   - A **Service Auth** policy for the service token you create next.
4. Save.

Open Zero Trust, then **Access**, then **Service Auth**, then **Service
Tokens**, and create a token named `modal-mlflow`. Copy the **Client ID** and
the **Client Secret**. The secret is shown once. They become
`CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` in the client environment,
which Step 11 covers.

API requests must then send both headers:

```
CF-Access-Client-Id: <client-id>
CF-Access-Client-Secret: <client-secret>
```

The CF Access runtime hook attaches them to every MLflow tracking request.
MLflow basic auth is disabled for now, so Cloudflare Access is the gate.

Code: src/neurogen/runtime/mlflow_cf_access.py,
src/neurogen/config/credentials.py

---

## Step 9: Start the server

On the VPS:

```bash
cd /opt/mlflow-cloud
docker compose up -d --build
```

Check logs:

```bash
docker compose logs -f mlflow
docker compose logs -f cloudflared
```

Wait ~30 seconds, then test from your local machine:

```bash
curl https://mlflow.yourdomain.com/api/2.0/mlflow/experiments/list \
  -H "CF-Access-Client-Id: <client-id>" \
  -H "CF-Access-Client-Secret: <client-secret>"
```

You should get a JSON response with an empty experiment list. Without the two
headers Cloudflare Access returns a login page or a 403; that is the gate
working.

Open `https://mlflow.yourdomain.com` in a browser. Cloudflare prompts for the
email you allowed in Step 8b, then you should see the MLflow UI.

---

## Step 10: Configure neurogen

In your project, edit `config.toml`. The MLflow server keeps metadata on the
VPS; `artifact_uri` decides where checkpoints and mirrored small artifacts go.

```toml
[env]
tracking_uri = "https://mlflow.yourdomain.com"
artifact_uri = "s3://citef-mlflow-artifacts/neurogen"

[source.s3]
endpoint_url = "https://<account-id>.r2.cloudflarestorage.com"
region = "auto"
path_style = true
staging_dir = "/workspace/data-staging"
```

`artifact_uri = "mlflow://"` keeps artifacts in the MLflow server's artifact
root, which Step 5 sets to R2. `artifact_uri = "s3://..."` writes checkpoints
and mirrored small artifacts directly to R2, while MLflow still tracks runs and
serves metadata. Direct S3 needs the standard AWS credential variables in the
process that runs train or eval. `[source.s3]` also stages `s3://` dataset
locations; credentials never go in `config.toml`.

A rented container can receive the same `[env]`, `[source]`, and
`[runtime.modal]` tables as one document instead of a project file:

```console
neurogen --settings s3://my-config/config.toml -e neurogen:rhlm train -s smoke
```

`--settings` accepts a local path, `file://`, `http(s)://`, `s3://`, or
`mlflow://<run_id>/<artifact_path>` and replaces the project `config.toml`.
`--tracking-uri` or `MLFLOW_TRACKING_URI` is resolved before an `mlflow://`
settings source, which fails without one.

---

## Step 11: Configure Modal secrets

So Modal containers can log to your MLflow server and upload artifacts to R2,
create these secrets in Modal:

```bash
modal secret create mlflow-creds \
  MLFLOW_TRACKING_URI=https://mlflow.yourdomain.com \
  CF_ACCESS_CLIENT_ID=<service-token-client-id> \
  CF_ACCESS_CLIENT_SECRET=<service-token-client-secret> \
  AWS_ACCESS_KEY_ID=<r2-access-key-id> \
  AWS_SECRET_ACCESS_KEY=<r2-secret-access-key> \
  MLFLOW_S3_ENDPOINT_URL=https://<account-id>.r2.cloudflarestorage.com
```

For local runs, put the same `CF_ACCESS_CLIENT_ID` and
`CF_ACCESS_CLIENT_SECRET` in the gitignored repo-root `.env`. The credentials
loader reads that file, and the CF Access runtime hook sends the headers.

Modal attaches the repo-root `.env` as well when the file exists. The Cloudflare
Access service token can therefore live only there, with no Modal secret. When
`artifact_uri` is `s3://`, the AWS credential variables in this secret are what
`S3ArtifactProcessor` reads. The endpoint comes from `[source.s3].endpoint_url`,
not from `MLFLOW_S3_ENDPOINT_URL`.

Code: src/neurogen/config/credentials.py,
src/neurogen/runtime/mlflow_cf_access.py

MLflow basic auth is off. `neurogen.config.credentials.disable_mlflow_basic_auth()`
scrubs `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` even when a
stale secret carries them, so Cloudflare Access is the only client-side gate.
Re-enabling basic auth is a one-line change there.

Reference the secret in `config.toml` under `[runtime.modal]`; the Modal
runtime attaches each named secret to the training container:

```toml
[runtime.modal]
secrets = ["mlflow-creds"]
```

---

## Step 12: Verify end-to-end

### Local test

Run a local training smoke test:

```bash
neurogen train -s smoke --no-gpu
```

Check the MLflow UI. You should see a new run under the experiment, and the
checkpoint should appear in your R2 bucket.

### Modal test

The dataset the experiment reads must already exist on the staged volume. Run
the preprocess step for that experiment once before the Modal run. See
[apps.md#preprocess](apps.md#preprocess) for the flags and
[training.md](training.md) for the train pipeline.

Run a Modal training smoke test:

```bash
neurogen -e neurogen:rhlm train -s smoke --runtime modal
```

The spawned job should log metrics to the same MLflow server, and checkpoints
should land in R2.

### Check R2

In the Cloudflare dashboard, open **R2**, then `citef-mlflow-artifacts`. An
MLflow artifact root shows paths like
`<experiment-id>/<run-id>/artifacts/...`. A direct `artifact_uri = "s3://..."`
run writes `<artifact-prefix>/<experiment-id>/<run-id>/<name>`.

---

## Step 13: Back up small files locally

For small artifacts (eval exports, small checkpoints), download them into your
mutagen-synced Dropbox folder.

### Option A: MLflow CLI

```bash
mlflow artifacts download \
  -r <run-id> \
  -d ~/Dropbox/citef-mlflow-backups/<run-id>
```

### Option B: rclone sync (recommended for automation)

Install `rclone` locally and configure an R2 remote:

```bash
rclone config
# Choose s3, provider Cloudflare, endpoint from R2, access key, secret key
```

Sync all artifacts down:

```bash
rclone sync r2:citef-mlflow-artifacts ~/Dropbox/citef-mlflow-backups
```

You can run this manually or schedule it with cron.

---

## Large models and future considerations

For multi-billion-parameter models, checkpoints can be tens to hundreds of
gigabytes. R2 remains a good home for three reasons.

- Storage is cheap (~$0.015/GB/month).
- There are **no egress fees** from R2.
- It is S3-compatible, so both MLflow and the S3 artifact processor can use it.

`MLflowArtifactProcessor` has a byte limit and declines checkpoint-sized
objects above it. The default is 100 MiB; the builtin experiments raise it to
512 MiB. A checkpoint larger than the experiment's limit is not mirrored to
MLflow. To keep large checkpoints durable, set
`artifact_uri = "s3://<bucket>[/<prefix>]"` rather than `mlflow://`. The S3
processor saves each checkpoint locally first, uploads it, and keeps a per-run
local cache under `local_cache_bytes`, 20 GiB by default. An experiment that
deliberately wants MLflow checkpoints must raise `max_object_bytes` in its
processor construction.

With small models, the MLflow artifact root on R2 remains the simplest path.

---

## Troubleshooting

### `curl` to the MLflow URL fails

- Check that `cloudflared` is running: `docker compose logs cloudflared`
- Check that the public hostname in the Cloudflare dashboard points to
  `http://mlflow:5000` and that the tunnel status shows **Healthy**.
- Check the MLflow container logs: `docker compose logs mlflow`

### Artifacts fail to upload to R2

- For the MLflow artifact root, verify `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`,
  and `R2_SECRET_ACCESS_KEY`, and that `MLFLOW_ARTIFACT_ROOT` names the bucket.
- For a direct `artifact_uri = "s3://..."`, verify
  `[source.s3].endpoint_url`, the bucket in the URI, and that the running
  process has `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.
- Ensure the R2 token has **Object Read & Write** permission.

### MLflow UI shows runs but no artifacts

- With `artifact_uri = "s3://..."`, checkpoints and mirrored small artifacts
  live in R2 under `<artifact-prefix>/<experiment-id>/<run-id>/`, not in the
  MLflow artifact root. This is expected.
- With `artifact_uri = "mlflow://"`, confirm `MLFLOW_ARTIFACT_ROOT` is set to
  `s3://citef-mlflow-artifacts/`.
- Check R2 directly in the Cloudflare dashboard to confirm the upload path.

### Database errors

- Ensure the Postgres container is healthy: `docker compose ps`
- Check the password in `.env` matches between `postgres` and `mlflow` services.

---

## Cost estimate

| Item | Approximate monthly cost |
|---|---|
| VPS (Hetzner CX21 or DO $6 droplet) | ~$6 |
| Cloudflare Tunnel + DNS | Free |
| R2 storage for small models | ~$0.05 to $0.50 |
| **Total** | **~$6 to $7/month** |

For large checkpoints, add ~$0.015 per GB stored per month.
