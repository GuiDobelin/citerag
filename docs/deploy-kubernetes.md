# Deploy on Kubernetes (Helm)

The chart in [`charts/citerag`](https://github.com/GuiDobelin/citerag/tree/main/charts/citerag)
deploys the API as a Deployment with a Service, an optional Ingress, a
PersistentVolumeClaim for the file-backed `memory` store, and a Secret (or a
Secret you manage) for the API keys. Pods run as a non-root user with all
capabilities dropped, and `/health` backs the startup, liveness and readiness
probes.

## Prerequisites

- Helm 3 or 4 and a cluster you can deploy to.
- The citerag image in a registry the cluster can pull from. There is no public
  image yet, so build the repository's `Dockerfile` and push it:

    ```sh
    docker build -t registry.example.com/citerag:0.9.2 .
    docker push registry.example.com/citerag:0.9.2
    ```

    The image tag defaults to the chart's `appVersion` (the citerag version).
    For a local cluster, `kind load docker-image` or `minikube image load` also
    works with the default `image.repository: citerag`.

- `ANTHROPIC_API_KEY` for Claude answers, or `CITERAG_GENERATOR=extractive` to
  run without an LLM.
- A `CITERAG_API_KEYS` entry from `citerag keygen`. Without one, anyone who can
  reach the service can read and change the documents.

## Install

Keep the keys in a Secret you create, so they never pass through Helm values:

```sh
kubectl create secret generic citerag-secrets \
  --from-literal=ANTHROPIC_API_KEY="<your Anthropic key>" \
  --from-literal=CITERAG_API_KEYS="default:sha256:<hash from citerag keygen>"

helm install citerag ./charts/citerag \
  --set image.repository=registry.example.com/citerag \
  --set existingSecret=citerag-secrets
```

The pod does not start until that Secret has both keys, so a typo in its name
can't leave the API running without authentication. Rename the keys with
`secretKeys.anthropicApiKey` and `secretKeys.apiKeys`, or set one to `""` to
not read it (for example with `CITERAG_GENERATOR=extractive`). Alternatively set
`secrets.anthropicApiKey` and `secrets.apiKeys`, and the chart creates the
Secret and restarts the pods when it changes; pass them with `--set` or a
values file kept out of git; `existingSecret` and `secrets.*` can't be combined. Then check the release:

```sh
kubectl port-forward svc/citerag 8000:8000
curl -fsS http://localhost:8000/health
```

The first start loads the embedding model, so the pod can take a minute to
become ready; the startup probe allows about five minutes.

## Settings

Any [setting](configuration.md) goes in `extraEnv`, as Kubernetes `EnvVar`
entries (so `valueFrom` works too):

```yaml
extraEnv:
  - name: CITERAG_TOP_K
    value: "8"
  - name: CITERAG_LOG_FORMAT
    value: json
```

The chart sets `CITERAG_STORE`, `CITERAG_DATA_DIR`, `CITERAG_QDRANT_URL`,
`CITERAG_QDRANT_COLLECTION`, `ANTHROPIC_API_KEY` and `CITERAG_API_KEYS` from its
own values (`store`, `qdrant`, `secrets`, `existingSecret`), and refuses them
in `extraEnv`. To expose the API, enable the Ingress:

```yaml
ingress:
  enabled: true
  className: nginx
  hosts:
    - host: citerag.example.com
      paths:
        - path: /
          pathType: Prefix
  tls:
    - secretName: citerag-tls
      hosts:
        - citerag.example.com
```

Streaming answers use server-sent events, so turn off response buffering in
your ingress controller for `/query/stream` (for ingress-nginx, the
`nginx.ingress.kubernetes.io/proxy-buffering: "off"` annotation).

`resources` starts at a 768 MiB request and a 2 GiB memory limit for the
default embedding model; raise it for larger models or a reranker.

## Storage and scaling

With the default `store: memory`, the index lives in files under `/data` on a
1 GiB PersistentVolumeClaim (`persistence.size`, `persistence.storageClass`, or
`persistence.existingClaim` to reuse one). The claim is kept when the release
is uninstalled; delete it with `kubectl delete pvc` when you no longer need the
data. The memory store belongs to one process, so the Deployment uses the
`Recreate` strategy and the chart refuses `replicaCount` above 1:

```text
replicaCount is 2, but the memory store only supports one replica: each pod would keep
its own copy of the index. Set store=qdrant and qdrant.url to run several replicas.
```

To run several replicas, use an external Qdrant (1.16 or newer):

```yaml
replicaCount: 3
store: qdrant
qdrant:
  url: http://qdrant.qdrant.svc.cluster.local:6333
service:
  sessionAffinity: ClientIP
```

No volume is mounted then. Background ingestion jobs stay in the memory of the
replica that accepted them, so `sessionAffinity: ClientIP` keeps a client's
`GET /jobs/{job_id}` polls on the same pod (behind an Ingress, use the
controller's sticky sessions instead). citerag does not send a Qdrant API key
yet, so use a Qdrant that is only reachable from inside the cluster. Metrics
are per process, so scrape every pod (see [Observability](observability.md)).

## Values

The full list, with comments, is in
[`values.yaml`](https://github.com/GuiDobelin/citerag/blob/main/charts/citerag/values.yaml).
The most used ones:

| Value | Default | Description |
|---|---|---|
| `image.repository` / `image.tag` | `citerag` / chart `appVersion` | Image to run |
| `replicaCount` | `1` | Pods; above 1 needs `store: qdrant` |
| `store` | `memory` | `memory` (files on a volume) or `qdrant` |
| `qdrant.url` / `qdrant.collection` | `""` / `citerag` | External Qdrant |
| `existingSecret` | `""` | Secret with `ANTHROPIC_API_KEY` and `CITERAG_API_KEYS` |
| `secrets.anthropicApiKey` / `secrets.apiKeys` | `""` | Values for a chart-made Secret |
| `extraEnv` | `[]` | Other settings, as `EnvVar` entries |
| `persistence.enabled` / `persistence.size` | `true` / `1Gi` | Volume for the memory store |
| `service.sessionAffinity` | `None` | `ClientIP` for job polling with several replicas |
| `ingress.enabled` | `false` | Create an Ingress |
| `resources` | 768Mi request, 2Gi limit | Container resources |
