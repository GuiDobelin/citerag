{{/* Chart name, truncated to the 63 characters Kubernetes allows in names. */}}
{{- define "citerag.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/* Fully qualified app name: the release name, plus the chart name unless it already has it. */}}
{{- define "citerag.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "citerag.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "citerag.labels" -}}
helm.sh/chart: {{ include "citerag.chart" . }}
{{ include "citerag.selectorLabels" . }}
app.kubernetes.io/version: {{ .Values.image.tag | default .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "citerag.selectorLabels" -}}
app.kubernetes.io/name: {{ include "citerag.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "citerag.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "citerag.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/* Name of the Secret holding the API keys, or "" when there is none. */}}
{{- define "citerag.secretName" -}}
{{- if .Values.existingSecret }}
{{- .Values.existingSecret }}
{{- else if or .Values.secrets.anthropicApiKey .Values.secrets.apiKeys }}
{{- include "citerag.fullname" . }}
{{- end }}
{{- end }}

{{/* Whether the memory store gets the chart's own PersistentVolumeClaim. */}}
{{- define "citerag.createClaim" -}}
{{- if and (eq .Values.store "memory") .Values.persistence.enabled (not .Values.persistence.existingClaim) }}true{{ end }}
{{- end }}

{{/* Variables the chart sets itself; extraEnv may not override them. */}}
{{- define "citerag.managedEnv" -}}
{{- list "CITERAG_STORE" "CITERAG_DATA_DIR" "CITERAG_QDRANT_URL" "CITERAG_QDRANT_COLLECTION" "ANTHROPIC_API_KEY" "CITERAG_API_KEYS" | toJson }}
{{- end }}

{{/* Fail rendering on values that would deploy a broken or data-losing release. */}}
{{- define "citerag.validate" -}}
{{- if not (has .Values.store (list "memory" "qdrant")) }}
{{- fail (printf "store must be \"memory\" or \"qdrant\", got %q" (toString .Values.store)) }}
{{- end }}
{{- if and (eq .Values.store "memory") (gt (int .Values.replicaCount) 1) }}
{{- fail (printf "replicaCount is %d, but the memory store only supports one replica: each pod would keep its own copy of the index. Set store=qdrant and qdrant.url to run several replicas." (int .Values.replicaCount)) }}
{{- end }}
{{- if and (eq .Values.store "qdrant") (not .Values.qdrant.url) }}
{{- fail "store=qdrant needs qdrant.url, for example http://qdrant.qdrant.svc.cluster.local:6333" }}
{{- end }}
{{- if and .Values.existingSecret (or .Values.secrets.anthropicApiKey .Values.secrets.apiKeys) }}
{{- fail "set either existingSecret or secrets.anthropicApiKey/secrets.apiKeys, not both: with existingSecret the inline secrets would be ignored" }}
{{- end }}
{{- if and (not .Values.existingSecret) .Values.secrets.anthropicApiKey (not .Values.secretKeys.anthropicApiKey) }}
{{- fail "secrets.anthropicApiKey needs secretKeys.anthropicApiKey, the key name in the Secret" }}
{{- end }}
{{- if and (not .Values.existingSecret) .Values.secrets.apiKeys (not .Values.secretKeys.apiKeys) }}
{{- fail "secrets.apiKeys needs secretKeys.apiKeys, the key name in the Secret" }}
{{- end }}
{{- $managed := include "citerag.managedEnv" . | fromJsonArray }}
{{- range .Values.extraEnv }}
{{- if has .name $managed }}
{{- fail (printf "extraEnv may not set %s: the chart manages it (see store, qdrant, secrets and existingSecret in values.yaml)" .name) }}
{{- end }}
{{- end }}
{{- end }}
