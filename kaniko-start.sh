#!/busybox/sh
set -eu
exec /kaniko/executor \
  --context=/workspace/ltx-build-context \
  --dockerfile=/workspace/ltx-build-context/Dockerfile \
  --destination=docker.io/fxdove/ltx-2.3-runpod:0.1.0 \
  --custom-platform=linux/amd64 \
  --cache=false \
  --cleanup \
  --image-download-retry=3 \
  --push-retry=3 \
  --digest-file=/workspace/ltx-image-digest.txt
