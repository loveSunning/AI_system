#!/usr/bin/env bash
set -Eeuo pipefail

default_project=/data01/vic/workspace/tianshu/AI_system
default_image='dev-community-acr-registry.cn-shanghai.cr.aliyuncs.com/dev-community/vllm-iluvatar:0.31.0_py3.12-corex.5.0.1-ubuntu24.04-x86_64'

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
usage() {
  echo "Usage: bash $0 [--dry-run] [--image IMAGE] [privileged|exact] [command ...]"
  echo "Default image: $default_image"
  echo "Default: privileged (all host devices). Use exact to restrict GPU access."
  echo "Host project: $default_project (override with HOST_PROJECT_DIR). See ../doc/corex-5.0.1.md."
}

preview=0
cli_image=
while (( $# )); do
  case "$1" in
    --dry-run) preview=1 ;;
    --image|--image=*)
      if [[ $1 == --image ]]; then
        shift
        cli_image=${1:-}
      else
        cli_image=${1#--image=}
      fi
      [[ -n $cli_image && $cli_image != -* ]] || die "--image requires an image reference"
      ;;
    *) break ;;
  esac
  shift
done
mode=${1:-privileged}
if (( $# )); then shift; fi
case "$mode" in
  -h|--help) usage; exit 0 ;;
  exact|privileged) ;;
  *) usage >&2; exit 2 ;;
esac

script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
env_file=${ENV_FILE:-$script_dir/.env}
if [[ -f $env_file ]]; then
  # Only source a trusted host-side config, never the old service's .env.
  # shellcheck disable=SC1090
  source "$env_file"
elif [[ -n ${ENV_FILE:-} ]]; then
  die "Missing ENV_FILE: $env_file"
fi

project=${HOST_PROJECT_DIR:-$default_project}
[[ -d $project ]] || die "Missing host directory: $project. Set HOST_PROJECT_DIR to an existing project directory."
project=$(cd -- "$project" && pwd -P)
work=${CONTAINER_PROJECT_DIR:-/workspace/AI_system}
[[ $work == /* && $work != / && $work != *:* && $project != *:* ]] || die "Invalid bind mount path"
name=${CONTAINER_NAME:-corex501_qwen}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "Invalid container name"
image=${COREX_IMAGE:-$default_image}
if [[ $mode == exact ]]; then
  image=${EXACT_IMAGE:-$image}
else
  image=${PRIVILEGED_IMAGE:-$image}
fi
image=${cli_image:-$image}
[[ $image != -* && $image != *[[:space:]]* ]] || die "Invalid image"

args=(--name "$name" --restart unless-stopped --shm-size=32g --pid=host
      -p 7501-7599:7501-7599 -v "$project:$work" -w "$work")
ports=(TEXT_GENERATION_PORT TEXT_EMBEDDING_PORT TEXT_RERANKER_PORT
       VL_GENERATION_PORT VL_EMBEDDING_PORT VL_RERANKER_PORT)
declare -A seen=()
for i in "${!ports[@]}"; do
  key=${ports[i]}
  port=${!key:-$((7501+i))}
  [[ $port =~ ^75[0-9]{2}$ && $port != 7500 ]] || die "$key must be 7501-7599"
  [[ ! ${seen[$port]+x} ]] || die "Duplicate port $port"
  seen[$port]=1
  args+=(-e "$key=$port")
done

if [[ $mode == exact ]]; then
  ids=${GPU_DEVICE_IDS:-0,1}
  [[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || die "Use GPU_DEVICE_IDS=0,1 or a single ID"
  IFS=, read -ra gpu_ids <<<"$ids"
  devices=(/dev/itrctl)
  for id in "${gpu_ids[@]}"; do
    [[ $id =~ ^(0|[1-9][0-9]*)$ && ! ${seen[gpu$id]+x} ]] || die "Invalid or duplicate GPU $id"
    seen[gpu$id]=1
    devices+=("/dev/iluvatar$id")
  done
  for dev in "${devices[@]}"; do
    (( preview )) || [[ -c $dev ]] || die "Missing device: $dev"
    args+=(--device="$dev:$dev")
  done
  args+=(-v /usr/src:/usr/src:ro -v /lib/modules:/lib/modules:ro)
else
  echo "WARNING: privileged mode exposes all host devices; GPU_DEVICE_IDS does not isolate them." >&2
  args+=(--privileged --cap-add=ALL -v /dev:/dev -v /usr/src:/usr/src -v /lib/modules:/lib/modules)
fi

# Host driver mode per vllm-iluvatar installation guide.
for f in /usr/local/corex/lib64/{libcuda.so,libcuda.so.1,libixml.so} /usr/local/corex/bin/ixsmi; do
  (( preview )) || [[ -f $f ]] || die "Missing host driver file: $f"
  args+=(-v "$f:$f:ro")
done

# Keep the container idle regardless of the image entrypoint.
args+=(--entrypoint /bin/sleep)
signature=$(printf '%s\0' "${args[@]}" "$image" | sha256sum)
label=ai_system.corex501.config
run=(run -d "${args[@]}" --label "$label=${signature%% *}" "$image" infinity)
session=(exec -i)
if [[ -t 0 && -t 1 ]]; then session+=(-t); fi
if (( $# == 0 )); then set -- bash; fi
session+=(-w "$work" "$name" "$@")
if (( preview )); then
  printf '%q ' docker "${run[@]}"; printf '\n'
  printf '%q ' docker "${session[@]}"; printf '\n'
  exit 0
fi

if [[ $image == "$default_image" && $(uname -m) != x86_64 ]]; then
  die "The default image requires x86_64"
fi
command -v docker >/dev/null || die "Docker CLI missing"
engine=(docker)
if (( EUID != 0 )) && ! docker info >/dev/null 2>&1; then
  command -v sudo >/dev/null || die "Docker unavailable and sudo missing"
  engine=(sudo docker)
fi
"${engine[@]}" info >/dev/null
mkdir -p -- "$project/models"
if "${engine[@]}" container inspect "$name" >/dev/null 2>&1; then
  state=$("${engine[@]}" container inspect --format \
    "{{index .Config.Labels \"$label\"}} {{.Image}} {{.State.Running}}" "$name")
  read -r previous image_id running <<<"$state"
  [[ $previous == "${signature%% *}" ]] || die "Existing $name has a different configuration. Use a different CONTAINER_NAME."
  current_id=$("${engine[@]}" image inspect --format '{{.Id}}' "$image")
  [[ $image_id == "$current_id" ]] || die "Image changed. Use a different CONTAINER_NAME."
  if [[ $running != true ]]; then "${engine[@]}" start "$name" >/dev/null; fi
else
  "${engine[@]}" "${run[@]}" >/dev/null
fi
echo "Container $name is running. Exiting this session does not stop it."
exec "${engine[@]}" "${session[@]}"
