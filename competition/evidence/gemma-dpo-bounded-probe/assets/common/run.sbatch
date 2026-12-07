#!/bin/bash
#SBATCH --account=coc
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:40:00
#SBATCH --job-name=halo-prep

set -euo pipefail
umask 077
stage=$(realpath "${1:?staged experiment directory}")
plan=${2:?plan filename}
image=${3:?image registry reference pinned by digest}
commit=${4:?full baseline Halo commit}
candidate=${5:-$commit}
image_format=${6:-sandbox}
: "${SLURM_JOB_ID:?run this script in a Slurm allocation}"
[[ "$image" =~ ^[a-zA-Z0-9./_-]+@sha256:[0-9a-f]{64}$ ]]
[[ "$commit" =~ ^[0-9a-f]{40}$ && "$candidate" =~ ^[0-9a-f]{40}$ ]]
[[ "$plan" =~ ^[a-zA-Z0-9_.-]+\.json$ && -f "$stage/plans/$plan" ]]
[[ "$image_format" == sif || "$image_format" == sandbox ]]
IFS=, read -r -a cuda_devices <<< "${CUDA_VISIBLE_DEVICES:?allocated GPUs are required}"
out="$stage/results/$SLURM_JOB_ID"
mkdir "$out"
printf 'cluster=%s\njob_id=%s\nnodes=%s\ncpus_per_task=%s\nmemory_per_node=%s\n' \
  "${SLURM_CLUSTER_NAME:-pace-ice}" "$SLURM_JOB_ID" "$SLURM_JOB_NUM_NODES" \
  "${SLURM_CPUS_PER_TASK:-1}" "${SLURM_MEM_PER_NODE:-}" > "$out/allocation.txt"
node=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/halo-prep-${SLURM_JOB_ID}.XXXXXX")
samplers=()
cleanup() {
  for sampler in "${samplers[@]}"; do
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
  done
  rm -rf -- "$node"
}
trap cleanup EXIT

[[ $(df -PB1 "$node" | awk 'END {print $4}') -ge 90000000000 ]] || { df -h "$node"; exit 1; }
df -h "$node" "$out" > "$out/disk.txt"
free -h > "$out/host-memory.txt"
inventory=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
mapfile -t devices <<< "$inventory"
[[ -n "$inventory" && ${#devices[@]} -eq ${#cuda_devices[@]} ]]
runtime_mask="$CUDA_VISIBLE_DEVICES"
if [[ "$runtime_mask" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  runtime_mask=$(IFS=,; printf '%s' "${devices[*]}")
fi
printf 'slurm_physical=%s\ncuda_visible=%s\ncontainer_mask=%s\n%s\n' \
  "${SLURM_JOB_GPUS:-}" "$CUDA_VISIBLE_DEVICES" "$runtime_mask" "$inventory" > "$out/gpu-assignment.txt"
for device in "${devices[@]}"; do
  nvidia-smi -i "$device" >> "$out/nvidia-smi.txt"
  nvidia-smi -i "$device" --query-gpu=name,pci.device_id,memory.total,driver_version \
    --format=csv,noheader,nounits >> "$out/hardware.csv"
  nvidia-smi -i "$device" --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk '$1 > 512 {exit 1}'
done
sort -o "$out/hardware.csv" "$out/hardware.csv"
nvidia-smi topo -m > "$out/topology.txt"
printf 'image=%s\nbaseline=%s\ncandidate=%s\nimage_format=%s\n' "$image" "$commit" "$candidate" "$image_format" > "$out/pins.txt"
cp "$stage/plans/$plan" "$out/plan.json"
factorial=$(python3 - "$out/plan.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    refs = json.load(stream).get("factorial", {})
print(refs.get("first", "none"), refs.get("second", "none"))
PY
)
read -r first second <<< "$factorial"
if [[ "$first" != none || "$second" != none ]]; then
  [[ "$first" =~ ^[0-9a-f]{40}$ && "$second" =~ ^[0-9a-f]{40}$ ]]
  printf 'first=%s\nsecond=%s\n' "$first" "$second" >> "$out/pins.txt"
fi
cp "$stage/runner.py" "$node/runner.py"
sha256sum "$stage/ice/micromamba" "$node/runner.py" "$out/plan.json" "$stage/ice/run.sbatch" > "$out/input-sha256.txt"
if [[ -d "$stage/assets" ]]; then
  find "$stage/assets" -type f -print0 | sort -z | xargs -0 -r sha256sum >> "$out/input-sha256.txt"
fi

mkdir "$node/tmp" "$node/cache" "$node/input" "$node/arms"
export TMPDIR="$node/tmp"
export MAMBA_ROOT_PREFIX="$node/mamba"
export APPTAINER_CACHEDIR="$node/apptainer-cache"
export APPTAINER_TMPDIR="$node/tmp"
root="$(realpath "$HOME/scratch")/halo-competition-prep-20261130"
runtime_cache="$root/cache/apptainer-1.5.4"
# Micromamba does not register a disposable skeleton prefix in the user home.
runtime_prefix="$node/skeleton_apptainer-runtime"
runtime_install=("$stage/ice/micromamba" create -y -p "$runtime_prefix")
if [[ -s "$runtime_cache/packages.tsv" && -s "$runtime_cache/sha256.txt" ]]; then
  (cd "$runtime_cache" && sha256sum --quiet --check sha256.txt)
  {
    printf '@EXPLICIT\n'
    while IFS=$'\t' read -r package md5 _; do
      printf 'file://%s/%s#%s\n' "$runtime_cache" "$package" "$md5"
    done < "$runtime_cache/packages.tsv"
  } > "$node/runtime-lock.txt"
  runtime_install+=(--offline --file "$node/runtime-lock.txt")
else
  runtime_install+=(-c conda-forge apptainer=1.5.4)
fi
echo "$(date -Is) installing Apptainer"
"${runtime_install[@]}" > "$out/apptainer-install.log" 2>&1 || {
  tail -n 60 "$out/apptainer-install.log" >&2
  exit 1
}
"$stage/ice/micromamba" list -p "$runtime_prefix" --json > "$out/apptainer-packages.json"
apptainer="$runtime_prefix/bin/apptainer"
export PATH="$(dirname "$apptainer"):$PATH"
echo "$(date -Is) pulling pinned Halo image"
if [[ "$image_format" == sandbox ]]; then
  runtime_image="$node/halo-rootfs"
  "$apptainer" build --sandbox --disable-cache "$runtime_image" "docker://$image"
else
  runtime_image="$node/halo.sif"
  pin=${image##*@sha256:}
  cached="$root/cache/images/$pin.sif"
  if [[ -s "$cached" && -s "$cached.sha256" ]]; then
    echo "$(date -Is) copying cached pinned SIF"
    cp "$cached" "$runtime_image"
    printf '%s  %s
' "$(cut -d' ' -f1 "$cached.sha256")" "$runtime_image" | sha256sum --check
    cp "$cached.sha256" "$out/image-sif.sha256"
  else
    "$apptainer" pull --disable-cache "$runtime_image" "docker://$image"
  fi
fi

git init -q "$node/git"
for ref in "$commit" "$candidate" "$first" "$second"; do
  if [[ "$ref" == none ]]; then continue; fi
  if git -C "$node/git" cat-file -e "$ref^{commit}" 2>/dev/null; then continue; fi
  if [[ -f "$stage/inputs/$ref.bundle" ]]; then
    if ! git -C "$node/git" bundle verify "$stage/inputs/$ref.bundle" >/dev/null 2>&1; then
      echo "Fetching pinned baseline history required by the candidate bundle"
      git -C "$node/git" fetch -q --depth=64 https://github.com/whitecircle/halo.git "$commit"
    fi
    git -C "$node/git" fetch -q "$stage/inputs/$ref.bundle" "refs/heads/experiment-$ref"
  else
    git -C "$node/git" fetch -q --depth=1 https://github.com/whitecircle/halo.git "$ref"
  fi
  [[ $(git -C "$node/git" rev-parse FETCH_HEAD) == "$ref" ]]
done
mkdir "$node/arms/baseline" "$node/arms/candidate"
git -C "$node/git" archive "$commit" | tar -x -C "$node/arms/baseline"
git -C "$node/git" archive "$candidate" | tar -x -C "$node/arms/candidate"
if [[ "$first" != none ]]; then
  mkdir "$node/arms/first" "$node/arms/second"
  git -C "$node/git" archive "$first" | tar -x -C "$node/arms/first"
  git -C "$node/git" archive "$second" | tar -x -C "$node/arms/second"
fi

export APPTAINERENV_CUDA_VISIBLE_DEVICES="$runtime_mask"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export APPTAINERENV_HF_HOME=/pilot/cache/hf
export APPTAINERENV_HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_HALO_DATA_ROOT=/pilot/cache/halo-data
export APPTAINERENV_TMPDIR=/pilot/tmp
run=("$apptainer" exec --nv --cleanenv --no-home --bind "$node:/pilot" --bind "$out:/results")
if [[ -d "$stage/assets" ]]; then run+=(--bind "$stage/assets:/assets:ro"); fi
run+=(--pwd /pilot "$runtime_image")

echo "$(date -Is) running Halo experiment"
for device in "${devices[@]}"; do
  nvidia-smi -i "$device" --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,clocks.sm \
    --format=csv --loop-ms=250 > "$out/gpu-$device-samples.csv" &
  samplers+=("$!")
done
"${run[@]}" python /pilot/runner.py /results/plan.json /results "$commit" "$candidate"
