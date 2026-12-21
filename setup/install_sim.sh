#!/usr/bin/env bash
# Install in an isolated conda prefix. Use the pinned upstream install functions
# without its system, global conda, ToS, nested git checkout or activation steps.
set -eo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Requires Linux x86_64"; exit 1; }
[[ "$ROBOICL_SIM_PYTHON" == "$PWD/work/sim/bin/python" ]] || { echo "Refusing to overwrite external environment. Use ./lab doctor"; exit 1; }
[[ "${OMNI_KIT_ACCEPT_EULA:-}" == YES ]] || { echo "Review NVIDIA Isaac Sim terms first. Set OMNI_KIT_ACCEPT_EULA=YES only if accepted."; exit 1; }
for cmd in conda nvidia-smi nvcc git cmake ffmpeg vulkaninfo; do command -v "$cmd" || { echo "Missing $cmd"; exit 1; }; done
"$ROBOICL_POLICY_PYTHON" -c 'from roboicl.upstream import verify_submodules; verify_submodules()'
root=$PWD
mkdir -p work/build/scripts work/build/third_party
if [[ ! -x "$ROBOICL_SIM_PYTHON" ]]; then
    conda create -p "$root/work/sim" -y --override-channels -c conda-forge python=3.11 pip
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$root/work/sim"
[[ "$(command -v python)" == "$ROBOICL_SIM_PYTHON" ]] || exit 1
for module in IsaacLab curobo; do
    dst="work/build/third_party/$module"
    if [[ ! -d "$dst/.git" ]]; then git clone --local "third_party/$module" "$dst"; fi
    [[ "$(git -C "$dst" rev-parse HEAD)" == "$(git -C "third_party/$module" rev-parse HEAD)" ]] || exit 1
done
cp third_party/RoboDojo/scripts/requirements.txt work/build/scripts/
sed '/^# .*Entry point/,$d' third_party/RoboDojo/scripts/install.sh > work/build/scripts/functions.sh
grep -q '^setup_curobo()' work/build/scripts/functions.sh
if grep -q '^run_from()' work/build/scripts/functions.sh; then exit 1; fi
source work/build/scripts/functions.sh
export CUDA_VISIBLE_DEVICES="$GPU" TERM=xterm-256color
python -m pip install -r setup/requirements-sim.txt -c setup/constraints-sim.txt
setup_base_deps
setup_isaacsim
setup_isaaclab
setup_curobo
cd "$root"
python -m pip install -r setup/requirements-sim.txt -c setup/constraints-sim.txt
python -m pip freeze > work/sim.freeze.txt
./lab doctor
