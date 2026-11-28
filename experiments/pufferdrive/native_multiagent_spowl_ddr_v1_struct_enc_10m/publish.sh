#!/usr/bin/env bash
# Publish only the completed experiment and compact results to its feature branch.
set -euo pipefail
cd -- "$(dirname -- "$0")"
source_dir="$(pwd)"
repo="${SPOWL_GIT_REPO:-/home/liangshuang/TD-MPC2-PufferDrive2}"
branch=feature/spowl-pufferdrive2
relative="experiments/pufferdrive/$(basename "$source_dir")"
git_auth=(git -c credential.helper= -c 'credential.helper=!gh auth git-credential')
for artifact in REPORT.md results/summary.json results/paired.json results/learning_curves.png; do
    test -s "$artifact"
done
for mode in baseline actor_only reward_mppi full_spowl; do
    test -s "evaluations/$mode/step-10000000.json"
done
case "$(git -C "$repo" remote get-url origin)" in
    https://github.com/LuoYuanCool/TD-MPC2-PufferDrive2|https://github.com/LuoYuanCool/TD-MPC2-PufferDrive2.git) ;;
    *) echo 'Unexpected SPOWL publishing remote' >&2; exit 1 ;;
esac
"${git_auth[@]}" -C "$repo" fetch origin
start=origin/main
if git -C "$repo" show-ref --verify --quiet "refs/remotes/origin/$branch"; then
    start="origin/$branch"
fi
tree="$(mktemp -d /tmp/spowl-pufferdrive-publish.XXXXXXXX)"
git -C "$repo" worktree add --detach "$tree" "$start"
dest="$tree/$relative"
mkdir -p "$dest"/{configs,evaluations,results}
cp -- *.py run.sh publish.sh README.md REPORT.md "$dest/"
cp -- configs/{config.yaml,cost-budget.json,resolved.json,validation-map-ids.json} "$dest/configs/"
cp -- results/{paired.json,summary.json,summary.csv,outside224.csv,learning_curve.csv,learning_curves.png} "$dest/results/"
for mode in baseline actor_only reward_mppi full_spowl; do
    mkdir -p "$dest/evaluations/$mode"
    cp -- "evaluations/$mode/step-10000000.json" "$dest/evaluations/$mode/"
done
if ! rg -q '^## Structured SPOWL-V1' "$tree/README.md"; then
    cat >> "$tree/README.md" <<'EOF'

## Structured SPOWL-V1

结构化 TD-MPC2 增加了安全成本世界模型、增广拉格朗日策略更新、双约束 MPPI 和 Bootstrap 动作复核。使用原生多智能体 PufferDrive 2.0、DDR-v1 和冻结背景 PPO。

[实现与复现](experiments/pufferdrive/native_multiagent_spowl_ddr_v1_struct_enc_10m/README.md) · [10M 实验报告](experiments/pufferdrive/native_multiagent_spowl_ddr_v1_struct_enc_10m/REPORT.md)
EOF
fi
git -C "$tree" add -- README.md "$relative"
if ! git -C "$tree" diff --cached --quiet; then
    git -C "$tree" commit -m 'Add Structured SPOWL-V1 for PufferDrive 2.0'
fi
"${git_auth[@]}" -C "$tree" push origin "HEAD:refs/heads/$branch"
git -C "$tree" log -1 --format='%H' > "$source_dir/logs/published-commit.txt"
git -C "$repo" worktree remove "$tree"
