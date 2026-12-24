#!/bin/bash
# Ablation của TPP (unet2d_gn_ag_mvp) trên server, seed 42 (chạy trong tmux của WSL, từ thư mục repo):
#   1. mặt cắt của U-Net chính: coronal (cor), sagittal (sag) thay vì axial
#   2. số lát của khối TPP: 5, 7 (mô hình gốc 9)
#   3. nhánh phụ: conv3d (1 nhánh Conv3d 3x3x3), zmean (gộp lát bằng trung bình), bneck (chỉ bơm vào bottleneck)
#      bash scripts/run_tpp_ablation.sh conv3d zmean bneck
#   4. mặt cắt của nhánh phụ: ax (chỉ axial), noax (coronal + sagittal)
#   bash scripts/run_tpp_ablation.sh 2>&1 | tee outputs/tpp_ablation_pipeline.log
#   bash scripts/run_tpp_ablation.sh ctx5 ctx7      # chỉ chạy một số biến thể
# Dữ liệu chuyển trục ghi vào $PLANE_DATA (ổ ext4 của WSL, nhanh hơn /mnt/c) rồi symlink vào data/processed_<mặt cắt>.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/venvs/datn/bin/python}
PLANE_DATA=${PLANE_DATA:-$HOME/datn_data}
declare -A PLANE=([cor]=coronal [sag]=sagittal)

for V in ${@:-cor sag ctx5 ctx7}; do
  if [[ -n "${PLANE[$V]:-}" ]]; then
    P=${PLANE[$V]}
    if [[ ! -f "$PLANE_DATA/processed_$P/.done" ]]; then
      echo "== tạo dữ liệu $P $(date)"
      $PY -u -X utf8 -m scripts.make_plane_data --plane "$P" --src data/processed --out "$PLANE_DATA/processed_$P" \
        && touch "$PLANE_DATA/processed_$P/.done" || { echo "PLANE_DATA_FAILED $P $(date)"; continue; }
    fi
    ln -sfn "$PLANE_DATA/processed_$P" "data/processed_$P"
  fi
  bash scripts/run_seeds.sh "configs/exp/unet2d_gn_ag_mvp_$V.yaml" "unet2d_gn_ag_mvp_$V" 42
done
echo "TPP_ABLATION_DONE $(date)"
