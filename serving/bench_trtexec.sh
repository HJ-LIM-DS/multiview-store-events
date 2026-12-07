#!/usr/bin/env bash
# 보조기구 탐지기 FP16과 INT8 엔진의 처리량을 trtexec로 잰다(7.6 INT8 기록용). Triton을 거치지 않은 엔진만의 속도다.
# 배치 8(엔진의 최적 배치), 예열 2초, 30초 동안 잰다. 입력 복사(호스트 -> GPU)도 포함한다.
# 초당 이미지 수 = trtexec Throughput(초당 실행 횟수) x 8.
#
# 실행 (Windows PowerShell, 저장소 폴더에서, Triton 서버는 꺼 둔다):
#   docker run --rm --gpus all -v D:\work\multiview-store-events:/work -v ${PWD}:/repo nvcr.io/nvidia/tensorrt:26.05-py3 `
#     bash /repo/serving/bench_trtexec.sh
# 출력: /work/serving/trtexec_bench_<모델>.log, /work/serving/trtexec_bench.tsv
set -euo pipefail

REPO=/work/serving/model_repository
OUT=/work/serving
BATCH=8
printf "model\tbatch\tthroughput_qps\timages_per_s\tgpu_compute_mean_ms\n" > "$OUT/trtexec_bench.tsv"
for name in aid aid_int8; do
  log="$OUT/trtexec_bench_$name.log"
  trtexec --loadEngine="$REPO/$name/1/model.plan" --shapes=images:${BATCH}x3x544x960 \
    --warmUp=2000 --duration=30 > "$log" 2>&1
  qps=$(grep -oP "Throughput: \K[0-9.]+" "$log" | tail -1)
  gpu=$(grep -oP "GPU Compute Time: min = [0-9.]+ ms, max = [0-9.]+ ms, mean = \K[0-9.]+" "$log" | tail -1)
  ips=$(python3 -c "print(round($qps * $BATCH, 1))")
  printf "%s\t%s\t%s\t%s\t%s\n" "$name" "$BATCH" "$qps" "$ips" "$gpu" >> "$OUT/trtexec_bench.tsv"
  echo "$name: 초당 실행 $qps, 초당 이미지 $ips, GPU 계산 평균 ${gpu}ms"
done
