#!/usr/bin/env bash
# ONNX(scripts/export_onnx.py) -> TensorRT 엔진 + Triton 모델 저장소를 만든다.
# 엔진은 만든 TensorRT 버전에서만 돌기 때문에, Triton(26.05)과 같은 릴리스의 TensorRT 컨테이너 안에서 실행한다.
# 26.05를 쓰는 이유: 26.06부터는 TensorRT 11이라 --fp16 같은 정밀도 옵션과 INT8 보정이 빠졌고,
# 그 뒤 릴리스는 이 PC의 드라이버(610.88)보다 새 드라이버를 요구한다. 26.05는 TensorRT 10의 마지막 릴리스다.
#
# 실행 (Windows PowerShell, 저장소 폴더에서):
#   docker run --rm --gpus all -v D:\work\multiview-store-events:/work -v ${PWD}:/repo nvcr.io/nvidia/tensorrt:26.05-py3 `
#     bash /repo/serving/build_engines.sh
# 출력: /work/serving/model_repository/<모델>/{config.pbtxt, configs/nobatch.pbtxt, 1/model.plan}
set -euo pipefail

ONNX=/work/serving/onnx
REPO=/work/serving/model_repository
LOGS=/work/logs

# 모델 폴더를 만들고 Triton 설정 두 벌(동적 배칭 켬/끔)을 복사한다.
prepare() {
  local name=$1
  mkdir -p "$REPO/$name/1" "$REPO/$name/configs"
  cp "/repo/serving/models/$name/config.pbtxt" "$REPO/$name/"
  cp "/repo/serving/models/$name/configs/nobatch.pbtxt" "$REPO/$name/configs/"
}

# build <모델 이름> <ONNX 이름> <입력 모양 CxHxW> <최적 배치> <최대 배치> [trtexec 추가 인자...]
build() {
  local name=$1 onnx=$2 shape=$3 opt=$4 max=$5
  shift 5
  prepare "$name"
  if [ -f "$REPO/$name/1/model.plan" ]; then  # 이미 만든 엔진은 건너뛴다(다시 만들려면 model.plan을 지운다)
    echo "[$name] 이미 있음, 건너뜀"
    return
  fi
  echo "[$name] 엔진 만드는 중 (로그: $LOGS/trtexec_$name.log)"
  trtexec --onnx="$ONNX/$onnx.onnx" --saveEngine="$REPO/$name/1/model.plan" \
    --minShapes=images:1x"$shape" --optShapes=images:"$opt"x"$shape" --maxShapes=images:"$max"x"$shape" \
    --skipInference "$@" > "$LOGS/trtexec_$name.log" 2>&1
}

trtexec --version 2>/dev/null | head -1 || true
build pose pose 3x384x640 8 16 --fp16
build aid aid 3x544x960 8 16 --fp16
build osnet osnet 3x256x128 32 128 --fp16

# INT8 탐지기(기록용, 7.6): train 이미지 256장(scripts/make_int8_calib.py)으로 보정한다.
# trtexec는 이미지로 보정하지 못해(보정 캐시만 읽는다) 보정은 Polygraphy로 한다. 보정 방식은 기본값(엔트로피 보정 2)이다.
# TensorRT 보정기는 float32 입력만 받으므로 두 단계로 나눈다.
#   1) 입력만 float32로 바꾼 같은 그래프(aid_calib_f32.onnx)로 보정해 텐서별 크기 범위(보정 캐시)를 얻는다.
#   2) 그 캐시를 읽어 서빙용 uint8 입력 그래프(aid.onnx)로 INT8 엔진을 만든다. 그래프 안 텐서 이름이 같아 캐시가 맞는다.
# 보정은 최적 배치 모양으로 하므로 최적 배치를 보정 묶음 크기(8)와 맞춘다. INT8로 못 바꾸는 층은 FP16으로 남도록 --fp16도 켠다.
CALIB=/work/serving/calib
prepare aid_int8
if [ -f "$REPO/aid_int8/1/model.plan" ]; then  # 이미 만든 엔진은 건너뛴다(다시 만들려면 model.plan을 지운다)
  echo "[aid_int8] 이미 있음, 건너뜀"
else
  echo "[aid_int8] 보정 중 (로그: $LOGS/polygraphy_aid_int8.log)"
  rm -f "$CALIB/aid_int8.cache"
  polygraphy convert "$CALIB/aid_calib_f32.onnx" --int8 --fp16 \
    --data-loader-script /repo/serving/calib_loader.py \
    --calibration-cache "$CALIB/aid_int8.cache" \
    --trt-min-shapes images:[1,3,544,960] --trt-opt-shapes images:[8,3,544,960] --trt-max-shapes images:[16,3,544,960] \
    -o "$CALIB/aid_calib_f32.plan" > "$LOGS/polygraphy_aid_int8.log" 2>&1
  echo "[aid_int8] 엔진 만드는 중 (로그: $LOGS/trtexec_aid_int8.log)"
  trtexec --onnx="$ONNX/aid.onnx" --saveEngine="$REPO/aid_int8/1/model.plan" \
    --minShapes=images:1x3x544x960 --optShapes=images:8x3x544x960 --maxShapes=images:16x3x544x960 \
    --skipInference --fp16 --int8 --calib="$CALIB/aid_int8.cache" > "$LOGS/trtexec_aid_int8.log" 2>&1
fi
echo "완료: $REPO"
