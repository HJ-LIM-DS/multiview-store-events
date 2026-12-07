# 서빙 (Triton Inference Server + TensorRT)

여러 매장 카메라의 프레임을 GPU 서버 하나로 처리하는 구성이다. 측정 방법은 [docs/preregistration.md](../docs/preregistration.md) 7.6에 미리 정해 두었고, 결과는 [docs/results.md](../docs/results.md)에 있다.

## 구성

| 모델 | 원본 | 입력(uint8 RGB) | 출력 | 엔진 |
|---|---|---|---|---|
| `pose` | yolo26m-pose | 3x384x640 | (300, 57) 박스·점수·클래스·관절 17x3 | FP16, 배치 1~16 |
| `aid` | 최종 보조기구 탐지기 | 3x544x960 | (300, 6) 박스·점수·클래스 | FP16, 배치 1~16 |
| `aid_int8` | 같은 탐지기 | 3x544x960 | (300, 6) | INT8(+FP16), 배치 1~16, 기록용 |
| `osnet` | OSNet-AIN x1.0 | 3x256x128 | (512,) 길이 1 벡터 | FP16, 배치 1~128 |

- 입력은 uint8이고 0~1 나누기와 평균·표준편차 정규화를 그래프 맨 앞에 넣었다. 클라이언트와 서버가 메모리를 공유하지 못해 프레임을 네트워크로 보내므로, float32 대신 uint8을 보내 전송량을 4분의 1로 줄인다.
- YOLO26은 NMS가 없는 구조라 출력 크기가 고정이다. 점수 거르기와 원본 좌표 되돌리기는 클라이언트(`src/msevents/triton.py`)가 한다. 레터박스는 Ultralytics와 같은 방식이라 PyTorch 캐시와 같은 입력이 들어간다.
- OSNet의 InstanceNormalization은 ONNX에서 평균·분산·나누기로 풀어 쓴다(`export_onnx.py`의 `decompose_instance_norm`). TensorRT 10.16은 이 노드를 전용 커널로 바꾸는데, 그 엔진이 최적 배치(32)에서만 돌고 다른 배치 크기에서는 실행 오류(CUDA 720)가 났다. InstanceNorm 플러그인 옵션(`--pluginInstanceNorm`)은 ONNX 해석 단계에서 실패했다. 풀어 쓴 그래프는 배치 1~128에서 모두 돈다.
- INT8 탐지기는 train 이미지 256장으로 보정한다. TensorRT 보정기는 float32 입력만 받아서, 입력 형식만 float32로 바꾼 같은 그래프로 보정 캐시를 만든 뒤 그 캐시로 uint8 입력 엔진을 만든다(그래프 안 텐서 이름이 같다).
- 모델마다 Triton 설정이 두 벌 있다. `config.pbtxt`는 동적 배칭을 켠 것이고, `configs/nobatch.pbtxt`는 끈 것이다(요청마다 따로 실행).
- 끔 설정을 쓸 때는 서버에 `--disable-auto-complete-config`를 꼭 더한다. Triton은 기본으로 설정을 자동 완성하는데, 배치를 지원하는 모델에 배칭 설정이 없으면 기본 동적 배칭(preferred_batch_size = max_batch_size)을 켜 버린다. 이 옵션이 없으면 `nobatch.pbtxt`를 읽어도 동적 배칭이 켜진 채로 돈다. 실제로 쓰인 설정은 `/v2/models/<모델>/config`로 확인한다(`bench_triton.py`가 결과에 기록한다).

## 버전

TensorRT 엔진은 만든 TensorRT 버전에서만 돌기 때문에, 엔진은 Triton과 같은 릴리스의 TensorRT 컨테이너에서 만든다. 두 컨테이너 모두 NGC 26.05(TensorRT 10.16, CUDA 13.2)를 쓴다.

- 26.06부터는 TensorRT 11이라 `--fp16` 같은 정밀도 옵션과 INT8 보정이 빠졌다(정밀도를 그래프에 직접 적어야 한다).
- 그 뒤 릴리스는 이 PC의 드라이버(610.88)보다 새 드라이버를 요구하고, GeForce 카드는 호환 모드가 없다.

## 실행 순서

PowerShell은 저장소 폴더에서, `uv run`은 WSL2에서 실행한다. `WORK_DIR`은 `D:\work\multiview-store-events`(컨테이너 안 `/work`)다.

1. ONNX 내보내기와 INT8 보정 입력 만들기

   ```bash
   uv run python scripts/export_onnx.py
   uv run python scripts/make_int8_calib.py
   ```

2. 엔진 만들기(TensorRT 컨테이너)

   ```powershell
   docker run --rm --gpus all -v D:\work\multiview-store-events:/work -v ${PWD}:/repo nvcr.io/nvidia/tensorrt:26.05-py3 bash /repo/serving/build_engines.sh
   ```

3. 서버 띄우기. 위는 동적 배칭 켬, 아래는 끔이다(위 구성의 자동 완성 설명 참고).

   ```powershell
   docker run -d --name triton --gpus all --shm-size=1g -p 8000:8000 -p 8001:8001 -p 8002:8002 -v D:\work\multiview-store-events\serving\model_repository:/models nvcr.io/nvidia/tritonserver:26.05-py3 tritonserver --model-repository=/models --model-control-mode=explicit --load-model=pose --load-model=aid --load-model=osnet
   ```

   ```powershell
   docker run -d --name triton --gpus all --shm-size=1g -p 8000:8000 -p 8001:8001 -p 8002:8002 -v D:\work\multiview-store-events\serving\model_repository:/models nvcr.io/nvidia/tritonserver:26.05-py3 tritonserver --model-repository=/models --model-control-mode=explicit --model-config-name=nobatch --disable-auto-complete-config --load-model=pose --load-model=aid --load-model=osnet
   ```

   정확도 확인에서 `aid_int8`을 쓸 때는 `--load-model=aid_int8`을 더한다.

4. 정확도 확인(PyTorch 경로와 비교)

   ```bash
   uv run python scripts/cache_triton.py --name triton --compare
   uv run python scripts/eval_aid_triton.py --model aid
   uv run python scripts/eval_aid_triton.py --model aid_int8
   ```

5. 다중 카메라 벤치마크(H7)

   ```bash
   uv run python scripts/bench_triton.py --label batch     # 동적 배칭 켬
   uv run python scripts/bench_triton.py --label nobatch   # 서버를 nobatch로 다시 띄운 뒤
   ```

클라이언트는 WSL2, 서버는 Docker Desktop 안에서 돈다. WSL2에서 `localhost:8001`로 서버에 닿는다.

## 결과 (dev, RTX 3060 12GB 1장, 자세한 내용은 docs/results.md 3장)

- **정확도**: Triton 경로는 PyTorch 경로와 사실상 같다. 탐지 짝 비율 0.998 이상, 임베딩 코사인 평균 0.9995이고, dev 이벤트 지표는 융합 흡연의 중복 알림 수 하나만 다르다.
- **INT8 탐지기(기록용)**: FP16 대비 처리량 1.48배(초당 333장에서 491장, trtexec 배치 8), mAP50-95는 0.722에서 0.696으로 0.025 떨어진다. 최종 시스템은 FP16을 쓴다.
- **동적 배칭(H7)**: 3 FPS 카메라를 실시간(p95 333ms 이하)으로 처리하는 최대 수는 끔 16대, 켬 35대다.
  - 끔은 서버가 한계다(aid 배치 1 계산 약 19ms, 초당 약 52장).
  - 켬은 파이썬 클라이언트(이벤트 루프 한 스레드)가 먼저 한계에 닿았다. GPU 사용률은 64%였으므로 35대는 서버 처리량의 하한이다.

| 동적 배칭 | 최대 카메라 | p50 | p95 | 평균 배치 pose / aid / osnet |
|---|---|---|---|---|
| 끔 | 16 | 114ms | 194ms | 1.00 / 1.00 / 1.54 |
| 켬 | 35 | 136ms | 204ms | 2.73 / 3.22 / 3.10 |
