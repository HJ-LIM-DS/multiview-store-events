# multiview-store-events

무인점포에 설치된 여러 대의 CCTV(같은 순간을 찍는 다중 시점) 영상에서 **매장 안 흡연**, 그리고 **교통약자(휠체어·목발·지팡이 사용자)가 매장에 들어오거나 5초 이상 제자리에 멈춰 있는 상황**을 찾아 원격 관제자에게 알리는 영상 분석 시스템입니다. 사람·관절 탐지, 보조기구 탐지기 학습과 구조 수정 실험, 추적과 외형 임베딩 재연결, 시점 간 동일인 연결, 규칙·학습형 판정, 다중 시점 융합, VLM 알림 문장, Triton·TensorRT 서빙까지 한 파이프라인으로 만들고, 가설 7개를 test 평가 전에 등록해 검증했습니다.

![데모: 교통약자 입장과 정지 (test 세션, 카메라 6대)](docs/figures/demo.gif)

위 GIF는 학습·튜닝에 쓰지 않은 test 세션에서 최종 시스템이 낸 출력입니다(2배속). 주황 박스는 교통약자로 확정된 사람, 회색은 일반인, 하늘색은 보조기구, 노란 선은 출입구 구역입니다. 전체 데모(한국어 자막)는 세 편으로 나눠 두었습니다.

- [성공 사례](https://drive.google.com/file/d/1eXKP6bGxeUBHII_CYwBM1N4qiH-0KoGX/view?usp=drive_link) (74초): 시스템 구조, 교통약자 입장·정지(카메라 6대), 흡연(카메라 4대)
- [실패 사례](https://drive.google.com/file/d/1NW2YnOOupSoSGcfe0ulvpFNgDiiflwPn/view?usp=drive_link) (18초): 입장을 놓친 장면과 원인
- [결과 카드](https://drive.google.com/file/d/1TYdd_jaPb1_pJFqKtqsByTh5kv5s2w1K/view?usp=drive_link) (29초): test 결과, 가설 판정, 다음 단계

## 핵심 결과

test는 공식 Validation 분할(세션 49개)입니다. 모든 수치는 dev(공식 Training에서 세션 단위로 약 15%를 뗀 분할)로 고르고, test는 미리 등록한 고정 시스템으로 MVP 베이스라인 1번, 최종 시스템 1번만 평가했습니다. 신뢰구간과 세부 수치는 [docs/results.md](docs/results.md) 4장에 있습니다.

| 지표 (test) | MVP 베이스라인 | 최종 시스템 |
|---|---|---|
| 흡연 재현율, 다중 시점 융합 | 0.882 | **1.000** |
| 흡연 시간당 오경보, 다중 시점 융합 | 24.2 | **0.00** |
| 흡연 재현율 / 시간당 오경보, 카메라별 | 0.826 / 5.52 | **0.919 / 0.55** |
| 흡연 감지 지연 중앙값, 카메라별 | 18.0초 | **10.3초** |
| 교통약자 입장 재현율 / F1, 다중 시점 융합 | 0.688 / 0.688 | 0.688 / **0.733** |
| 교통약자 정지 (맞힘/정답), 다중 시점 융합 | 2/4 | 2/4 |
| 일반인에게 나간 교통약자 알림 | 1건 | **0건** |
| 실시간 처리 카메라 수 (RTX 3060 1장, 3 FPS) | - | **35대** (동적 배칭 끄면 16대) |

- 흡연은 관절 시퀀스로 학습한 판정기(GRU)로 바꾸면서 재현율과 오경보가 함께 좋아졌습니다. 카메라마다 놓친 흡연을 다른 카메라가 찾아, 융합하면 놓침이 0건입니다.
- 교통약자 재현율은 베이스라인과 같습니다. 오류 분석 결과, 놓침은 탐지가 아니라 "트랙 시작 시각으로 입장을 정하는 규칙"과 정지 판정 경계에서 생겼습니다(results.md 5장).
- 일반인을 교통약자로 확정한 경우는 베이스라인과 최종 모두 0건이고, 일반인에게 나간 입장 알림 1건이 최종 시스템에서 사라졌습니다.

## 시스템 구조

```
시점별 영상 (동기화된 3 FPS, 세션당 카메라 1~6대)
  -> 사람·관절: YOLO26m-pose (사전학습, 다시 학습하지 않음)
  -> 보조기구: YOLO26s 직접 학습 (휠체어·목발·지팡이, 입력 960, P2 층 + strip pooling)
  -> 시점별 추적: ByteTrack + OSNet 외형 임베딩으로 진열대 뒤에서 끊긴 트랙 재연결
  -> 시점 간 동일인 연결: 같은 시각에 보인 트랙의 외형 유사도 -> 전역 ID
  -> 교통약자: 보조기구 연결 13프레임 게이트로 확정 -> 입장 / 5초 정지
     흡연: 관절 시퀀스 GRU 점수가 기준값을 넘으면 후보
  -> 다중 시점 융합: 같은 전역 ID + 시각 겹침이면 1건
  -> 알림: 유형·시각·카메라는 시스템이 쓰고, VLM(Qwen3-VL-4B)이 사람 크롭으로 인상착의 한 문장
```

알림 예: `[흡연 의심] 00:40 · 카메라 CB · 검은색 모자, 흰색 셔츠, 검은색 바지를 착용한 사람`

설계 근거(데이터 분석, 분할, 게이트, 평가 정의)는 [docs/design.md](docs/design.md)에 있습니다.

## 가설과 결과

가설은 방향과 지표만 정하고 test 평가 전에 [docs/preregistration.md](docs/preregistration.md)로 커밋했습니다. 판단은 세션 부트스트랩 95% 신뢰구간과 McNemar 검정으로 했습니다.

| 가설 | test 결과 | 판단 |
|---|---|---|
| H1 탐지기 구조 수정(P2 층 + strip pooling)이 지팡이를 더 잘 찾는다 | 지팡이 AP50 0.385, 원래 구조 3회 평균 0.537보다 -0.152 [-0.236, -0.065]. strip pooling 블록만 넣으면 0.612 | **기각** |
| H2 외형 임베딩 재연결이 트랙 끊김을 줄인다 | IDF1 0.763 -> 0.836, 정답 1명당 트랙 조각 2.20 -> 1.60 | 지지 |
| H3 다중 시점 융합이 교통약자를 더 잘 찾는다 | 융합만 찾음 3건 대 카메라 1대만 찾음 0건, p = 0.25 | 방향만 (정답 20건) |
| H4 다중 시점 융합이 흡연을 더 잘 찾는다 | 융합만 찾음 4건 대 0건, p = 0.12 | 방향만 |
| H5 후보 검증기가 재현율을 지키며 오경보를 줄인다 | 소형 분류기: 오경보 26.7 -> 0/시간, 재현율 손실 0. 제로샷 VLM은 재현율 -0.088 | 지지 (소형 분류기) |
| H6 학습형 흡연 판정기가 규칙보다 낫다 | 융합 F1 1.000 대 0.800, 카메라별 0.952 대 0.845 | 지지 |
| H7 동적 배칭이 실시간 카메라 수를 늘린다 | 16대 -> 35대 (35대는 클라이언트 한계라 하한) | 지지 |

<p>
  <img src="docs/figures/h1_cane_ap50.png" width="49%" alt="H1: 조건별 test 지팡이 AP50">
  <img src="docs/figures/h7_latency.png" width="49%" alt="H7: 카메라 수에 따른 지연 p95">
</p>

- **H1 기각에서 배운 점.** 최종 탐지기는 dev에 지팡이가 없어 학습 전에 "P2 + 블록"으로 고정했고, test로 보면 지팡이에 가장 약한 탐지기였습니다. 규칙대로 바꾸지 않았습니다. 다만 지팡이를 클래스와 상관없이 찾은 비율은 0.762에서 0.810으로 오히려 올랐고, 줄어든 것은 지팡이와 목발을 가르는 성능이었습니다(찾은 지팡이의 83%를 목발로 부름). 파이프라인은 둘을 구분하지 않아 이벤트 결과에는 영향이 없었습니다.
- 학습 곡선(7개 학습의 dev mAP50-95)은 [docs/figures/h1_dev_curves.png](docs/figures/h1_dev_curves.png)에 있습니다.

## 계획 대비 바뀐 점

초기 계획(1주 차 설계)에서 실험 결과를 보고 바꾼 것들입니다. 전체 표와 회고는 [docs/retrospective.md](docs/retrospective.md)에 있습니다.

| 항목 | 초기 계획 | 실제 | 이유 |
|---|---|---|---|
| VLM 역할 | 흡연 후보 2차 검증 + 알림 문장 | 검증은 하지 않고 알림의 인상착의 한 문장만 | 검증은 소형 분류기가 제로샷 VLM보다 나았고(H5), 최종 판정기는 dev 오경보가 0이었다. VLM에 장면을 요약시키면 판정과 반대인 문장이 test 56개 중 10개 나왔다 |
| 흡연 판정 | 규칙 판정기 MVP, 학습형은 비교 대상 | 학습형(GRU)이 최종 | H6 지지 |
| 교통약자 확정 | 전역 ID로 시점 간 증거를 합침 | 시점별 트랙으로만 확정 | 시점 간 연결이 틀리면 일반인이 확정될 수 있다 |
| 출입구 구역 | 고정 시점마다 손으로 그림 | 정답 트랙의 첫 등장 위치로 자동 생성 | 다시 만들 수 있다. 다만 오류 분석에서 이 가정이 입장 놓침의 주원인으로 드러났다 |
| 탐지기 구조 | P2 + strip pooling이 나을 것 | 기각, 그래도 고정한 탐지기를 그대로 씀 | test를 본 뒤 바꾸지 않는다 |
| 학습 기록 공개 | W&B 공개 리포트 | 저장소의 그림 | 같은 그림을 로컬 기록으로 다시 만들 수 있다 |
| 데모 | 성공 장면 위주 | test 세션, 선택 규칙을 먼저 커밋, 실패 사례 포함 | 골라 낸 장면만 보이지 않게 |

## 한계와 다음 단계

test를 본 뒤의 분석이므로 이번 시스템에는 넣지 않았습니다. 이 test로 다시 평가할 수 없어, 고친 뒤에는 새 데이터가 필요합니다.

1. **입장 정의**: 트랙 시작 시각 대신 "출입구 구역 안쪽으로 들어온 시각". test 카메라별 입장 놓침 14건 중 9건이 "예측 트랙이 정답 라벨보다 먼저 시작해, 처음 박스들이 구역 밖"인 경우였습니다(데모의 실패 사례).
2. **트랙 조각 사이 확정 공유**: 게이트 놓침 4건은 같은 사람의 짧은 트랙 조각이었습니다. 일반인 확정 0건 유지가 조건입니다.
3. **정지 규칙 이력**: 놓침과 오경보 모두 이동 비율이 기준(0.20) 바로 근처였습니다.
4. **흡연 기준값**: 놓친 카메라별 흡연 6건은 로짓이 기준보다 0.003~1.13 낮았습니다. 기준을 조금 낮추고 다중 시점 동의나 소형 분류기로 오경보를 막는 구성을 시험할 만합니다.
5. **탐지기 목표**: 지팡이·목발 구분 대신 "손에 드는 보조기구"의 클래스 무관 탐지율.
6. **데이터**: 연출 촬영이고, test 분포가 train과 다릅니다(지팡이 세션 train 3개 대 test 8개). 세션 수가 적어 H3·H4는 유의하지 않았습니다.
7. **서빙**: 파이썬 클라이언트 하나가 병목이라 35대는 하한이고, 디코딩·추적·판정까지 포함한 전체 지연은 재지 않았습니다. 알림 문장은 사람이 품질을 평가하지 않았고, 4B 모델이라 다른 언어 낱말이 섞이는 문장이 조금 있습니다.

## 서빙

포즈, 보조기구, OSNet 모델 3개를 ONNX로 내보내 TensorRT FP16 엔진으로 만들고, Docker의 Triton Inference Server(NGC 26.05)에 올렸습니다. 카메라마다 3 FPS로 프레임을 보내는 클라이언트를 흉내 내, 프레임 지연 p95가 333ms 이하를 유지하는 최대 카메라 수를 쟀습니다. 동적 배칭을 켜면 16대에서 35대로 늘었습니다. 보조기구 탐지기 INT8 엔진은 정확도와 속도를 기록용으로 쟀습니다. 구성과 실행 순서는 [serving/README.md](serving/README.md)에 있습니다.

## 재현 방법

Linux(WSL2 포함)와 CUDA GPU를 기준으로 합니다. 개발에는 RTX 3060 12GB 한 장을 썼습니다.

```bash
uv sync --extra ml --extra vlm --extra serve --extra demo   # 의존성 (uv.lock 기준)
cp .env.example .env                                        # 데이터·작업 폴더 경로를 자기 환경에 맞게 수정
uv run pytest -q                                            # 단위 테스트

# 데이터와 캐시
uv run python scripts/build_annotations.py                  # 라벨 변환, 세션 단위 분할
uv run python scripts/cache_pose.py --model yolo26m-pose --imgsz 640
uv run python scripts/build_aid_dataset.py                  # 보조기구 학습 데이터 (지팡이 보강 포함)
uv run python scripts/build_entrance_zones.py --draw        # 출입구 구역

# 학습과 dev 선택 (각 스크립트 머리 설명에 선택 규칙이 있음)
uv run python scripts/train_queue.py --queue configs/aid/queue_h1.yaml   # 탐지기 7개 (H1)
uv run python scripts/build_smoke_seq.py --splits train dev
uv run python scripts/train_smoke_model.py --arch gru --seed 1          # 시드 0~2, cnn도 같은 방식
uv run python scripts/select_smoke_model.py                             # H6 dev 선택
uv run python scripts/tune_relink.py --emb osnet --aids aid_p2strip_s960 --rules configs/rules/final.yaml
```

최종 test 평가 명령은 실행 순서 그대로 [docs/preregistration.md](docs/preregistration.md) 7.7에 있습니다. 그 뒤의 명령은 다음과 같습니다.

```bash
uv run python scripts/analyze_errors.py --pred test_final --rules configs/rules/final.yaml --aids aid_p2strip_s960 \
    --base-pred test_base --base-rules configs/rules/mvp.yaml --base-aids aid_base_s960   # 오류 분석 (베이스라인과 비교)
uv run python scripts/select_demo.py --allow-test           # 데모 세션 고르기 (규칙은 results.md 6.1)
uv run python scripts/render_demo.py --selection --allow-test   # 데모 MP4(전체, 3편)와 README GIF
uv run python scripts/make_figures.py                       # docs/figures의 그림
uv run python scripts/results_tables.py                     # results/ 기록으로 결과표 다시 계산
```

- 보고한 수치는 평가 단위별 개수 기록([results/](results/), 라벨 원자료 없음)으로 GitHub Actions에서 다시 계산해 검증합니다.
- test를 읽는 스크립트는 `--allow-test` 없이는 실행되지 않습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/design.md](docs/design.md) | 문제 정의, 데이터 분석, 분할, 시스템 구조, 결정 기록 |
| [docs/preregistration.md](docs/preregistration.md) | test 평가 전에 등록한 평가 정의, 가설, 선택 규칙, 변경 기록 |
| [docs/results.md](docs/results.md) | 주차별 dev 실험, 서빙, 최종 test, 오류 분석, 데모 선택 |
| [docs/retrospective.md](docs/retrospective.md) | 계획 대비 바뀐 점 전체, 잘된 점과 아쉬운 점, 보완할 점 |
| [serving/README.md](serving/README.md) | Triton·TensorRT 구성과 벤치마크 실행 |

## 데이터 출처

AI Hub [실내(편의점, 매장) 사람 이상행동 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71550) 중 흡연, 이동약자 데이터를 사용합니다. 원본 영상과 라벨은 이 저장소에 포함하지 않습니다. 데모와 그림의 장면은 이 데이터의 test 분할에서 가져왔습니다.

## 라이선스

AGPL-3.0 (Ultralytics 라이선스를 따릅니다). OSNet 모델 정의는 원저자 저장소에서 MIT 라이선스와 함께 옮겼습니다(`src/msevents/third_party/`).
