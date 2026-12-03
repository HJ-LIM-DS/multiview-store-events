# multiview-store-events

무인점포에 설치된 여러 대의 CCTV(동시 촬영 다중 시점) 영상에서 **매장 안 흡연**과 **교통약자(휠체어·목발·지팡이 사용자)의 입장·정지 체류**를 감지해 원격 관제자에게 알리는 영상 분석 파이프라인입니다.

> 진행 중인 프로젝트입니다. 설계와 결정 근거는 [docs/design.md](docs/design.md)에 있습니다.

## 실행 방법

Linux(WSL2 포함)와 CUDA GPU를 기준으로 합니다.

```bash
uv sync --extra ml                            # 의존성 설치 (uv.lock 기준)
cp .env.example .env                          # 데이터·작업 폴더 경로를 자기 환경에 맞게 수정
uv run pytest -q                              # 단위 테스트
uv run python scripts/build_annotations.py    # 라벨 변환과 데이터 분할
uv run python scripts/cache_pose.py --model yolo26m-pose --imgsz 640   # 사람·포즈 추론 캐시
uv run python scripts/train_aid_detector.py --config configs/aid/baseline.yaml   # 보조기구 탐지기 학습
uv run python scripts/cache_aid.py --run aid_base_s960 --splits dev    # 보조기구 추론 캐시
uv run python scripts/build_entrance_zones.py --draw                   # 출입구 구역 생성
uv run python scripts/run_pipeline.py --split dev --aids aid_base_s960 --name dev_base   # 시점별 판정
uv run python scripts/tune_rules.py --pred dev_base                    # dev에서 규칙 수치 선택
uv run python scripts/eval_events.py --pred dev_base --rules configs/rules/mvp.yaml      # 이벤트 평가
uv run python scripts/render_demo.py --pred dev_base --session <세션> --rules configs/rules/mvp.yaml   # 데모 영상
```

평가 정의와 가설은 [docs/preregistration.md](docs/preregistration.md)에 test 평가 전에 등록합니다.

## 데이터 출처

AI Hub [실내(편의점, 매장) 사람 이상행동 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71550) 중 흡연, 이동약자 데이터를 사용합니다. 원본 영상과 라벨은 이 저장소에 포함하지 않습니다.

## 라이선스

AGPL-3.0 (Ultralytics 라이선스를 따릅니다)
