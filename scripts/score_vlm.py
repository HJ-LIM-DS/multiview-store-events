"""VLM(Qwen3-VL-4B-Instruct, 4bit)으로 흡연 후보 크롭에 제로샷 점수를 내고(H5), 알림 문장을 만든다. GPU를 쓴다.

필요한 추가 패키지(transformers, accelerate, bitsandbytes)는 H1 학습 대기열이 끝난 뒤 설치한다(학습 중 환경을 바꾸지 않기).

- 점수: 크롭 1장과 예/아니오 질문(PROMPT)을 넣고, 답의 첫 토큰 자리에서 'yes' 쪽 로짓과 'no' 쪽 로짓의 차이를 쓴다.
  (yes/Yes 등 대소문자 변형을 logsumexp로 합친다.) 글을 생성하지 않고 한 번의 순전파로 끝나므로 빠르고, 기준값을
  연속적으로 바꿔 볼 수 있다. 높을수록 흡연.
- 입력 크기: 크롭의 긴 변을 448픽셀로 키우거나 줄인다(크롭 중앙값이 한 변 약 140픽셀이라 대부분 키운다).
  모델은 32픽셀 칸마다 시각 토큰 1개를 쓰므로 정사각형 크롭이 시각 토큰 196개가 된다.
- 인상착의 문장(--alerts): 사람 박스 전체 크롭(extract_crops.py --person)에 APPEARANCE_PROMPT를 넣고 최대 64토큰을
  탐욕적으로 생성한다. 최종 시스템 알림은 "시스템이 쓰는 판정 문구 + 이 인상착의 문장"이다(msevents.alerts).
  - 처음(v1, 2026-12-07)에는 얼굴·손 크롭에 ALERT_PROMPT_V1을 넣어 알림 문장 전체를 VLM이 썼다. VLM은 시스템의
    판정을 모르므로 흡연 알림에 "음료를 마신다" 같은 반대 문장이 나왔다(test 56문장 중 10개). 그래서 VLM에게는
    판정과 무관한 겉모습 설명만 맡긴다(2026-12-08, 사전 등록 8장 변경 기록. 지표가 아니라 알림 표시용).
- 속도: 크롭마다 모델 시간(GPU 동기화 포함)을 재서 평균과 최대 GPU 메모리를 남긴다.

실행
  점수       : uv run python scripts/score_vlm.py --name dev_final
  인상착의 문장: uv run python scripts/score_vlm.py --name dev_final_learned --alerts
출력: WORK_DIR/verify/<name>/scores_vlm.csv (clip_id, track, frame, crop_id, score) + scores_vlm_info.json
      --alerts: WORK_DIR/verify/<name>/alerts_vlm.csv (crop_id, text, seconds) + alerts_vlm_info.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from msevents.config import load_paths

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
LONG_SIDE = 448
PROMPT = ("This image is a close-up crop of a person's face and hands from a store's security camera. "
          "Is this person smoking, that is, holding a cigarette at or near the mouth? Answer with yes or no only.")
# v1(기록용, 더 쓰지 않음): 얼굴·손 크롭에 넣어 알림 문장 전체를 쓰게 한 질문
ALERT_PROMPT_V1 = ("무인 매장 CCTV에서 잘라 낸 사람의 얼굴과 손 사진입니다. 매장 관리자에게 보낼 알림 문장을 한국어 한 문장으로 "
                   "쓰세요. 사진에 보이는 행동만 쓰고 추측은 하지 마세요.")
# v2: 사람 전체 크롭에 넣어 겉모습만 쓰게 한다. 행동·물건을 빼야 판정과 엇갈리는 문장이 나오지 않는다.
# 성별·나이는 잘못 짐작하기 쉽고 민감한 정보라 쓰지 않게 한다.
APPEARANCE_PROMPT = ("무인 매장 CCTV 화면에서 잘라 낸 한 사람의 사진입니다. 관제자가 매장 화면에서 이 사람을 찾을 수 있도록 "
                     "겉모습만 한국어 한 문장으로 쓰세요. 옷의 색과 종류, 머리 모양, 모자·안경·마스크 같은 착용물을 쓰세요. "
                     "행동, 손에 든 물건, 주변 상황은 쓰지 말고, 성별과 나이도 짐작하지 마세요.")
YES, NO = ("yes", "Yes", "YES"), ("no", "No", "NO")


def resize_long_side(image_rgb: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    scale = long_side / max(h, w)
    size = (max(round(w * scale), 1), max(round(h * scale), 1))
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)


def single_token_ids(tokenizer, words: tuple[str, ...]) -> list[int]:
    """한 토큰으로 인코딩되는 단어들의 토큰 번호. 여러 토큰으로 쪼개지는 변형은 첫 토큰 비교에 못 쓰므로 뺀다."""
    ids = []
    for w in words:
        t = tokenizer.encode(w, add_special_tokens=False)
        if len(t) == 1:
            ids.append(t[0])
    if not ids:
        raise ValueError(f"{words}가 한 토큰이 아니다")
    return sorted(set(ids))


class Verifier:
    def __init__(self, cache_dir: Path, device: str = "cuda:0"):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_ID, quantization_config=quant, device_map=device, cache_dir=cache_dir).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, cache_dir=cache_dir)
        tok = self.processor.tokenizer
        self.yes, self.no = single_token_ids(tok, YES), single_token_ids(tok, NO)
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _inputs(self, image_rgb: np.ndarray, text: str):
        from PIL import Image

        messages = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(resize_long_side(image_rgb))},
                                                 {"type": "text", "text": text}]}]
        return self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  return_dict=True, return_tensors="pt").to(self.model.device)

    @torch.no_grad()
    def score(self, image_rgb: np.ndarray) -> float:
        logits = self.model(**self._inputs(image_rgb, PROMPT)).logits[0, -1].float()
        return float(torch.logsumexp(logits[self.yes], 0) - torch.logsumexp(logits[self.no], 0))

    @torch.no_grad()
    def describe(self, image_rgb: np.ndarray, max_new_tokens: int = 64) -> str:
        inputs = self._inputs(image_rgb, APPEARANCE_PROMPT)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="WORK_DIR/verify/ 아래 후보 폴더 이름 (크롭이 저장돼 있어야 함)")
    parser.add_argument("--alerts", action="store_true", help="점수 대신 인상착의 문장을 만든다 (최종 시스템 알림)")
    parser.add_argument("--allow-test", action="store_true", help="사전 등록한 test 평가일 때만 붙인다")
    args = parser.parse_args()
    if args.name.startswith("test") and not args.allow_test:
        raise SystemExit("test 후보는 사전 등록한 평가에서만 씁니다. 의도한 실행이면 --allow-test 를 붙이세요.")

    paths = load_paths()
    root = paths.work_dir / "verify" / args.name
    crop_dir = root / ("crops_person" if args.alerts else "crops")
    table = pd.read_csv(root / "candidates.csv")
    crops = table.drop_duplicates("crop_id")["crop_id"].tolist()
    verifier = Verifier(paths.weights / "hf")
    torch.cuda.reset_peak_memory_stats()
    results, seconds = {}, []
    for c in tqdm(crops, desc=f"vlm {'alerts' if args.alerts else 'scores'} {args.name}", mininterval=10):
        image = cv2.imread(str(crop_dir / f"{c}.png"))[:, :, ::-1]
        torch.cuda.synchronize()
        start = time.perf_counter()
        results[c] = verifier.describe(image) if args.alerts else verifier.score(image)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    info = {"model": MODEL_ID, "revision": verifier.revision, "quantization": "bitsandbytes nf4 (double quant)",
            "long_side": LONG_SIDE, "prompt": APPEARANCE_PROMPT if args.alerts else PROMPT,
            "crop_dir": crop_dir.name,
            "yes_ids": verifier.yes, "no_ids": verifier.no, "n_candidates": len(table), "n_crops": len(crops),
            "seconds_mean": float(np.mean(seconds)) if seconds else None,
            "seconds_p95": float(np.percentile(seconds, 95)) if seconds else None,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9, "gpu": torch.cuda.get_device_name(0)}
    if args.alerts:
        out = pd.DataFrame({"crop_id": crops, "text": [results[c] for c in crops], "seconds": seconds})
        out.to_csv(root / "alerts_vlm.csv", index=False, lineterminator="\n")
        (root / "alerts_vlm_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    else:
        table["score"] = table["crop_id"].map(results)
        table[["clip_id", "track", "frame", "crop_id", "score"]].to_csv(root / "scores_vlm.csv", index=False,
                                                                       lineterminator="\n")
        (root / "scores_vlm_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
