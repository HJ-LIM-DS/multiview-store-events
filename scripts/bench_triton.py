"""Triton 서빙의 다중 카메라 실시간 벤치마크(H7, docs/preregistration.md 7.6). GPU 서버가 떠 있어야 한다.

카메라 N대를 흉내 낸다. 카메라마다 333ms(3 FPS) 간격으로 프레임이 도착하고, 프레임마다 아래를 한다.
  레터박스(CPU) -> pose·aid 요청 동시 -> pose의 사람 박스(점수 0.1 이상)를 잘라 osnet 요청 1개 -> 모두 돌아옴
지연 = 마지막 결과가 돌아온 시각 - 프레임이 도착하기로 한 시각. 앞 프레임이 안 끝나도 다음 프레임을 보낸다.
카메라 사이 시작 위상은 [0, 333ms) 균등 난수(시드 0). 프레임은 dev 클립에서 골라 미리 풀어 둔 것을 돌려 쓴다.

카메라 수마다 10초 예열 + 60초 측정. 실시간 = 측정 창 프레임의 지연 p95 <= 333ms 이고, 측정 창이 끝난 뒤 5초 안에
모두 끝남. 최대 카메라 수는 1, 2, 4, 8, ...로 늘려 첫 실패를 찾고, 마지막 성공과 첫 실패 사이를 이분 탐색한다.
동적 배칭 켬/끔은 서버를 띄울 때 정한다(끔: --model-config-name=nobatch --disable-auto-complete-config, 뒤 옵션이 없으면
Triton이 배칭 설정 없는 모델에 기본 동적 배칭을 켠다. serving/README.md). 이 스크립트는 서버가 실제로 쓰는 설정을 읽어 기록만 한다.

과부하 중단: 처리 중인 프레임이 카메라당 12장(카메라 N대면 12N장)을 넘으면 그 카메라 수는 실패로 정하고 보내기를 멈춘다.
  카메라마다 333ms에 1장씩 보내므로, 처리 중인 프레임 가운데 333ms 안에 보낸 것은 많아야 N장이다. 그러니 12N장을
  넘은 순간 11N장 이상이 이미 333ms를 넘겼고, 이는 측정 창 180N장의 6%라 p95가 333ms를 넘는 것이 확실하다.
  이 장치가 없으면 서버가 못 따라갈 때 밀린 요청(요청 하나에 레터박스 이미지와 직렬화 사본 약 4MB)이 끝없이 쌓여
  WSL 메모리가 넘친다(2026-12-08, 카메라 64대에서 WSL이 멈춤).

병목 기록: 클라이언트 전처리 대기(프레임 도착 -> 레터박스 끝, p95)와 Triton 지표의 모델별 대기열 시간,
  계산 시간(요청 하나가 겪은 평균, 예열 포함 그 카메라 수 실행 전체)을 함께 남긴다.

실행: uv run python scripts/bench_triton.py --label batch
출력: WORK_DIR/serving/bench_<label>.json (카메라 수별 결과 + 최대 카메라 수)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from msevents.config import load_paths
from msevents.triton import AID_HW, POSE_HW, decode_pose, letterbox, osnet_inputs
from msevents.video import read_frames

PERIOD = 1 / 3  # 카메라당 3 FPS
MODELS = ("pose", "aid", "osnet")
OVERLOAD_PER_CAM = 12  # 처리 중인 프레임이 카메라당 이만큼을 넘으면 실패로 정하고 멈춘다(위 설명)
DRAIN_TIMEOUT = 120.0  # 남은 요청을 기다리는 최대 시간(초). 넘으면 취소한다


def load_frame_pool(paths, n_clips: int, per_clip: int, seed: int = 0) -> list[np.ndarray]:
    """dev 클립(이동약자·흡연 반반)에서 프레임을 고르게 뽑아 메모리에 풀어 둔다."""
    splits = pd.read_csv(paths.index / "splits.csv")
    clips = pd.read_csv(paths.index / "clips.csv")[["clip_id", "video_relpath", "n_frames"]]
    dev = splits[splits["split"] == "dev"].merge(clips, on="clip_id")
    rng = np.random.default_rng(seed)
    picked = pd.concat([g.sample(n=min(len(g), n_clips // 2), random_state=seed) for _, g in dev.groupby("scenario")])
    pool = []
    for row in picked.itertuples():
        idx = np.linspace(0, row.n_frames - 1, per_clip).astype(int).tolist()
        frames = read_frames(paths.data_root / row.video_relpath, idx)
        pool += [frames[i] for i in idx if i in frames]
    rng.shuffle(pool)
    return pool


def scrape_metrics(url: str) -> dict:
    """Triton 지표에서 모델별 처리한 입력 수(배치 원소)와 실행 횟수를 읽는다."""
    text = urllib.request.urlopen(url, timeout=5).read().decode()
    out = {}
    for key in ("nv_inference_count", "nv_inference_exec_count", "nv_inference_request_success",
                "nv_inference_queue_duration_us", "nv_inference_compute_infer_duration_us"):
        for m in re.finditer(rf'^{key}{{model="([^"]+)",version="1"}} ([0-9.e+]+)$', text, re.MULTILINE):
            out[(key, m.group(1))] = float(m.group(2))
    return out


class Bench:
    def __init__(self, url: str, pool: list[np.ndarray], workers: int):
        import tritonclient.grpc.aio as grpcaio

        self.aio = grpcaio
        self.client = grpcaio.InferenceServerClient(url)
        self.pool = pool
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.inflight = 0  # 보냈지만 아직 끝나지 않은 프레임 수
        self.overloaded = False

    async def infer(self, model: str, batch: np.ndarray, output: str) -> np.ndarray:
        inp = self.aio.InferInput("images", list(batch.shape), "UINT8")
        inp.set_data_from_numpy(batch)
        res = await self.client.infer(model, [inp], outputs=[self.aio.InferRequestedOutput(output)])
        return res.as_numpy(output)

    @staticmethod
    def prep(frame: np.ndarray):
        return letterbox(frame, POSE_HW), letterbox(frame, AID_HW)

    async def process(self, frame: np.ndarray, t_sched: float, out: list) -> None:
        try:
            loop = asyncio.get_running_loop()
            pose_lb, aid_lb = await loop.run_in_executor(self.executor, self.prep, frame)
            t_prep = time.perf_counter() - t_sched  # 전처리 스레드 대기 + 레터박스. 커지면 클라이언트 CPU가 병목
            pose_raw, _ = await asyncio.gather(self.infer("pose", pose_lb.image[None], "output0"),
                                               self.infer("aid", aid_lb.image[None], "output0"))
            boxes = decode_pose(pose_raw[0], pose_lb, frame.shape[:2], conf=0.1)["box"]
            crops = await loop.run_in_executor(self.executor, osnet_inputs, frame, boxes)
            if len(crops):
                await self.infer("osnet", crops, "embeddings")
            out.append((t_sched, time.perf_counter() - t_sched, len(crops), t_prep))
        finally:
            self.inflight -= 1

    async def camera(self, cam: int, t0: float, phase: float, n_frames: int, tasks: list, out: list,
                     limit: int) -> None:
        for n in range(n_frames):
            t_sched = t0 + phase + n * PERIOD
            delay = t_sched - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if self.inflight > limit:  # 과부하: 이 카메라 수는 실패가 확실하므로 모든 카메라가 보내기를 멈춘다
                self.overloaded = True
            if self.overloaded:
                return
            frame = self.pool[(cam * 37 + n) % len(self.pool)]
            self.inflight += 1  # 만드는 순간 센다(작업이 실제로 돌기 전에도 메모리를 잡을 수 있으므로)
            tasks.append(asyncio.create_task(self.process(frame, t_sched, out)))

    async def drain(self, tasks: list) -> None:
        """남은 요청이 끝날 때까지 기다린다(다음 측정에 끼어들지 않게). 너무 오래 걸리면 취소한다."""
        _, pending = await asyncio.wait(tasks, timeout=DRAIN_TIMEOUT) if tasks else (set(), set())
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def run(self, n_cams: int, warmup: float, measure: float, grace: float, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        phases = rng.uniform(0, PERIOD, n_cams)
        n_frames = int(np.ceil((warmup + measure) / PERIOD))
        tasks, out = [], []
        self.inflight, self.overloaded = 0, False  # 앞 실행에서 시작 전에 취소된 작업이 있어도 0부터 센다
        limit = OVERLOAD_PER_CAM * n_cams
        t0 = time.perf_counter() + 0.5
        await asyncio.gather(*[self.camera(c, t0, phases[c], n_frames, tasks, out, limit) for c in range(n_cams)])
        start, end = t0 + warmup, t0 + warmup + measure
        n_sent = sum(1 for c in range(n_cams) for n in range(n_frames) if start <= t0 + phases[c] + n * PERIOD < end)
        if self.overloaded:
            stopped_s = time.perf_counter() - t0
            await self.drain(tasks)
            lat = np.array([x for _, x, _, _ in out]) * 1000  # 멈추기 전까지 끝난 프레임 전체(참고용)
            return {"cameras": n_cams, "sent": n_sent, "finished": None, "unfinished": None,
                    "p50_ms": None, "p95_ms": None, "max_ms": float(lat.max()) if len(lat) else None,
                    "crops_mean": None, "prep_p95_ms": None, "overloaded": True,
                    "stopped_at_s": round(stopped_s, 1), "inflight_limit": limit, "realtime": False}
        wait = end + grace - time.perf_counter()
        _, pending = await asyncio.wait(tasks, timeout=max(wait, 0))
        window = [(lat, k, tp) for ts, lat, k, tp in out if start <= ts < end]
        if pending:  # 결과에는 '못 끝냄'으로 센다
            await self.drain(list(pending))
        lat = np.array([x for x, _, _ in window]) * 1000
        crops = np.array([k for _, k, _ in window])
        prep = np.array([tp for _, _, tp in window]) * 1000
        p95 = float(np.percentile(lat, 95)) if len(lat) else float("inf")
        unfinished = n_sent - len(window)
        return {"cameras": n_cams, "sent": n_sent, "finished": len(window), "unfinished": unfinished,
                "p50_ms": float(np.percentile(lat, 50)) if len(lat) else None, "p95_ms": p95,
                "max_ms": float(lat.max()) if len(lat) else None, "crops_mean": float(crops.mean()) if len(crops) else 0,
                "prep_p95_ms": float(np.percentile(prep, 95)) if len(prep) else None, "overloaded": False,
                "realtime": bool(p95 <= PERIOD * 1000 and unfinished == 0)}


async def main_async(args) -> None:
    paths = load_paths()
    pool = load_frame_pool(paths, args.clips, args.per_clip)
    bench = Bench(args.url, pool, args.workers)
    configs = {}
    for m in MODELS:
        cfg = await bench.client.get_model_config(m, as_json=True)
        configs[m] = {"dynamic_batching": "dynamic_batching" in cfg["config"],
                      "max_batch_size": cfg["config"].get("max_batch_size")}
    print(f"프레임 {len(pool)}장, 서버 설정: {configs}")
    await bench.run(2, warmup=2, measure=5, grace=5, seed=args.seed)  # 엔진·연결 데우기 (기록 안 함)

    results: dict[int, dict] = {}

    async def measure(n: int) -> bool:
        before = scrape_metrics(args.metrics)
        r = await bench.run(n, args.warmup, args.measure, args.grace, args.seed)
        after = scrape_metrics(args.metrics)
        diff = lambda key, m: after.get((key, m), 0) - before.get((key, m), 0)
        for m in MODELS:
            ex, cnt = diff("nv_inference_exec_count", m), diff("nv_inference_count", m)
            req = diff("nv_inference_request_success", m)
            r[f"{m}_batch_mean"] = cnt / ex if ex else None
            # 요청 하나가 서버에서 겪은 평균 대기열 시간과 계산 시간(같은 배치의 요청은 배치 계산 시간을 함께 겪음)
            r[f"{m}_queue_ms"] = diff("nv_inference_queue_duration_us", m) / req / 1000 if req else None
            r[f"{m}_compute_ms"] = diff("nv_inference_compute_infer_duration_us", m) / req / 1000 if req else None
        results[n] = r
        server = " ".join(f"{m} 배치 {r[f'{m}_batch_mean'] or 0:.2f}/대기 {r[f'{m}_queue_ms'] or 0:.0f}"
                          f"/계산 {r[f'{m}_compute_ms'] or 0:.0f}ms" for m in MODELS)
        if r["overloaded"]:
            head = f"과부하 중단({r['stopped_at_s']}초, 처리 중 {r['inflight_limit']}장 초과)"
        else:
            head = (f"p50 {r['p50_ms']:.0f}ms, p95 {r['p95_ms']:.0f}ms, 못 끝냄 {r['unfinished']}, "
                    f"전처리 p95 {r['prep_p95_ms']:.0f}ms")
        print(f"카메라 {n:3d}: {head} | {server} -> {'실시간' if r['realtime'] else '실패'}", flush=True)
        return r["realtime"]

    n, last_ok = 1, 0
    while n <= args.max_cams and await measure(n):
        last_ok, n = n, n * 2
    lo, hi = last_ok, min(n, args.max_cams + 1)  # lo는 성공, hi는 실패(또는 탐색 한계 + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if await measure(mid):
            lo = mid
        else:
            hi = mid
    summary = {"label": args.label, "server_config": configs, "max_realtime_cameras": lo,
               "at_max": results.get(lo), "first_fail": results.get(hi),
               "settings": {"warmup_s": args.warmup, "measure_s": args.measure, "grace_s": args.grace,
                            "seed": args.seed, "frames": len(pool), "client_workers": args.workers,
                            "overload_per_cam": OVERLOAD_PER_CAM},
               "runs": [results[k] for k in sorted(results)]}
    out = paths.work_dir / "serving" / f"bench_{args.label}.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"최대 실시간 카메라 수: {lo} -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="결과 이름 (예: batch, nobatch)")
    parser.add_argument("--url", default="localhost:8001")
    parser.add_argument("--metrics", default="http://localhost:8002/metrics")
    parser.add_argument("--clips", type=int, default=16, help="프레임을 뽑을 dev 클립 수")
    parser.add_argument("--per-clip", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8, help="전처리 스레드 수")
    parser.add_argument("--warmup", type=float, default=10.0)
    parser.add_argument("--measure", type=float, default=60.0)
    parser.add_argument("--grace", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cams", type=int, default=128)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
