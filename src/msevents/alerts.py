"""관제자에게 보낼 알림 문구를 만든다(최종 시스템, 데모).

알림 문구는 두 부분으로 나눈다.
1) 무엇이 언제 어디서: 시스템이 판정한 결과(이벤트 종류, 시각, 카메라, 보조기구 종류)를 고정된 틀로 쓴다.
2) 누구: VLM이 사람 크롭을 보고 쓴 인상착의 한 문장(옷, 머리, 착용물). 관제자가 화면에서 그 사람을 찾는 데 쓴다.

처음에는 VLM에게 얼굴·손 크롭만 주고 알림 문장 전체를 쓰게 했다. 그런데 VLM은 시스템의 판정을 모르기 때문에,
흡연 알림인데 "음료를 마시고 있다"처럼 판정과 반대되는 문장을 쓰는 경우가 있었다(test 56문장 중 10개).
판정은 탐지·판정 모듈이 책임지고, VLM은 판정을 바꾸지 않는 설명만 맡도록 역할을 나눴다(docs/design.md 10장).
"""

from __future__ import annotations

TITLES = {"entry": "교통약자 입장", "stop": "교통약자 5초 이상 정지", "smoking": "흡연 의심"}


def clock(seconds: float) -> str:
    """클립 안 시각(초)을 '분:초' 문자열로. 예: 75.4 -> '01:15'"""
    s = max(int(seconds), 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def aid_label(aid_classes: dict[str, int]) -> str | None:
    """트랙에 연결된 보조기구 종류를 관제자용 이름으로 바꾼다. 연결이 없으면 None.

    파이프라인은 목발과 지팡이를 구분하지 않는다(같은 연결 규칙, 같은 이벤트). 탐지기도 test 지팡이의 83%를
    목발로 불렀다(results.md 5.4). 그래서 둘은 '목발·지팡이' 하나로 쓰고, 휠체어만 따로 쓴다.
    휠체어 연결이 손에 드는 보조기구 연결보다 많으면 휠체어다.
    """
    wheel = int(aid_classes.get("wheelchair", 0))
    hand = int(aid_classes.get("crutches", 0)) + int(aid_classes.get("cane", 0))
    if wheel == 0 and hand == 0:
        return None
    return "휠체어" if wheel >= hand else "목발·지팡이"


def format_alert(kind: str, seconds: float, cameras: list[str], aid: str | None = None,
                 appearance: str | None = None) -> str:
    """알림 문구 한 줄.

    kind: entry | stop | smoking
    seconds: 이벤트 시각(클립 시작부터 초)
    cameras: 이 알림을 낸 카메라들(다중 시점 융합으로 묶인 시점). 첫 번째가 대표 카메라다.
    aid: 교통약자 알림의 보조기구 이름(aid_label 결과)
    appearance: VLM 인상착의 문장(없으면 생략)
    예: "[흡연 의심] 00:32 · 카메라 CB 외 2대 · 검은 상의를 입은 사람"
    """
    if kind not in TITLES:
        raise ValueError(f"알 수 없는 알림 종류: {kind}")
    if not cameras:
        raise ValueError("알림을 낸 카메라가 없다")
    where = f"카메라 {cameras[0]}" + (f" 외 {len(cameras) - 1}대" if len(cameras) > 1 else "")
    parts = [f"[{TITLES[kind]}] {clock(seconds)}", where]
    if aid and kind != "smoking":
        parts.append(aid)
    if appearance:
        parts.append(appearance.strip().rstrip("."))
    return " · ".join(parts)
