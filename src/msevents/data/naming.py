"""AI Hub 파일명에서 메타데이터(시나리오, 지점, 세션, 카메라)를 뽑아낸다.

파일명 예시
- 흡연:     C_3_10_10_BU_DYA_08-04_11-53-22_CA_RGB_DF2_F2
- 이동약자: C_3_14_01_BU_DYA_07-19_14-34-34_a_DF6_M2
            C_3_14_71_BU_DYB_10-13_10-45-53_CA_DF2_M4

밑줄(_)로 나눈 토큰의 뜻 (데이터 분석으로 확인한 것)
- [2]       행동 종류: 10 = 흡연, 14 = 이동약자
- [3]       시나리오 번호. 같은 영상이 번호만 다르게 두 번 들어간 경우가 있다.
- [4]_[5]   지역_지점 (예: BU_DYA). 지점마다 카메라 위치가 고정되어 있다.
- [6]_[7]   촬영 날짜_시각. 지점과 합치면 '세션 키'가 된다.
            같은 세션 키 = 같은 순간을 서로 다른 카메라로 찍은 다중 시점 묶음.
- [8]       카메라 코드 (CA~CF 또는 a~f)
- 마지막    출연자 코드 (성별 F/M + 연령대 숫자로 보인다. 분석에는 쓰지 않는다)
"""

from __future__ import annotations

from dataclasses import dataclass

# 행동 종류 코드 -> 이 프로젝트에서 쓰는 시나리오 이름
SCENARIO_BY_CODE = {"10": "smoking", "14": "mobility"}


@dataclass(frozen=True)
class ClipName:
    """파일명 하나를 해석한 결과."""

    clip_id: str  # 확장자를 뺀 파일명 전체 (클립을 구분하는 고유 키)
    scenario: str  # "smoking" 또는 "mobility"
    scenario_no: int  # 시나리오 번호
    store: str  # 지역_지점 (예: BU_DYA)
    session: str  # 지역_지점_날짜_시각 (다중 시점 묶음의 키)
    camera: str  # 카메라 코드
    actor_code: str  # 출연자 코드


def parse_clip_name(stem: str) -> ClipName:
    """확장자 없는 파일명을 해석한다. 형식이 다르면 ValueError를 낸다."""
    tokens = stem.split("_")
    if len(tokens) < 11 or tokens[0] != "C" or tokens[1] != "3":
        raise ValueError(f"예상하지 못한 파일명 형식: {stem}")
    scenario = SCENARIO_BY_CODE.get(tokens[2])
    if scenario is None:
        raise ValueError(f"알 수 없는 행동 코드 {tokens[2]!r}: {stem}")
    region, branch, date, time = tokens[4], tokens[5], tokens[6], tokens[7]
    return ClipName(
        clip_id=stem,
        scenario=scenario,
        scenario_no=int(tokens[3]),
        store=f"{region}_{branch}",
        session=f"{region}_{branch}_{date}_{time}",
        camera=tokens[8],
        actor_code=tokens[-1],
    )
