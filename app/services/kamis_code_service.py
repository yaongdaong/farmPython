
# services/kamis_code_service.py

from pathlib import Path
from openpyxl import load_workbook


# 현재 파일 위치를 기준으로 엑셀 경로 설정
BASE_DIR = Path(__file__).resolve().parents[1]
EXCEL_PATH = BASE_DIR / "data" / "kamis_codes.xlsx"


def normalize_code(value):
    """엑셀에서 읽은 코드를 문자열로 통일"""
    if value is None:
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    return str(value).strip()


def normalize_name(value):
    """품목명 비교 시 공백 차이 제거"""
    return str(value or "").strip().replace(" ", "")


def load_kamis_codes():
    """엑셀의 전체 품목·품종·등급 코드표 읽기"""

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"KAMIS 코드 엑셀 파일이 없습니다: {EXCEL_PATH}"
        )

    workbook = load_workbook(
        EXCEL_PATH,
        data_only=True,
        read_only=True
    )

    # 품목명별 코드 목록
    item_codes = {}

    # 품목 코드별 품종 목록
    variety_codes = {}

    # 품목 및 품종별 등급 목록
    grade_codes = {}

    try:
        # --------------------------------------------------
        # 1. 품목코드
        # --------------------------------------------------
        ws = workbook["품목코드"]

        for row in ws.iter_rows(min_row=2, values_only=True):
            category_cd, item_cd, item_nm = row[:3]

            if not item_nm:
                continue

            normalized_name = normalize_name(item_nm)

            item_info = {
                "ctgry_cd": normalize_code(category_cd),
                "item_cd": normalize_code(item_cd),
                "item_nm": str(item_nm).strip()
            }

            # 같은 품목명이 여러 번 등장해도 모두 보존
            item_list = item_codes.setdefault(
                normalized_name, []
            )

            # 완전히 동일한 코드 중복만 방지
            if item_info not in item_list:
                item_list.append(item_info)

        # --------------------------------------------------
        # 2. 품종코드
        # --------------------------------------------------
        ws = workbook["품종코드"]

        for row in ws.iter_rows(min_row=2, values_only=True):
            category_cd, item_cd, variety_cd, variety_nm = row[:4]

            if not item_cd or not variety_cd:
                continue

            key = (
                normalize_code(category_cd),
                normalize_code(item_cd)
            )

            variety_info = {
                "vrty_cd": normalize_code(variety_cd),
                "vrty_nm": str(variety_nm or "").strip()
            }

            variety_list = variety_codes.setdefault(key, [])

            if variety_info not in variety_list:
                variety_list.append(variety_info)

        # --------------------------------------------------
        # 3. 등급코드
        # --------------------------------------------------
        ws = workbook["등급코드"]

        for row in ws.iter_rows(min_row=2, values_only=True):
            category_cd, item_cd, variety_cd, grade_cd, grade_nm = row[:5]

            if not item_cd or not variety_cd or not grade_cd:
                continue

            key = (
                normalize_code(category_cd),
                normalize_code(item_cd),
                normalize_code(variety_cd)
            )

            grade_info = {
                "grd_cd": normalize_code(grade_cd),
                "grd_nm": str(grade_nm or "").strip()
            }

            grade_list = grade_codes.setdefault(key, [])

            if grade_info not in grade_list:
                grade_list.append(grade_info)

    finally:
        workbook.close()

    # 전체 품목 코드 행 수
    item_count = sum(
        len(items)
        for items in item_codes.values()
    )

    return {
        "items": item_codes,
        "varieties": variety_codes,
        "grades": grade_codes,
        "item_count": item_count
    }


# 프로그램 시작 후 코드표를 읽어서 보관
KAMIS_CODES = load_kamis_codes()


def find_kamis_items(crop_name):
    """
    작물명으로 KAMIS 품목 코드 전체 검색.

    동일한 품목명이 여러 코드에 등록되어 있으면
    모든 결과를 반환한다.
    """

    search_name = normalize_name(crop_name)

    if not search_name:
        return []

    matched_items = KAMIS_CODES["items"].get(
        search_name, []
    )

    results = []

    for item_info in matched_items:

        category_cd = item_info["ctgry_cd"]
        item_cd = item_info["item_cd"]

        key = (category_cd, item_cd)

        varieties = []

        for variety in KAMIS_CODES["varieties"].get(key, []):

            variety_cd = variety["vrty_cd"]

            grade_key = (
                category_cd,
                item_cd,
                variety_cd
            )

            varieties.append({
                **variety,
                "grades": KAMIS_CODES["grades"].get(
                    grade_key, []
                )
            })

        results.append({
            **item_info,
            "varieties": varieties
        })

    return results


def find_kamis_item(crop_name):
    """
    품목명이 하나의 코드에만 연결된 경우 반환.

    중복 품목명은 임의로 선택하지 않고 오류 발생.
    """

    results = find_kamis_items(crop_name)

    if not results:
        return None

    if len(results) > 1:
        duplicated_codes = [
            f"{item['ctgry_cd']}-{item['item_cd']}"
            for item in results
        ]

        raise ValueError(
            f"KAMIS 품목명이 중복됩니다: {crop_name} "
            f"/ 등록 코드: {', '.join(duplicated_codes)}"
        )

    return results[0]


def get_kamis_grades(category_cd, item_cd, variety_cd):
    """품목과 품종에 해당하는 등급 목록 조회"""

    key = (
        normalize_code(category_cd),
        normalize_code(item_cd),
        normalize_code(variety_cd)
    )

    return KAMIS_CODES["grades"].get(key, [])
