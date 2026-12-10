# ai_service.py: AI 비전 모델을 통한 병해충 진단 및 처방 로직을 담당합니다.
import asyncio
from bisect import bisect_left, bisect_right
from collections import defaultdict
from copy import deepcopy
from datetime import date, datetime, timedelta
import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import httpx
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app import config as app_config
from app.config import MODEL_PATH, SERVICE_KEY
from app.models import Crop  # noqa: F401
from app.services.kamis_code_service import find_kamis_items

logger = logging.getLogger(__name__)
KST = ZoneInfo("Asia/Seoul")

PEST_MODEL_PATH: Optional[Path] = getattr(app_config, "PEST_MODEL_PATH", None)

# ==========================================
# KAMIS 가격 데이터 메모리 캐시
# ==========================================
_KAMIS_PRICE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

# 6시간 동안 같은 작물의 가격 데이터 재사용
_KAMIS_CACHE_TTL_SECONDS = 6 * 60 * 60
_KAMIS_FALLBACK_MAX_PAGES = 50
_KAMIS_PAGE_SIZE = 500
_KAMIS_CONCURRENCY = 5

TORCH_AVAILABLE = True

try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
except ImportError:
    TORCH_AVAILABLE = False


def _today_kst() -> date:
    """한국 시간(KST) 기준 오늘 날짜를 반환합니다."""
    return datetime.now(KST).date()


def _safe_year_date(year: int, month: int, day: int) -> Optional[date]:
    """윤년 2월 29일 등 존재하지 않는 날짜를 안전하게 보정합니다."""
    try:
        return date(year, month, day)
    except ValueError:
        if month == 2 and day == 29:
            return date(year, 2, 28)
        return None


def _parse_iso_or_ymd_date(raw_date: Any) -> Optional[date]:
    """'YYYYMMDD' 또는 ISO 날짜 문자열을 date 객체로 변환합니다."""
    if raw_date is None:
        return None
    if isinstance(raw_date, date) and not isinstance(raw_date, datetime):
        return raw_date
    if isinstance(raw_date, datetime):
        return raw_date.date()

    date_text = str(raw_date).strip().replace("/", "-")
    if not date_text:
        return None

    if len(date_text) == 8 and date_text.isdigit():
        return date(int(date_text[:4]), int(date_text[4:6]), int(date_text[6:8]))

    return date.fromisoformat(date_text[:10])


# ==========================================
# 1. 날씨 예측 LSTM 모델 및 엔진
# ==========================================
if TORCH_AVAILABLE:
    class WeatherLSTM(nn.Module):
        def __init__(self, input_size=4, hidden_size=64, num_layers=2, output_days=30):
            super(WeatherLSTM, self).__init__()
            self.lstm = nn.LSTM(
                input_size,
                hidden_size,
                num_layers,
                batch_first=True,
                dropout=0.2 if num_layers > 1 else 0.0,
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_days),
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
else:
    class WeatherLSTM:  # type: ignore[no-redef]
        pass


class WeatherPredictorEngine:
    def __init__(self, model_path: Optional[Path]):
        self.model_path = Path(model_path) if model_path is not None else Path("")
        self.model = None
        self.output_days = 30

        if TORCH_AVAILABLE and str(self.model_path) and self.model_path.is_file():
            try:
                self.model = WeatherLSTM(
                    input_size=4,
                    hidden_size=64,
                    output_days=self.output_days,
                )
                self.model.load_state_dict(
                    torch.load(self.model_path, map_location=torch.device("cpu"))
                )
                self.model.eval()
                logger.info("날씨 예측 LSTM 모델 로드 완료: %s", self.model_path)
            except Exception as e:
                self.model = None
                logger.warning("날씨 모델 로드 실패: %s", e)

    def predict_future_temps(self, recent_weather: List[Any], base_avg_temp: float) -> List[float]:
        if TORCH_AVAILABLE and self.model is not None and len(recent_weather) >= 7:
            try:
                feature_matrix = []
                for w in recent_weather[-14:]:
                    raw_temp = getattr(w, "avg_temp", None)
                    if raw_temp is None:
                        raw_temp = getattr(w, "temp", None)
                    if raw_temp is None:
                        raw_temp = getattr(w, "avgTa", base_avg_temp)

                    humidity = getattr(w, "humidity", getattr(w, "avgRhm", 60.0))
                    rain = getattr(w, "rain", getattr(w, "sumRn", 0.0))
                    sol_hours = getattr(w, "solHours", getattr(w, "sumSsHr", 6.0))

                    feature_matrix.append([
                        float(raw_temp if raw_temp is not None else base_avg_temp),
                        float(humidity if humidity is not None else 60.0),
                        float(rain if rain is not None else 0.0),
                        float(sol_hours if sol_hours is not None else 6.0),
                    ])

                input_tensor = torch.tensor([feature_matrix], dtype=torch.float32)
                with torch.no_grad():
                    predictions = self.model(input_tensor).squeeze(0).cpu().numpy().tolist()
                    return [round(float(p), 1) for p in predictions]
            except Exception as e:
                logger.warning("LSTM 추론 오류: %s", e)

        logger.warning("학습된 날씨 LSTM 모델이 없어 기온 예측을 수행할 수 없습니다.")
        return []


# ==========================================
# 2. PyTorch 비전 모델 기반 병해충 진단 엔진
# ==========================================
class PestDiagnosisEngine:
    def __init__(self, pest_model_path: Optional[Path] = None):
        self.model = None
        self.device = torch.device("cpu") if TORCH_AVAILABLE else None
        self.transform = None

        # 질병 분류 클래스 매핑 테이블
        self.disease_mapping: Dict[int, Dict[str, str]] = {
            0: {
                "name": "마늘 잎고라병",
                "prescription": (
                    "초기 발병 상태입니다. 피해 잎을 제거하고 다이센M-45 수화제를 "
                    "1,000배 희석하여 7일 간격으로 살포하세요."
                ),
            },
            1: {
                "name": "고추 탄저병",
                "prescription": (
                    "고온다습한 환경에서 발생하기 쉽습니다. 감염 과실을 즉시 제거하고 "
                    "보호살균제를 살포하세요."
                ),
            },
            2: {
                "name": "토마토 잿빛곰팡이병",
                "prescription": (
                    "하우스 내 환기를 철저히 하고 습도를 낮추며, 전용 등록 약제를 "
                    "관부 중심으로 살포하세요."
                ),
            },
            3: {
                "name": "정상 (건강한 작물)",
                "prescription": (
                    "병해충 징후가 발견되지 않았습니다. 현재의 적정 시비 및 관수 "
                    "관리 상태를 유지하세요."
                ),
            },
        }

        if TORCH_AVAILABLE:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

            model_file = Path(pest_model_path) if pest_model_path else None
            if model_file and model_file.is_file():
                try:
                    net = models.resnet18(weights=None)
                    num_ftrs = net.fc.in_features
                    net.fc = nn.Linear(num_ftrs, len(self.disease_mapping))

                    state_dict = torch.load(model_file, map_location=self.device)
                    if isinstance(state_dict, dict) and "state_dict" in state_dict:
                        state_dict = state_dict["state_dict"]

                    net.load_state_dict(state_dict)
                    net.to(self.device)
                    net.eval()
                    self.model = net
                    logger.info("학습된 병해충 모델 로드 완료: %s", model_file)
                except Exception:
                    self.model = None
                    logger.exception("병해충 모델 로드 실패")
            else:
                logger.warning("병해충 학습 모델 파일이 없어 진단 기능을 비활성화합니다.")

    def predict_pest(self, image_path: str) -> Dict[str, Any]:
        """학습된 병해충 모델로 진단한다."""
        if not TORCH_AVAILABLE or self.model is None or self.transform is None:
            return {
                "success": False,
                "disease_name": None,
                "probability": None,
                "prescription": None,
                "message": "학습된 병해충 진단 모델을 사용할 수 없습니다.",
            }

        try:
            with Image.open(image_path) as img:
                rgb_image = img.convert("RGB")
                input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                prob, pred_idx = torch.max(probabilities, dim=1)

            class_id = int(pred_idx.item())
            confidence = float(prob.item())
            disease_info = self.disease_mapping.get(class_id)

            if disease_info is None:
                return {
                    "success": False,
                    "disease_name": None,
                    "probability": None,
                    "prescription": None,
                    "message": "진단 결과에 해당하는 병해충 정보가 없습니다.",
                }

            return {
                "success": True,
                "disease_name": disease_info["name"],
                "probability": round(confidence, 4),
                "prescription": disease_info["prescription"],
            }
        except Exception:
            logger.exception("병해충 이미지 추론 실패")
            return {
                "success": False,
                "disease_name": None,
                "probability": None,
                "prescription": None,
                "message": "이미지 분석 중 오류가 발생했습니다.",
            }


# 전역 인스턴스 선언 (외부 라우터에서 임포트하여 사용)
predictor = WeatherPredictorEngine(MODEL_PATH)
pest_predictor = PestDiagnosisEngine(PEST_MODEL_PATH)


def _detect_cultivation_type(
    cultivation_type: Optional[str] = None,
    crop_obj: Optional[Any] = None,
    extra_text: Optional[str] = None,
) -> str:
    """재배 방식('open_field' | 'greenhouse')을 판별합니다."""
    raw_type = (
        cultivation_type
        or getattr(crop_obj, "cultivation_type", None)
        or getattr(crop_obj, "growing_type", None)
        or ""
    )
    normalized_type = str(raw_type).strip().lower()

    if normalized_type in {"greenhouse", "하우스", "시설", "비닐하우스", "유리온실"}:
        return "greenhouse"
    if normalized_type in {"open_field", "노지"}:
        return "open_field"

    combined_text = " ".join(
        part.strip().lower()
        for part in [
            raw_type,
            getattr(crop_obj, "name", "") or "",
            getattr(crop_obj, "memo", "") or "",
            extra_text or "",
        ]
        if part and str(part).strip()
    )
    if any(keyword in combined_text for keyword in ("하우스", "시설", "온실", "greenhouse")):
        return "greenhouse"

    return "open_field"


def _parse_price(val: object) -> Optional[int]:
    """문자열/숫자 가격을 정수로 변환합니다. 값이 없으면 None을 반환합니다."""
    if val is None:
        return None
    cleaned = str(val).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        parsed = int(float(cleaned))
        return parsed if parsed > 0 else None
    except (ValueError, TypeError):
        return None


def _extract_kamis_items(payload: dict) -> list[dict]:
    """KAMIS JSON 응답 구조에서 품목 리스트를 안전하게 추출합니다."""
    if not isinstance(payload, dict):
        return []

    response_obj = payload.get("response")
    if isinstance(response_obj, dict):
        body = response_obj.get("body", {})
        items = body.get("items", []) if isinstance(body, dict) else []
    else:
        items = payload.get("items", payload.get("data", []))

    if isinstance(items, dict):
        item_list = items.get("item", [])
        if isinstance(item_list, dict):
            return [item_list]
        return item_list if isinstance(item_list, list) else []

    if isinstance(items, list):
        return [x for x in items if isinstance(x, dict)]

    return []


async def _fetch_kamis_page(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    url: str,
    base_params: dict,
    page_no: int,
) -> tuple[int, list[dict]]:
    """KAMIS 가격 API의 단일 페이지를 비동기로 조회합니다."""
    params = {
        **base_params,
        "pageNo": str(page_no),
    }

    async with semaphore:
        response = await client.get(
            url,
            params=params,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        data = response.json()

    if isinstance(data, dict) and "OpenAPI_ServiceResponse" in data:
        error_info = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        raise RuntimeError(f"KAMIS API 오류: {error_info}")

    body = (
        data.get("response", {}).get("body", {})
        if isinstance(data, dict)
        else {}
    ) or (data.get("body", {}) if isinstance(data, dict) else {})

    items = _extract_kamis_items(data if isinstance(data, dict) else {})
    total_count = int(body.get("totalCount") or 0) if isinstance(body, dict) else 0

    return total_count, items


def _append_unique_kamis_items(
    raw_items: list[dict],
    seen_records: set,
    all_items: list[dict],
) -> None:
    """중복 레코드를 걸러내며 수집 목록에 추가합니다."""
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        record_key = (
            item.get("exmn_ymd"),
            item.get("se_cd"),
            item.get("ctgry_cd"),
            item.get("item_cd"),
            item.get("vrty_cd"),
            item.get("grd_cd"),
            item.get("sgg_cd"),
            item.get("mrkt_cd"),
            item.get("exmn_dd_cnvs_prc"),
        )

        if record_key in seen_records:
            continue

        seen_records.add(record_key)
        all_items.append(item)


async def fetch_kamis_three_year_prices(crop_name: str) -> dict:
    """
    KAMIS 최근 3개년 실제 도매가격 수집 및 집계.

    처리:
    1. 작물명으로 KAMIS 품목 코드 자동 검색
    2. 중품 등급이 존재하는 품목 코드 확인
    3. 최근 3년간 도매가격 전체 페이지 수집
    4. 품종별 중품 코드에 해당하는 데이터만 필터링
    5. 날짜별 시장 가격 산술평균
    6. 연월별 및 월별 계절 패턴 계산

    미래 가격은 예측하지 않는다.
    """
    logger.info("KAMIS 3개년 가격 분석 시작: %s", crop_name)

    normalized_crop = str(crop_name or "").strip()
    total_start = time.perf_counter()

    if not normalized_crop:
        return {
            "success": False,
            "message": "작물명이 없습니다.",
        }

    cached = _KAMIS_PRICE_CACHE.get(normalized_crop)
    if cached:
        cached_time, cached_data = cached
        if time.monotonic() - cached_time < _KAMIS_CACHE_TTL_SECONDS:
            logger.info(
                "KAMIS 캐시 사용: %s (%.2f초)",
                normalized_crop,
                time.perf_counter() - total_start,
            )
            return deepcopy(cached_data)

    # 1. KAMIS 품목 코드 자동 검색
    try:
        step_start = time.perf_counter()
        candidates = find_kamis_items(normalized_crop)
        logger.info("KAMIS 품목 코드 검색 완료 (%.2f초)", time.perf_counter() - step_start)
    except Exception as e:
        logger.exception("KAMIS 품목 코드 검색 오류")
        return {
            "success": False,
            "message": f"품목 코드 검색 오류: {str(e)}",
        }

    if not candidates:
        return {
            "success": False,
            "message": f"KAMIS 품목 코드가 없습니다: {normalized_crop}",
        }

    # 2. 중품 등급이 존재하는 품목 코드만 확인
    eligible_candidates = []
    for candidate in candidates:
        valid_pairs = set()
        for variety in candidate.get("varieties", []):
            variety_cd = str(variety.get("vrty_cd", "")).strip()
            for grade in variety.get("grades", []):
                grade_name = str(grade.get("grd_nm", "")).strip()
                grade_cd = str(grade.get("grd_cd", "")).strip()
                if grade_name == "중품" and variety_cd and grade_cd:
                    valid_pairs.add((variety_cd, grade_cd))

        if valid_pairs:
            eligible_candidates.append({
                **candidate,
                "middle_grade_pairs": valid_pairs,
            })

    if not eligible_candidates:
        return {
            "success": False,
            "message": f"{normalized_crop}에 해당하는 KAMIS 중품 등급 코드가 없습니다.",
        }

    if len(eligible_candidates) > 1:
        ambiguous_codes = [
            f"{item['ctgry_cd']}-{item['item_cd']}"
            for item in eligible_candidates
        ]
        logger.warning("KAMIS 품목 코드 선택 불가: %s", ambiguous_codes)
        return {
            "success": False,
            "message": (
                "중품 가격 조회가 가능한 품목 코드가 여러 개입니다. "
                "품목 코드 선택이 필요합니다."
            ),
            "candidate_codes": ambiguous_codes,
        }

    codes = eligible_candidates[0]
    category_cd = codes["ctgry_cd"]
    item_cd = codes["item_cd"]
    middle_grade_pairs = codes["middle_grade_pairs"]

    logger.info(
        "KAMIS 코드 선택: 작물=%s, 부류=%s, 품목=%s, 중품 품종·등급 조합=%d개",
        normalized_crop,
        category_cd,
        item_cd,
        len(middle_grade_pairs),
    )

    # 3. 최근 3개년 날짜 설정
    today = _today_kst()
    start_date = _safe_year_date(today.year - 3, today.month, today.day) or date(
        today.year - 3, today.month, 28
    )
    start_ymd = start_date.strftime("%Y%m%d")
    end_ymd = today.strftime("%Y%m%d")

    logger.info("KAMIS 조회 기간: %s ~ %s", start_ymd, end_ymd)

    # 4. KAMIS API 전체 페이지 수집 (병렬화)
    url = "https://apis.data.go.kr/B552845/perDay/price"
    base_params = {
        "serviceKey": SERVICE_KEY,
        "returnType": "JSON",
        "numOfRows": str(_KAMIS_PAGE_SIZE),
        "cond[exmn_ymd::GTE]": start_ymd,
        "cond[exmn_ymd::LTE]": end_ymd,
        "cond[se_cd::EQ]": "02",
        "cond[ctgry_cd::EQ]": category_cd,
        "cond[item_cd::EQ]": item_cd,
    }

    semaphore = asyncio.Semaphore(_KAMIS_CONCURRENCY)
    all_items: List[Dict[str, Any]] = []
    seen_records = set()

    try:
        fetch_start = time.perf_counter()
        async with httpx.AsyncClient(timeout=30.0) as client:
            total_count, first_items = await _fetch_kamis_page(
                client=client,
                semaphore=semaphore,
                url=url,
                base_params=base_params,
                page_no=1,
            )

            if not first_items:
                logger.info("KAMIS 1페이지 데이터 없음")
            else:
                _append_unique_kamis_items(first_items, seen_records, all_items)
                logger.info(
                    "KAMIS 수집: 1페이지 / 누적 %d건 / 전체 %d건",
                    len(all_items),
                    total_count,
                )

                if total_count > 0:
                    total_pages = math.ceil(total_count / _KAMIS_PAGE_SIZE)
                elif len(first_items) >= _KAMIS_PAGE_SIZE:
                    total_pages = _KAMIS_FALLBACK_MAX_PAGES
                else:
                    total_pages = 1

                if total_pages > 1 and len(first_items) >= _KAMIS_PAGE_SIZE:
                    tasks = [
                        _fetch_kamis_page(
                            client=client,
                            semaphore=semaphore,
                            url=url,
                            base_params=base_params,
                            page_no=page_no,
                        )
                        for page_no in range(2, total_pages + 1)
                    ]

                    for coro in asyncio.as_completed(tasks):
                        _, page_items = await coro
                        if not page_items:
                            continue
                        _append_unique_kamis_items(page_items, seen_records, all_items)

                logger.info(
                    "KAMIS 전체 페이지 수집 완료 (%.2f초 / 누적 %d건)",
                    time.perf_counter() - fetch_start,
                    len(all_items),
                )
    except Exception as e:
        logger.exception("KAMIS 3개년 가격 데이터 수집 실패")
        return {
            "success": False,
            "message": str(e),
        }

    # 5. 품종별 중품 데이터 필터링 및 날짜 변환
    aggregate_start = time.perf_counter()
    daily_prices: Dict[date, List[int]] = defaultdict(list)
    daily_record_counts: Dict[date, int] = defaultdict(int)
    variety_record_counts: Dict[str, int] = defaultdict(int)

    for item in all_items:
        if str(item.get("item_cd", "")).strip() != str(item_cd).strip():
            continue
        if str(item.get("ctgry_cd", "")).strip() != str(category_cd).strip():
            continue
        if str(item.get("se_cd", "")).strip() != "02":
            continue

        variety_cd = str(item.get("vrty_cd", "")).strip()
        grade_cd = str(item.get("grd_cd", "")).strip()

        if (variety_cd, grade_cd) not in middle_grade_pairs:
            continue

        raw_date = item.get("exmn_ymd")
        raw_price = item.get("exmn_dd_cnvs_prc")
        if not raw_date or raw_price is None:
            continue

        try:
            price = _parse_price(raw_price)
            if price is None or price <= 0:
                continue

            price_date = _parse_iso_or_ymd_date(raw_date)
            if price_date is None or not (start_date <= price_date <= today):
                continue

            daily_prices[price_date].append(price)
            daily_record_counts[price_date] += 1
            variety_record_counts[variety_cd] += 1
        except (ValueError, TypeError) as e:
            logger.warning(
                "KAMIS 가격 변환 실패: 날짜=%s, 가격=%s, 오류=%s",
                raw_date,
                raw_price,
                e,
            )
            continue

    if not daily_prices:
        return {
            "success": False,
            "message": "최근 3년간 조회 조건에 해당하는 중품 가격 데이터가 없습니다.",
            "collected_count": len(all_items),
        }

    logger.info("KAMIS 데이터 필터링 완료 (%.2f초)", time.perf_counter() - aggregate_start)

    # 6. 날짜별 전국 수집 시장 평균
    daily_averages = {
        price_date: round(sum(prices) / len(prices))
        for price_date, prices in daily_prices.items()
    }

    # 7. 연월별 평균가격 계산
    monthly_data: Dict[str, List[int]] = defaultdict(list)
    for price_date, daily_price in daily_averages.items():
        month_key = price_date.strftime("%Y-%m")
        monthly_data[month_key].append(daily_price)

    monthly_averages = [
        {
            "month": month_key,
            "average_price": round(sum(monthly_data[month_key]) / len(monthly_data[month_key])),
            "observed_days": len(monthly_data[month_key]),
        }
        for month_key in sorted(monthly_data.keys())
    ]

    # 8. 3개년 월별 계절 패턴 계산
    seasonal_data: Dict[int, List[int]] = defaultdict(list)
    for month_info in monthly_averages:
        month_number = int(month_info["month"].split("-")[1])
        seasonal_data[month_number].append(month_info["average_price"])

    seasonal_monthly_averages = [
        {
            "month": month_number,
            "average_price": round(
                sum(seasonal_data[month_number]) / len(seasonal_data[month_number])
            ),
            "years_observed": len(seasonal_data[month_number]),
        }
        for month_number in range(1, 13)
        if seasonal_data.get(month_number)
    ]

    # 9. 최신 실제 가격 확인
    latest_date = max(daily_averages.keys())
    latest_price = daily_averages[latest_date]

    logger.info(
        "KAMIS 3개년 분석 완료: 원본=%d건, 중품=%d건, 가격 조사일=%d일, 최신 가격=%d원/kg",
        len(all_items),
        sum(len(v) for v in daily_prices.values()),
        len(daily_averages),
        latest_price,
    )

    result = {
        "success": True,
        "crop_name": normalized_crop,
        "ctgry_cd": category_cd,
        "item_cd": item_cd,
        "start_date": start_date.isoformat(),
        "end_date": today.isoformat(),
        "collected_count": len(all_items),
        "valid_price_count": sum(len(prices) for prices in daily_prices.values()),
        "observed_days": len(daily_averages),
        "latest_date": latest_date.isoformat(),
        "current_price": latest_price,
        "daily_averages": {
            d.isoformat(): price
            for d, price in sorted(daily_averages.items())
        },
        "monthly_averages": monthly_averages,
        "seasonal_monthly_averages": seasonal_monthly_averages,
        "variety_record_counts": dict(variety_record_counts),
        "market_name": "전국 주요 도매시장 수집 데이터 평균",
        "unit": "원/kg",
        "price_scope": (
            "품종 미지정: 코드표에서 확인된 중품 품종의 "
            "수집 가격을 통합 집계"
        ),
        "forecast_available": False,
    }

    _KAMIS_PRICE_CACHE[normalized_crop] = (
        time.monotonic(),
        deepcopy(result),
    )

    return result


async def fetch_and_calculate_market_prediction(
    db: Optional[Session] = None,
    crop_name: Optional[str] = None,
    estimated_harvest_date: Optional[str] = None,
    expected_yield_kg: Optional[float] = None,
) -> dict:
    """
    KAMIS 최근 3개년 일별 가격을 이용해
    최근 시세, 3개년 통계, 수확 시기별 가격 추정,
    예상 매출을 계산한다.

    가격 추정 방식:
    과거 3개년의 예상 수확일 전후 15일 가격을
    연도별 평균한 뒤, 연도별 평균의 평균을 계산한다.
    """
    if not crop_name or not crop_name.strip():
        return {
            "success": False,
            "message": "작물명이 전달되지 않았습니다.",
            "current_market": None,
            "recent_market": None,
            "three_year_analysis": None,
            "daily_prices": [],
        }

    resolved_crop_name = crop_name.strip()

    try:
        price_result = await fetch_kamis_three_year_prices(resolved_crop_name)

        if not price_result.get("success"):
            return {
                "success": False,
                "crop_name": resolved_crop_name,
                "message": price_result.get(
                    "message",
                    "KAMIS 가격 데이터를 가져오지 못했습니다.",
                ),
                "current_market": None,
                "recent_market": None,
                "three_year_analysis": None,
                "daily_prices": [],
            }

        daily_prices = [
            {
                "date": date.fromisoformat(date_text),
                "price": float(price),
            }
            for date_text, price in price_result["daily_averages"].items()
            if price is not None and float(price) > 0
        ]
        daily_prices.sort(key=lambda x: x["date"])

        if not daily_prices:
            return {
                "success": False,
                "crop_name": resolved_crop_name,
                "message": "유효한 일별 가격 데이터가 없습니다.",
                "current_market": None,
                "recent_market": None,
                "three_year_analysis": None,
                "daily_prices": [],
            }

        prices_by_year: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for item in daily_prices:
            prices_by_year[item["date"].year].append(item)

        latest = daily_prices[-1]
        latest_date = latest["date"]
        current_price = latest["price"]
        previous_price = daily_prices[-2]["price"] if len(daily_prices) >= 2 else None

        diff_percent = None
        if previous_price and previous_price > 0:
            diff_percent = round(
                (current_price - previous_price) / previous_price * 100,
                2,
            )

        current_market = {
            "date": latest_date.isoformat(),
            "current_price": current_price,
            "previous_price": previous_price,
            "diff_percent": diff_percent,
            "unit": "원/kg",
        }

        recent_market: Dict[str, Optional[Dict[str, Any]]] = {}
        for period in (7, 30):
            start_date = latest_date - timedelta(days=period - 1)
            period_prices = [
                item for item in daily_prices
                if start_date <= item["date"] <= latest_date
            ]

            if period_prices:
                highest = max(period_prices, key=lambda x: x["price"])
                lowest = min(period_prices, key=lambda x: x["price"])
                average_price = sum(item["price"] for item in period_prices) / len(period_prices)

                recent_market[f"{period}_days"] = {
                    "start_date": start_date.isoformat(),
                    "end_date": latest_date.isoformat(),
                    "observed_days": len(period_prices),
                    "average_price": round(average_price, 2),
                    "highest_price": highest["price"],
                    "highest_date": highest["date"].isoformat(),
                    "lowest_price": lowest["price"],
                    "lowest_date": lowest["date"].isoformat(),
                }
            else:
                recent_market[f"{period}_days"] = None

        three_year_highest = max(daily_prices, key=lambda x: x["price"])
        three_year_lowest = min(daily_prices, key=lambda x: x["price"])

        three_year_analysis = {
            "start_date": price_result["start_date"],
            "end_date": price_result["end_date"],
            "collected_count": price_result["collected_count"],
            "valid_price_count": price_result["valid_price_count"],
            "observed_days": len(daily_prices),
            "highest_price": three_year_highest["price"],
            "highest_date": three_year_highest["date"].isoformat(),
            "lowest_price": three_year_lowest["price"],
            "lowest_date": three_year_lowest["date"].isoformat(),
            "monthly_averages": price_result["monthly_averages"],
            "seasonal_monthly_averages": price_result["seasonal_monthly_averages"],
            "variety_record_counts": price_result.get("variety_record_counts", {}),
            "price_scope": price_result.get("price_scope"),
        }

        predicted_harvest_price = None
        predicted_revenue = None
        forecast_available = False
        forecast_info = None

        if estimated_harvest_date:
            normalized_date = (
                estimated_harvest_date
                .replace("년", "-")
                .replace("월", "-")
                .replace("일", "")
            )
            normalized_date = "".join(normalized_date.split()).split("T")[0]

            try:
                target_date = date.fromisoformat(normalized_date)
                yearly_price_groups: Dict[int, Dict[str, Any]] = {}
                historical_years = sorted(
                    year for year in prices_by_year if year < target_date.year
                )

                for year in historical_years:
                    reference_date = _safe_year_date(
                        year, target_date.month, target_date.day
                    )
                    if reference_date is None:
                        continue

                    window_start = reference_date - timedelta(days=15)
                    window_end = reference_date + timedelta(days=15)

                    matching_prices = [
                        item["price"]
                        for item in prices_by_year.get(year, [])
                        if window_start <= item["date"] <= window_end
                    ]

                    if matching_prices:
                        yearly_price_groups[year] = {
                            "average_price": sum(matching_prices) / len(matching_prices),
                            "observed_days": len(matching_prices),
                        }

                if len(yearly_price_groups) >= 2:
                    yearly_averages = [
                        data["average_price"] for data in yearly_price_groups.values()
                    ]
                    predicted_harvest_price = round(
                        sum(yearly_averages) / len(yearly_averages)
                    )

                    if expected_yield_kg is not None and expected_yield_kg > 0:
                        predicted_revenue = round(predicted_harvest_price * expected_yield_kg)

                    forecast_available = True
                    forecast_info = {
                        "method": "historical_seasonal_average",
                        "window_days": 15,
                        "historical_years": list(yearly_price_groups.keys()),
                        "yearly_averages": {
                            str(year): round(data["average_price"], 2)
                            for year, data in yearly_price_groups.items()
                        },
                        "observed_days": sum(
                            data["observed_days"] for data in yearly_price_groups.values()
                        ),
                        "description": (
                            "과거 각 연도의 예상 수확일 전후 15일 "
                            "평균 가격을 연도별로 계산한 후 평균한 "
                            "계절성 기반 가격 추정치입니다."
                        ),
                    }
            except ValueError:
                logger.warning("예상 수확일 형식 오류: %s", estimated_harvest_date)

        chart_daily_prices = [
            {
                "date": item["date"].isoformat(),
                "price": item["price"],
            }
            for item in daily_prices
        ]

        seven_days_info = recent_market.get("7_days")
        week_before_price = (
            seven_days_info.get("average_price")
            if isinstance(seven_days_info, dict)
            else None
        )

        return {
            "success": True,
            "crop_name": resolved_crop_name,
            "estimated_harvest_date": estimated_harvest_date,
            "expected_yield_kg": expected_yield_kg,
            "current_market": current_market,
            "recent_market": recent_market,
            "three_year_analysis": three_year_analysis,
            "daily_prices": chart_daily_prices,
            "current_price": current_price,
            "diff_percent": diff_percent,
            "week_before_price": week_before_price,
            "predicted_harvest_price": predicted_harvest_price,
            "predicted_revenue": predicted_revenue,
            "forecast_available": forecast_available,
            "forecast_type": (
                "historical_seasonal_estimate"
                if forecast_available
                else None
            ),
            "forecast_info": forecast_info,
            "next_week_price": None,
            "optimal_date": None,
            "message": (
                "과거 계절별 가격을 이용한 수확 시기 가격 추정이 완료되었습니다."
                if forecast_available
                else "최근 시세 및 3개년 분석은 완료되었으나, 수확 시기 가격을 추정할 과거 자료가 부족합니다."
            ),
        }

    except Exception as e:
        logger.exception("KAMIS 시장 가격 분석 오류")
        return {
            "success": False,
            "crop_name": resolved_crop_name,
            "message": f"시장 가격 분석 실패: {str(e)}",
            "current_market": None,
            "recent_market": None,
            "three_year_analysis": None,
            "daily_prices": [],
        }


def _build_year_price_index(
    records: list[dict],
) -> tuple[list[date], list[float]]:
    """연도별 가격 목록을 날짜순 정렬하고 누적합 배열을 생성합니다."""
    ordered_records = sorted(records, key=lambda x: x["date"])
    sorted_dates = [item["date"] for item in ordered_records]
    prefix_sums = [0.0] * (len(ordered_records) + 1)

    for idx, item in enumerate(ordered_records):
        prefix_sums[idx + 1] = prefix_sums[idx] + item["price"]

    return sorted_dates, prefix_sums


def _query_window_stats(
    sorted_dates: list[date],
    prefix_sums: list[float],
    window_start: date,
    window_end: date,
) -> tuple[int, float]:
    """정렬된 날짜 배열과 누적합으로 [window_start, window_end] 건수와 평균을 계산합니다."""
    left_idx = bisect_left(sorted_dates, window_start)
    right_idx = bisect_right(sorted_dates, window_end)
    count = right_idx - left_idx

    if count <= 0:
        return 0, 0.0

    total = prefix_sums[right_idx] - prefix_sums[left_idx]
    return count, total / count


def backtest_seasonal_price_model(
    daily_prices: list,
    test_year: int = 2026,
    window_days: int = 15,
    min_history_years: int = 2,
    min_observations: int = 5,
    min_year_records: int = 200,
) -> dict:
    """
    과거 계절성 가격 추정 모델의 백테스트.

    예측:
        test_year 이전 연도의 동일 월·일 ± window_days
        평균 가격을 연도별로 계산한 뒤 평균.

    실제값:
        test_year의 동일 월·일 ± window_days
        실제 평균 가격.

    test_year의 가격은 예측 계산에 절대 사용하지 않는다.
    """
    normalized_prices = []

    for item in daily_prices:
        try:
            item_date = item["date"]
            if isinstance(item_date, str):
                item_date = date.fromisoformat(item_date)

            price = float(item["price"])
            if price > 0:
                normalized_prices.append({
                    "date": item_date,
                    "price": price,
                })
        except (ValueError, TypeError, KeyError):
            continue

    yearly_data: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in normalized_prices:
        yearly_data[item["date"].year].append(item)

    historical_years = sorted([
        year
        for year, records in yearly_data.items()
        if year < test_year and len(records) >= min_year_records
    ])

    if len(historical_years) < min_history_years:
        return {
            "success": False,
            "message": "백테스트에 필요한 과거 연도 데이터가 부족합니다.",
            "historical_years": historical_years,
            "test_year": test_year,
        }

    year_indexes = {
        year: _build_year_price_index(records)
        for year, records in yearly_data.items()
    }

    test_dates = sorted([
        item["date"]
        for item in yearly_data.get(test_year, [])
    ])

    if not test_dates:
        return {
            "success": False,
            "message": f"{test_year}년 실제 가격 데이터가 없습니다.",
        }

    test_dates_sorted, test_prefix = year_indexes.get(
        test_year, ([], [0.0])
    )

    results = []

    for target_date in test_dates:
        actual_start = target_date - timedelta(days=window_days)
        actual_end = target_date + timedelta(days=window_days)

        actual_count, actual_price = _query_window_stats(
            test_dates_sorted,
            test_prefix,
            actual_start,
            actual_end,
        )

        if actual_count < min_observations or actual_price <= 0:
            continue

        yearly_averages: Dict[int, float] = {}

        for year in historical_years:
            reference_date = _safe_year_date(
                year, target_date.month, target_date.day
            )
            if reference_date is None:
                continue

            history_start = reference_date - timedelta(days=window_days)
            history_end = reference_date + timedelta(days=window_days)

            history_dates, history_prefix = year_indexes[year]
            history_count, history_avg = _query_window_stats(
                history_dates,
                history_prefix,
                history_start,
                history_end,
            )

            if history_count >= min_observations:
                yearly_averages[year] = history_avg

        if len(yearly_averages) < min_history_years:
            continue

        predicted_price = sum(yearly_averages.values()) / len(yearly_averages)
        error = predicted_price - actual_price

        results.append({
            "target_date": target_date.isoformat(),
            "predicted_price": round(predicted_price, 2),
            "actual_price": round(actual_price, 2),
            "error": round(error, 2),
            "absolute_error": round(abs(error), 2),
            "percentage_error": round(abs(error) / actual_price * 100, 2),
            "historical_years": list(yearly_averages.keys()),
        })

    if not results:
        return {
            "success": False,
            "message": "비교 가능한 백테스트 데이터가 없습니다.",
            "historical_years": historical_years,
            "test_year": test_year,
        }

    count = len(results)
    mae = sum(item["absolute_error"] for item in results) / count
    mape = sum(item["percentage_error"] for item in results) / count
    rmse = math.sqrt(sum(item["error"] ** 2 for item in results) / count)
    bias = sum(item["error"] for item in results) / count
    actual_average = sum(item["actual_price"] for item in results) / count
    predicted_average = sum(item["predicted_price"] for item in results) / count

    return {
        "success": True,
        "model": "historical_seasonal_average",
        "test_year": test_year,
        "historical_years": historical_years,
        "window_days": window_days,
        "sample_count": count,
        "metrics": {
            "MAE": round(mae, 2),
            "MAPE": round(mape, 2),
            "RMSE": round(rmse, 2),
            "bias": round(bias, 2),
            "actual_average_price": round(actual_average, 2),
            "predicted_average_price": round(predicted_average, 2),
        },
        "accuracy_percent": round(max(0.0, 100.0 - mape), 2),
        "samples": results,
    }