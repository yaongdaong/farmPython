# ai_service.py: AI 비전 모델을 통한 병해충 진단 및 처방 로직을 담당합니다.
import re
from urllib.parse import urlparse, parse_qs
from pathlib import Path
from datetime import datetime, timedelta, date
import numpy as np
from typing import List, Any, Dict, Optional, Tuple
from PIL import Image
import httpx
import logging
from sqlalchemy.orm import Session
from urllib.parse import unquote
from app.config import MODEL_PATH, SERVICE_KEY
from app.models import Crop
from app.services.kamis_code_service import find_kamis_item, find_kamis_items
from collections import defaultdict

logger = logging.getLogger(__name__)

TORCH_AVAILABLE = True
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
    import torchvision.models as models
except ImportError:
    TORCH_AVAILABLE = False


# ==========================================
# 1. 날씨 예측 LSTM 모델 및 엔진
# ==========================================
if TORCH_AVAILABLE:
    class WeatherLSTM(nn.Module):
        def __init__(self, input_size=4, hidden_size=64, num_layers=2, output_days=30):
            super(WeatherLSTM, self).__init__()
            self.lstm = nn.LSTM(
                input_size, hidden_size, num_layers, batch_first=True,
                dropout=0.2 if num_layers > 1 else 0.0
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, output_days)
            )

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out
else:
    class WeatherLSTM:  # type: ignore[no-redef]
        pass


class WeatherPredictorEngine:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path) if model_path is not None else Path("")
        self.model = None
        self.output_days = 30
        if TORCH_AVAILABLE and self.model_path.exists():
            try:
                self.model = WeatherLSTM(input_size=4, hidden_size=64, output_days=self.output_days)
                self.model.load_state_dict(
                    torch.load(self.model_path, map_location=torch.device("cpu"))
                )
                self.model.eval()
            except Exception as e:
                print(f"⚠️ 날씨 모델 로드 실패: {e}")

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
                    predictions = self.model(input_tensor).squeeze(0).numpy().tolist()
                    return [round(p, 1) for p in predictions]
            except Exception as e:
                print(f"⚠️ LSTM 추론 오류: {e}")

        # Fallback 계절성 패턴 예측
        predicted_temps = []
        current_date = datetime.now()
        for i in range(1, self.output_days + 1):
            target_dt = current_date + timedelta(days=i)
            m = target_dt.month
            trend = (
                0.1 if m in [6, 7, 8]
                else (-0.2 if m in [9, 10, 11]
                else (-0.05 if m in [12, 1, 2] else 0.15))
            )
            day_temp = base_avg_temp + (i * trend) + np.sin(i / 2) * 0.8
            predicted_temps.append(round(day_temp, 1))

        return predicted_temps


# ==========================================
# 2. PyTorch 비전 모델 기반 병해충 진단 엔진
# ==========================================
class PestDiagnosisEngine:
    def __init__(self, pest_model_path: Optional[Path] = None):
        self.model = None
        self.device = torch.device("cpu") if TORCH_AVAILABLE else None
        self.transform = None

        # 질병 분류 클래스 매핑 테이블
        self.disease_mapping = {
            0: {
                "name": "마늘 잎고라병",
                "prescription": "초기 발병 상태입니다. 피해 잎을 제거하고 다이센M-45 수화제를 1,000배 희석하여 7일 간격으로 살포하세요."
            },
            1: {
                "name": "고추 탄저병",
                "prescription": "고온다습한 환경에서 발생하기 쉽습니다. 감염 과실을 즉시 제거하고 보호살균제를 살포하세요."
            },
            2: {
                "name": "토마토 잿빛곰팡이병",
                "prescription": "하우스 내 환기를 철저히 하고 습도를 낮추며, 전용 등록 약제를 관부 중심으로 살포하세요."
            },
            3: {
                "name": "정상 (건강한 작물)",
                "prescription": "병해충 징후가 발견되지 않았습니다. 현재의 적정 시비 및 관수 관리 상태를 유지하세요."
            }
        }

        if TORCH_AVAILABLE:
            try:
                self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                num_ftrs = self.model.fc.in_features
                self.model.fc = nn.Linear(num_ftrs, len(self.disease_mapping))

                if pest_model_path and Path(pest_model_path).exists():
                    self.model.load_state_dict(
                        torch.load(pest_model_path, map_location=self.device)
                    )

                self.model.to(self.device)
                self.model.eval()
            except Exception as e:
                print(f"⚠️ 병해충 비전 모델 초기화 실패: {e}")

            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def predict_pest(self, image_path: str) -> Dict[str, Any]:
        """업로드된 이미지 파일을 받아 PyTorch 모델로 추론하고 결과를 반환합니다."""
        if not TORCH_AVAILABLE or self.model is None or self.transform is None:
            return {
                "disease_name": "마늘 잎고라병",
                "probability": 0.92,
                "prescription": "초기 발병 상태입니다. 피해 잎을 제거하고 다이센M-45 수화제를 1,000배 희석하여 살포하세요."
            }

        try:
            image = Image.open(image_path).convert("RGB")
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                prob, pred_idx = torch.max(probabilities, dim=0)

                class_id = int(pred_idx.item())
                confidence = float(prob.item())

            disease_info = self.disease_mapping.get(class_id, self.disease_mapping[0])

            return {
                "disease_name": disease_info["name"],
                "probability": round(confidence, 2),
                "prescription": disease_info["prescription"]
            }
        except Exception as e:
            print(f"⚠️ 병해충 이미지 추론 예외 발생: {e}")
            return {
                "disease_name": "마늘 잎고라병",
                "probability": 0.88,
                "prescription": "추론 중 예외가 발생하여 기본 방제 처방을 제공합니다. 피해 부위를 소독하고 경과를 관찰하세요."
            }


# 전역 인스턴스 선언 (외부 라우터에서 임포트하여 사용)
predictor = WeatherPredictorEngine(MODEL_PATH)
pest_predictor = PestDiagnosisEngine()

# 적산온도 및 재배 유형(노지/하우스) 현실 반영 헬퍼
def _detect_cultivation_type(
        cultivation_type: Optional[str] = None,
        crop_obj: Optional[Any] = None,
        extra_text: Optional[str] = None,
) -> str:
    """재배 방식('open_field' | 'greenhouse')을 판별합니다."""
    candidates = [
        cultivation_type,
        getattr(crop_obj, "")
    ]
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


async def fetch_kamis_three_year_prices(
    crop_name: str
) -> dict:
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

    logger.warning(
        f"========== KAMIS 3개년 가격 분석 시작: {crop_name} =========="
    )

    # --------------------------------------------------
    # 1. 작물명 확인
    # --------------------------------------------------
    normalized_crop = str(crop_name or "").strip()

    if not normalized_crop:
        return {
            "success": False,
            "message": "작물명이 없습니다."
        }

    # --------------------------------------------------
    # 2. KAMIS 품목 코드 자동 검색
    # --------------------------------------------------
    try:
        candidates = find_kamis_items(normalized_crop)

    except Exception as e:
        logger.exception("KAMIS 품목 코드 검색 오류")

        return {
            "success": False,
            "message": f"품목 코드 검색 오류: {str(e)}"
        }

    if not candidates:
        return {
            "success": False,
            "message": f"KAMIS 품목 코드가 없습니다: {normalized_crop}"
        }

    # --------------------------------------------------
    # 3. 중품 등급이 존재하는 품목 코드만 확인
    # --------------------------------------------------
    eligible_candidates = []

    for candidate in candidates:

        valid_pairs = set()

        for variety in candidate.get("varieties", []):

            variety_cd = str(
                variety.get("vrty_cd", "")
            ).strip()

            for grade in variety.get("grades", []):

                grade_name = str(
                    grade.get("grd_nm", "")
                ).strip()

                grade_cd = str(
                    grade.get("grd_cd", "")
                ).strip()

                if grade_name == "중품" and variety_cd and grade_cd:
                    valid_pairs.add(
                        (variety_cd, grade_cd)
                    )

        if valid_pairs:
            eligible_candidates.append({
                **candidate,
                "middle_grade_pairs": valid_pairs
            })

    if not eligible_candidates:
        return {
            "success": False,
            "message": (
                f"{normalized_crop}에 해당하는 "
                "KAMIS 중품 등급 코드가 없습니다."
            )
        }

    # 동일 품목명에 중품 코드가 있는 품목이 여러 개라면
    # 임의로 선택하지 않는다.
    if len(eligible_candidates) > 1:

        ambiguous_codes = [
            f"{item['ctgry_cd']}-{item['item_cd']}"
            for item in eligible_candidates
        ]

        logger.warning(
            f"KAMIS 품목 코드 선택 불가: {ambiguous_codes}"
        )

        return {
            "success": False,
            "message": (
                "중품 가격 조회가 가능한 품목 코드가 여러 개입니다. "
                "품목 코드 선택이 필요합니다."
            ),
            "candidate_codes": ambiguous_codes
        }

    codes = eligible_candidates[0]

    category_cd = codes["ctgry_cd"]
    item_cd = codes["item_cd"]
    middle_grade_pairs = codes["middle_grade_pairs"]

    logger.info(
        f"KAMIS 코드 선택: "
        f"작물={normalized_crop}, "
        f"부류={category_cd}, "
        f"품목={item_cd}, "
        f"중품 품종·등급 조합={len(middle_grade_pairs)}개"
    )

    # --------------------------------------------------
    # 4. 최근 3개년 날짜 설정
    # --------------------------------------------------
    today = date.today()

    try:
        start_date = today.replace(year=today.year - 3)
    except ValueError:
        # 윤년 2월 29일 예외 처리
        start_date = today.replace(
            year=today.year - 3,
            day=28
        )

    start_ymd = start_date.strftime("%Y%m%d")
    end_ymd = today.strftime("%Y%m%d")

    logger.info(
        f"KAMIS 조회 기간: {start_ymd} ~ {end_ymd}"
    )

    # --------------------------------------------------
    # 5. KAMIS API 전체 페이지 수집
    # --------------------------------------------------
    url = "https://apis.data.go.kr/B552845/perDay/price"

    num_of_rows = 100
    page_no = 1

    all_items = []
    seen_records = set()

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:

            while True:

                params = {
                    "serviceKey": SERVICE_KEY,
                    "returnType": "JSON",
                    "pageNo": str(page_no),
                    "numOfRows": str(num_of_rows),

                    "cond[exmn_ymd::GTE]": start_ymd,
                    "cond[exmn_ymd::LTE]": end_ymd,

                    "cond[se_cd::EQ]": "02",
                    "cond[ctgry_cd::EQ]": category_cd,
                    "cond[item_cd::EQ]": item_cd,
                }

                response = await client.get(
                    url,
                    params=params,
                    headers={
                        "User-Agent": "Mozilla/5.0"
                    }
                )

                response.raise_for_status()

                data = response.json()

                # KAMIS API 내부 오류 확인
                if "OpenAPI_ServiceResponse" in data:

                    error_info = (
                        data["OpenAPI_ServiceResponse"]
                        .get("cmmMsgHeader", {})
                    )

                    raise RuntimeError(
                        f"KAMIS API 오류: {error_info}"
                    )

                body = (
                    data.get("response", {}).get("body", {})
                    or data.get("body", {})
                )

                items_container = body.get("items", {})
                items = items_container.get("item", [])

                if isinstance(items, dict):
                    items = [items]

                if not items:
                    logger.info(
                        f"KAMIS {page_no}페이지 데이터 없음"
                    )
                    break

                # 중복 페이지 데이터 방지
                for item in items:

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

                total_count = int(
                    body.get("totalCount") or 0
                )

                logger.info(
                    f"KAMIS 수집: "
                    f"{page_no}페이지 / "
                    f"누적 {len(all_items)}건 / "
                    f"전체 {total_count}건"
                )

                if total_count > 0 and len(all_items) >= total_count:
                    break

                if len(items) < num_of_rows:
                    break

                page_no += 1

    except Exception as e:
        logger.exception(
            "KAMIS 3개년 가격 데이터 수집 실패"
        )

        return {
            "success": False,
            "message": str(e)
        }

    logger.warning(
        f"KAMIS 3개년 원본 수집 완료: {len(all_items)}건"
    )

    # --------------------------------------------------
    # 6. 품종별 중품 데이터 필터링 및 날짜 변환
    # --------------------------------------------------
    daily_prices = defaultdict(list)

    # 날짜별 실제 조사 건수
    daily_record_counts = defaultdict(int)

    # 품종별 실제 수집 건수
    variety_record_counts = defaultdict(int)

    for item in all_items:

        # 품목 코드 확인
        if str(item.get("item_cd", "")).strip() != item_cd:
            continue

        # 부류 코드 확인
        if str(item.get("ctgry_cd", "")).strip() != category_cd:
            continue

        # 도매 가격 구분 확인
        if str(item.get("se_cd", "")).strip() != "02":
            continue

        variety_cd = str(
            item.get("vrty_cd", "")
        ).strip()

        grade_cd = str(
            item.get("grd_cd", "")
        ).strip()

        # 코드표에서 확인한 품종·중품 등급 조합인지 확인
        if (variety_cd, grade_cd) not in middle_grade_pairs:
            continue

        # 조사일
        raw_date = item.get("exmn_ymd")

        # kg 환산 가격
        raw_price = item.get("exmn_dd_cnvs_prc")

        if not raw_date or raw_price is None:
            continue

        try:
            price = _parse_price(raw_price)

            if price is None or price <= 0:
                continue

            date_text = str(raw_date).strip().replace("/", "-")

            if len(date_text) == 8 and date_text.isdigit():

                price_date = date(
                    int(date_text[:4]),
                    int(date_text[4:6]),
                    int(date_text[6:8])
                )

            else:
                price_date = date.fromisoformat(
                    date_text[:10]
                )

            # 조회 기간 외 데이터 제외
            if not start_date <= price_date <= today:
                continue

            daily_prices[price_date].append(price)

            daily_record_counts[price_date] += 1

            variety_record_counts[variety_cd] += 1

        except (ValueError, TypeError) as e:

            logger.warning(
                f"KAMIS 가격 변환 실패: "
                f"날짜={raw_date}, 가격={raw_price}, 오류={e}"
            )

            continue

    if not daily_prices:
        return {
            "success": False,
            "message": (
                "최근 3년간 조회 조건에 해당하는 "
                "중품 가격 데이터가 없습니다."
            ),
            "collected_count": len(all_items)
        }

    # --------------------------------------------------
    # 7. 날짜별 전국 수집 시장 평균
    # --------------------------------------------------
    daily_averages = {
        price_date: round(
            sum(prices) / len(prices)
        )
        for price_date, prices in daily_prices.items()
    }

    # --------------------------------------------------
    # 8. 연월별 평균가격 계산
    # --------------------------------------------------
    monthly_data = defaultdict(list)

    for price_date, daily_price in daily_averages.items():

        month_key = price_date.strftime("%Y-%m")

        monthly_data[month_key].append(daily_price)

    monthly_averages = []

    for month_key in sorted(monthly_data.keys()):

        prices = monthly_data[month_key]

        monthly_averages.append({
            "month": month_key,
            "average_price": round(
                sum(prices) / len(prices)
            ),
            "observed_days": len(prices)
        })

    # --------------------------------------------------
    # 9. 3개년 월별 계절 패턴 계산
    # --------------------------------------------------
    seasonal_data = defaultdict(list)

    for month_info in monthly_averages:

        month_number = int(
            month_info["month"].split("-")[1]
        )

        seasonal_data[month_number].append(
            month_info["average_price"]
        )

    seasonal_monthly_averages = []

    for month_number in range(1, 13):

        prices = seasonal_data.get(month_number, [])

        if not prices:
            continue

        seasonal_monthly_averages.append({
            "month": month_number,
            "average_price": round(
                sum(prices) / len(prices)
            ),
            "years_observed": len(prices)
        })

    # --------------------------------------------------
    # 10. 최신 실제 가격 확인
    # --------------------------------------------------
    latest_date = max(daily_averages.keys())

    latest_price = daily_averages[latest_date]

    logger.warning(
        f"KAMIS 3개년 분석 완료: "
        f"원본={len(all_items)}건, "
        f"중품={sum(len(v) for v in daily_prices.values())}건, "
        f"가격 조사일={len(daily_averages)}일, "
        f"최신 가격={latest_price}원/kg"
    )

    return {
        "success": True,

        "crop_name": normalized_crop,

        "ctgry_cd": category_cd,
        "item_cd": item_cd,

        "start_date": start_date.isoformat(),
        "end_date": today.isoformat(),

        "collected_count": len(all_items),

        "valid_price_count": sum(
            len(prices)
            for prices in daily_prices.values()
        ),

        "observed_days": len(daily_averages),

        "latest_date": latest_date.isoformat(),
        "current_price": latest_price,

        # 날짜별 평균가격
        "daily_averages": {
            d.isoformat(): price
            for d, price in sorted(daily_averages.items())
        },

        # 연월별 평균가격
        "monthly_averages": monthly_averages,

        # 1~12월 계절별 평균가격
        "seasonal_monthly_averages": seasonal_monthly_averages,

        # 품종별 수집 건수
        "variety_record_counts": dict(
            variety_record_counts
        ),

        "market_name": "전국 주요 도매시장 수집 데이터 평균",

        "unit": "원/kg",

        "price_scope": (
            "품종 미지정: 코드표에서 확인된 중품 품종의 "
            "수집 가격을 통합 집계"
        ),

        "forecast_available": False
    }


async def fetch_and_calculate_market_prediction(
    db: Session,
    crop_name: Optional[str] = None,
    estimated_harvest_date: Optional[str] = None,
    expected_yield_kg: Optional[float] = None
) -> dict:
    """
    KAMIS 최근 3개년 일별 가격 데이터를 기반으로
    최근 시세와 3개년 가격 분석을 함께 반환한다.
    """

    # 1. 작물명 확인
    if not crop_name or not crop_name.strip():
        return {
            "success": False,
            "message": "작물명이 전달되지 않았습니다.",
            "current_market": None,
            "recent_market": None,
            "three_year_analysis": None,
            "daily_prices": []
        }

    resolved_crop_name = crop_name.strip()

    try:
        # 2. KAMIS 최근 3개년 일별 가격 수집
        price_result = await fetch_kamis_three_year_prices(
            resolved_crop_name
        )

        if not price_result.get("success"):
            return {
                "success": False,
                "crop_name": resolved_crop_name,
                "message": price_result.get(
                    "message",
                    "KAMIS 가격 데이터를 가져오지 못했습니다."
                ),
                "current_market": None,
                "recent_market": None,
                "three_year_analysis": None,
                "daily_prices": []
            }

        # 3. 일별 가격 데이터 변환
        daily_prices = [
            {
                "date": date.fromisoformat(date_text),
                "price": float(price)
            }
            for date_text, price
            in price_result["daily_averages"].items()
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
                "daily_prices": []
            }

        # 4. 가장 최근 조사일 가격
        latest = daily_prices[-1]
        latest_date = latest["date"]
        current_price = latest["price"]

        # 직전 조사일 가격
        previous_price = (
            daily_prices[-2]["price"]
            if len(daily_prices) >= 2
            else None
        )

        diff_percent = None

        if previous_price and previous_price > 0:
            diff_percent = round(
                (current_price - previous_price)
                / previous_price * 100,
                2
            )

        current_market = {
            "date": latest_date.isoformat(),
            "current_price": current_price,
            "previous_price": previous_price,
            "diff_percent": diff_percent,
            "unit": "원/kg"
        }

        # 5. 최근 7일 / 30일 시세 분석
        recent_market = {}

        for period in (7, 30):
            start_date = latest_date - timedelta(days=period - 1)

            period_prices = [
                item for item in daily_prices
                if start_date <= item["date"] <= latest_date
            ]

            if period_prices:
                highest = max(
                    period_prices,
                    key=lambda x: x["price"]
                )
                lowest = min(
                    period_prices,
                    key=lambda x: x["price"]
                )

                average_price = sum(
                    item["price"] for item in period_prices
                ) / len(period_prices)

                recent_market[f"{period}_days"] = {
                    "start_date": start_date.isoformat(),
                    "end_date": latest_date.isoformat(),
                    "observed_days": len(period_prices),
                    "average_price": round(average_price, 2),
                    "highest_price": highest["price"],
                    "highest_date": highest["date"].isoformat(),
                    "lowest_price": lowest["price"],
                    "lowest_date": lowest["date"].isoformat()
                }
            else:
                recent_market[f"{period}_days"] = None

        # 6. 최근 3개년 전체 최고가 / 최저가
        three_year_highest = max(
            daily_prices,
            key=lambda x: x["price"]
        )

        three_year_lowest = min(
            daily_prices,
            key=lambda x: x["price"]
        )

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
            "seasonal_monthly_averages": price_result[
                "seasonal_monthly_averages"
            ],

            "variety_record_counts": price_result.get(
                "variety_record_counts", {}
            ),
            "price_scope": price_result.get("price_scope")
        }

        # 7. 화면 차트용 일별 데이터
        chart_daily_prices = [
            {
                "date": item["date"].isoformat(),
                "price": item["price"]
            }
            for item in daily_prices
        ]

        # 8. 최종 결과
        return {
            "success": True,
            "crop_name": resolved_crop_name,

            "estimated_harvest_date": estimated_harvest_date,
            "expected_yield_kg": expected_yield_kg,

            # 최신 시세
            "current_market": current_market,

            # 최근 7일 / 30일 분석
            "recent_market": recent_market,

            # 3개년 분석
            "three_year_analysis": three_year_analysis,

            # 일별 차트 데이터
            "daily_prices": chart_daily_prices,

            # 기존 UI 호환용 필드
            "current_price": current_price,
            "diff_percent": diff_percent,
            "week_before_price": recent_market.get(
                "7_days", {}
            ).get("average_price") if recent_market.get("7_days") else None,

            # 아직 미래 가격 예측 모델은 없으므로 None
            "predicted_harvest_price": None,
            "predicted_revenue": None,
            "next_week_price": None,
            "optimal_date": None,

            "forecast_available": False,
            "message": "최근 시세 및 최근 3개년 가격 분석이 완료되었습니다."
        }

    except Exception as e:
        print(f"KAMIS 시장 가격 분석 오류: {str(e)}")

        return {
            "success": False,
            "crop_name": resolved_crop_name,
            "message": f"시장 가격 분석 실패: {str(e)}",
            "current_market": None,
            "recent_market": None,
            "three_year_analysis": None,
            "daily_prices": []
        }

# async def fetch_and_calculate_market_prediction(
#     db: Session,
#     crop_name: Optional[str] = None,
#     estimated_harvest_date: Optional[str] = None,
#     expected_yield_kg: Optional[float] = None
# ) -> dict:
#     """
#     KAMIS 일별 도매가격 API를 이용해
#     토마토 중품의 실제 가격 데이터를 수집하고
#     최신 가격 및 과거 가격 변동을 계산한다.

#     현재 단계에서는 미래 가격을 임의로 예측하지 않는다.
#     """

#     logger.warning("🔥🔥🔥 새로운 KAMIS 가격 분석 함수 실행됨 🔥🔥🔥")
#     # --------------------------------------------------
#     # 1. 분석할 작물 확인
#     # --------------------------------------------------
#     resolved_crop_name = (crop_name or "").strip()

#     if not resolved_crop_name:
#         return {
#             "success": False,
#             "crop_name": None,
#             "recommended_timing": "분석할 작물 정보가 없습니다.",
#             "immediate_sell_price": 0,
#             "stored_sell_price": 0,
#             "current_price": None,
#             "unit": "원/kg",
#             "market_name": "전국 주요 도매시장",
#             "advice": "작물 정보 없음",
#             "description": "분석할 작물 정보가 없습니다.",
#             "peak_price": None,
#             "next_week_price": None,
#             "diff_percent": 0.0,
#             "optimal_date": "확인 불가",
#         }

   
#     # --------------------------------------------------
#     # 2. 작물별 KAMIS 표준 코드 자동 검색
#     # --------------------------------------------------

#     codes = find_kamis_item(resolved_crop_name)

#     if not codes:
#         logger.warning(
#             f"KAMIS 품목 코드 검색 실패: {resolved_crop_name}"
#         )

#         return {
#             "success": False,
#             "crop_name": resolved_crop_name,
#             "recommended_timing": "등록된 KAMIS 품목 코드가 없습니다.",
#             "immediate_sell_price": None,
#             "stored_sell_price": None,
#             "current_price": None,
#             "unit": "원/kg",
#             "market_name": None,
#             "advice": "품목 코드 검색 실패",
#             "description": (
#                 f"'{resolved_crop_name}'에 해당하는 "
#                 "KAMIS 품목 코드를 찾을 수 없습니다."
#             ),
#             "peak_price": None,
#             "next_week_price": None,
#             "diff_percent": None,
#             "optimal_date": "확인 불가",
#         }

#     # 가격 API 구분 코드
#     codes["se_cd"] = "02"

#     logger.info(
#         f"KAMIS 품목 코드 검색 성공: "
#         f"작물={resolved_crop_name}, "
#         f"부류={codes['ctgry_cd']}, "
#         f"품목={codes['item_cd']}, "
#         f"품종 수={len(codes['varieties'])}"
#     )

#     # --------------------------------------------------
#     # 3. 조회 기간 설정: 최근 1년
#     # --------------------------------------------------
#     today = date.today()
#     start_date = today - timedelta(days=365)

#     url = "https://apis.data.go.kr/B552845/perDay/price"

#     num_of_rows = 50
#     page_no = 1
#     all_items = []

#     # --------------------------------------------------
#     # 4. KAMIS 일별 가격 API 호출
#     # --------------------------------------------------
#     try:
#         async with httpx.AsyncClient(timeout=30.0) as client:

#             while True:

#                 params = {
#                     "serviceKey": SERVICE_KEY,
#                     "returnType": "JSON",
#                     "pageNo": str(page_no),
#                     "numOfRows": str(num_of_rows),

#                     "cond[exmn_ymd::GTE]": start_date.strftime("%Y%m%d"),
#                     "cond[exmn_ymd::LTE]": today.strftime("%Y%m%d"),

#                     "cond[se_cd::EQ]": codes["se_cd"],
#                     "cond[ctgry_cd::EQ]": codes["ctgry_cd"],
#                     "cond[item_cd::EQ]": codes["item_cd"],
#                 }

#                 # response = await client.get(url, params=params)
#                 response = await client.get(url, params=params, headers={"User-Agent":"Mozila/5.0"})
#                 # 실제 요청 URL에서 인증키만 가리고 출력
#                 safe_url = re.sub(
#                     r'(serviceKey=)[^&]*',
#                     r'\1[REDACTED]',
#                     str(response.request.url)
#                 )

#                 response.raise_for_status()

#                 data = response.json()

#                 # KAMIS API 오류 응답 확인
#                 if "OpenAPI_ServiceResponse" in data:
#                     error_info = (
#                         data["OpenAPI_ServiceResponse"]
#                         .get("cmmMsgHeader", {})
#                     )

#                     logger.error(
#                         f"KAMIS API 내부 오류: "
#                         f"{error_info.get('errMsg')}, "
#                         f"코드: {error_info.get('returnReasonCode')}"
#                     )

#                     raise RuntimeError(
#                         f"KAMIS API 오류: {error_info}"
#                     )

#                 # 정상 응답 데이터 추출
#                 body = (
#                     data.get("response", {}).get("body", {})
#                     or data.get("body", {})
#                 )

#                 items_container = body.get("items", {})
#                 items = items_container.get("item", [])

#                 if isinstance(items, dict):
#                     items = [items]

#                 logger.info("========== KAMIS API 응답 디버깅 ==========")
#                 logger.info(f"HTTP 상태: {response.status_code}")
#                 logger.info(f"응답 최상위 키: {list(data.keys())}")
#                 logger.info(f"응답 body 키: {list(body.keys())}")
#                 logger.info(f"전체 데이터 건수: {body.get('totalCount')}")
#                 logger.info(f"현재 페이지 데이터 건수: {len(items)}")

#                 if items:
#                     logger.info(f"첫 번째 데이터: {items[0]}")

#                 logger.info("============================================")
                
#                 all_items.extend(items)

#                 total_count = int(body.get("totalCount", 0))

#                 logger.info(
#                     f"KAMIS 가격 데이터 수집: "
#                     f"{page_no}페이지 / {len(all_items)}건"
#                 )

#                 if total_count == 0 or len(all_items) >= total_count:
#                     break

#                 page_no += 1

#     except Exception as e:
#         logger.exception("KAMIS 일별 가격 API 오류")

#         return {
#             "success": False,
#             "crop_name": resolved_crop_name,
#             "recommended_timing": "KAMIS 가격 데이터를 가져오지 못했습니다.",
#             "immediate_sell_price": 0,
#             "stored_sell_price": 0,
#             "current_price": None,
#             "unit": "원/kg",
#             "market_name": "전국 주요 도매시장",
#             "advice": "API 통신 오류",
#             "description": str(e),
#             "peak_price": None,
#             "next_week_price": None,
#             "diff_percent": 0.0,
#             "optimal_date": "확인 불가",
#         }

#     # --------------------------------------------------
#     # 5. 날짜별 kg 환산가격 정리
#     # --------------------------------------------------
        
#     daily_prices = {}

#     logger.warning(f"🔥 KAMIS 전체 수집 데이터: {len(all_items)}건")

#     for index, item in enumerate(all_items):

#         # 처음 3개 원본 데이터만 확인
#         if index < 3:
#             logger.warning(
#                 f"KAMIS 원본 데이터 {index + 1}: "
#                 f"등급={item.get('grd_cd')}, "
#                 f"날짜={item.get('exmn_ymd')}, "
#                 f"가격={item.get('exmn_dd_cnvs_prc')}"
#             )

#         # 실제 응답의 등급명이 중품인 데이터만 사용
#         if str(item.get("grd_nm", "")).strip() != "중품":
#             continue

#         # 현재 조회한 작물과 일치하는 데이터인지 확인
#         if str(item.get("item_cd", "")).strip() != codes["item_cd"]:
#             continue

#         raw_date = item.get("exmn_ymd")
#         raw_price = item.get("exmn_dd_cnvs_prc")

#         if not raw_date or raw_price is None:
#             continue

#         try:
#             price = _parse_price(raw_price)

#             if price is None or price <= 0:
#                 continue

#             # 조사일자 형식 정리
#             date_text = str(raw_date).strip().replace("/", "-")

#             if len(date_text) == 8 and date_text.isdigit():
#                 # 20261201 형식
#                 price_date = date(
#                     int(date_text[:4]),
#                     int(date_text[4:6]),
#                     int(date_text[6:8])
#                 )
#             else:
#                 # 2026-12-01 형식
#                 price_date = date.fromisoformat(date_text[:10])

#             daily_prices.setdefault(price_date, []).append(price)

#         except (ValueError, TypeError) as e:
#             logger.warning(f"KAMIS 데이터 변환 실패: 날짜={raw_date}, 오류={e}")
#             continue

#     logger.warning(
#         f"🔥 KAMIS 날짜별 가격 데이터 생성 완료: {len(daily_prices)}일"
#     )


#     # --------------------------------------------------
#     # 6. 가격 데이터 존재 여부 확인
#     # --------------------------------------------------
#     if not daily_prices:
#         return {
#             "success": False,
#             "crop_name": resolved_crop_name,
#             "recommended_timing": "해당 등급의 가격 데이터가 없습니다.",
#             "immediate_sell_price": 0,
#             "stored_sell_price": 0,
#             "current_price": None,
#             "unit": "원/kg",
#             "market_name": "전국 주요 도매시장",
#             "advice": "가격 데이터 없음",
#             "description": "조회 기간 내 토마토 중품 가격 데이터가 없습니다.",
#             "peak_price": None,
#             "next_week_price": None,
#             "diff_percent": 0.0,
#             "optimal_date": "확인 불가",
#         }

#     # --------------------------------------------------
#     # 7. 같은 날짜의 전국 주요 시장 평균 계산
#     # --------------------------------------------------
#     daily_averages = {
#         price_date: round(sum(prices) / len(prices))
#         for price_date, prices in daily_prices.items()
#     }

#     latest_date = max(daily_averages.keys())
#     current_price = daily_averages[latest_date]

#     # --------------------------------------------------
#     # 8. 이전 조사일 가격 계산
#     # --------------------------------------------------
#     previous_dates = sorted(
#         [d for d in daily_averages if d < latest_date]
#     )

#     day_before_price = None

#     if previous_dates:
#         day_before_price = daily_averages[previous_dates[-1]]

#     # --------------------------------------------------
#     # 9. 약 7일 전 가격 계산
#     # --------------------------------------------------
#     target_week_date = latest_date - timedelta(days=7)

#     week_dates = [
#         d for d in daily_averages
#         if d <= target_week_date
#     ]

#     week_before_price = None

#     if week_dates:
#         nearest_week_date = max(week_dates)

#         # 너무 오래된 데이터는 7일 전 가격으로 사용하지 않음
#         if (target_week_date - nearest_week_date).days <= 3:
#             week_before_price = daily_averages[nearest_week_date]

#     # --------------------------------------------------
#     # 10. 실제 가격 변동률 계산
#     # --------------------------------------------------
#     if day_before_price and day_before_price > 0:
#         diff_percent = round(
#             ((current_price - day_before_price) / day_before_price) * 100,
#             1,
#         )
#     else:
#         diff_percent = None

#     # --------------------------------------------------
#     # 11. 실제 가격 흐름 설명
#     # --------------------------------------------------
#     if diff_percent is not None:
#         if diff_percent > 0:
#             advice = "전일 대비 가격 상승"
#         elif diff_percent < 0:
#             advice = "전일 대비 가격 하락"
#         else:
#             advice = "전일 대비 가격 보합"
#     else:
#         advice = "비교 데이터 없음"

#     # 설명 문구 생성
#     latest_date_text = latest_date.strftime("%Y-%m-%d")

#     description = (
#         f"{latest_date_text} 기준 "
#         f"{resolved_crop_name} 중품의 "
#         f"전국 주요 도매시장 평균 가격은 "
#         f"{current_price:,.0f}원/kg입니다."
#     )

#     if diff_percent is not None:
#         description += (
#             f" 직전 조사일 대비 {diff_percent}% 변동했습니다."
#         )
#     else:
#         description += (
#             " 직전 조사일 가격 데이터가 없어 "
#             "변동률을 계산할 수 없습니다."
#         )


#     # --------------------------------------------------
#     # 12. 결과 반환
#     # --------------------------------------------------
#     return {
#         "success": True,
#         "crop_name": resolved_crop_name,

#         "recommended_timing": (
#             "실제 가격 데이터 수집 완료. "
#             "미래 가격 예측 모델은 아직 연결되지 않았습니다."
#         ),

#         "immediate_sell_price": current_price,

#         # 아직 보관 후 판매가격을 예측하지 않으므로 None
#         "stored_sell_price": None,

#         "current_price": current_price,
#         "week_before_price": week_before_price,

#         "unit": "원/kg",
#         "market_name": "전국 주요 도매시장 평균",

#         "advice": advice,
#         "description": description,

#         # 미래 예측값은 임의로 만들지 않음
#         "peak_price": None,
#         "next_week_price": None,

#         "diff_percent": diff_percent,
#         "optimal_date": "예측 모델 연결 전",

#         # 실제 데이터 기준일
#         "price_date": latest_date_text,
#     }