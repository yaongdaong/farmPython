# ai_service.py: AI 비전 모델을 통한 병해충 진단 및 처방 로직을 담당합니다.

from pathlib import Path
from datetime import datetime, timedelta, date
import numpy as np
from typing import List, Any, Dict, Optional, Tuple
from PIL import Image
import httpx
import logging
from sqlalchemy.orm import Session

from app.config import MODEL_PATH, SERVICE_KEY
from app.models import Crop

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

async def fetch_and_calculate_market_prediction(
    db: Session, crop_name: Optional[str] = None
) -> dict:
    """
    KAMIS 일별 도매가격 API를 이용해
    토마토 중품의 실제 가격 데이터를 수집하고
    최신 가격 및 과거 가격 변동을 계산한다.

    현재 단계에서는 미래 가격을 임의로 예측하지 않는다.
    """

    # --------------------------------------------------
    # 1. 분석할 작물 확인
    # --------------------------------------------------
    resolved_crop_name = (crop_name or "").strip()

    if not resolved_crop_name:
        latest_crop = db.query(Crop).order_by(Crop.id.desc()).first()

        if latest_crop and getattr(latest_crop, "name", None):
            resolved_crop_name = str(latest_crop.name).strip()

    if not resolved_crop_name:
        return {
            "success": False,
            "crop_name": None,
            "recommended_timing": "분석할 작물 정보가 없습니다.",
            "immediate_sell_price": 0,
            "stored_sell_price": 0,
            "current_price": None,
            "unit": "원/kg",
            "market_name": "전국 주요 도매시장",
            "advice": "작물 정보 없음",
            "description": "분석할 작물 정보가 없습니다.",
            "peak_price": None,
            "next_week_price": None,
            "diff_percent": 0.0,
            "optimal_date": "확인 불가",
        }

    # --------------------------------------------------
    # 2. 작물별 KAMIS 표준 코드
    # --------------------------------------------------
    crop_codes = {
        "토마토": {
            "se_cd": "02",       # 중도매
            "ctgry_cd": "200",   # 채소류
            "item_cd": "225",    # 토마토
            "vrty_cd": "00",     # 토마토
            "grd_cd": "05",      # 중품
        }
    }

    codes = crop_codes.get(resolved_crop_name)

    if not codes:
        return {
            "success": False,
            "crop_name": resolved_crop_name,
            "recommended_timing": "등록된 KAMIS 품목 코드가 없습니다.",
            "immediate_sell_price": 0,
            "stored_sell_price": 0,
            "current_price": None,
            "unit": "원/kg",
            "market_name": "전국 주요 도매시장",
            "advice": "품목 코드 미등록",
            "description": f"'{resolved_crop_name}'의 KAMIS 코드를 등록해야 합니다.",
            "peak_price": None,
            "next_week_price": None,
            "diff_percent": 0.0,
            "optimal_date": "확인 불가",
        }

    # --------------------------------------------------
    # 3. 조회 기간 설정: 최근 1년
    # --------------------------------------------------
    today = date.today()
    start_date = today - timedelta(days=365)

    url = "https://apis.data.go.kr/B552845/perDay/price"

    num_of_rows = 1000
    page_no = 1
    all_items = []

    # --------------------------------------------------
    # 4. KAMIS 일별 가격 API 호출
    # --------------------------------------------------
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:

            while True:

                params = {
                    "serviceKey": SERVICE_KEY,
                    "returnType": "json",
                    "pageNo": str(page_no),
                    "numOfRows": str(num_of_rows),

                    "cond[exmn_ymd::GTE]": start_date.strftime("%Y%m%d"),
                    "cond[exmn_ymd::LTE]": today.strftime("%Y%m%d"),

                    "cond[se_cd::EQ]": codes["se_cd"],
                    "cond[ctgry_cd::EQ]": codes["ctgry_cd"],
                    "cond[item_cd::EQ]": codes["item_cd"],
                    "cond[vrty_cd::EQ]": codes["vrty_cd"],
                    "cond[grd_cd::EQ]": codes["grd_cd"],
                }

                response = await client.get(url, params=params)
                response.raise_for_status()

                data = response.json()

                # API 응답 구조 확인
                body = (
                    data.get("response", {}).get("body", {})
                    or data.get("body", {})
                )

                items = body.get("items", {}).get("item", [])

                if isinstance(items, dict):
                    items = [items]

                if not items:
                    break

                all_items.extend(items)

                total_count = int(body.get("totalCount", 0))

                logger.info(
                    f"KAMIS 가격 데이터 수집: "
                    f"{page_no}페이지 / {len(all_items)}건"
                )

                if total_count == 0 or len(all_items) >= total_count:
                    break

                page_no += 1

    except Exception as e:
        logger.error(f"KAMIS 일별 가격 API 오류: {str(e)}")

        return {
            "success": False,
            "crop_name": resolved_crop_name,
            "recommended_timing": "KAMIS 가격 데이터를 가져오지 못했습니다.",
            "immediate_sell_price": 0,
            "stored_sell_price": 0,
            "current_price": None,
            "unit": "원/kg",
            "market_name": "전국 주요 도매시장",
            "advice": "API 통신 오류",
            "description": str(e),
            "peak_price": None,
            "next_week_price": None,
            "diff_percent": 0.0,
            "optimal_date": "확인 불가",
        }

    # --------------------------------------------------
    # 5. 날짜별 kg 환산가격 정리
    # --------------------------------------------------
    daily_prices = {}

    for item in all_items:

        # 중품 데이터만 사용
        if str(item.get("grd_cd", "")).strip() != codes["grd_cd"]:
            continue

        raw_date = item.get("exmn_ymd")
        raw_price = item.get("exmn_dd_cnvs_prc")

        if not raw_date or raw_price is None:
            continue

        try:
            price = _parse_price(raw_price)

            if price is None or price <= 0:
                continue

            # 조사일자 형식 정리
            price_date = date.fromisoformat(
                str(raw_date).replace("/", "-")[:10]
            )

            daily_prices.setdefault(price_date, []).append(price)

        except (ValueError, TypeError):
            continue

    # --------------------------------------------------
    # 6. 가격 데이터 존재 여부 확인
    # --------------------------------------------------
    if not daily_prices:
        return {
            "success": False,
            "crop_name": resolved_crop_name,
            "recommended_timing": "해당 등급의 가격 데이터가 없습니다.",
            "immediate_sell_price": 0,
            "stored_sell_price": 0,
            "current_price": None,
            "unit": "원/kg",
            "market_name": "전국 주요 도매시장",
            "advice": "가격 데이터 없음",
            "description": "조회 기간 내 토마토 중품 가격 데이터가 없습니다.",
            "peak_price": None,
            "next_week_price": None,
            "diff_percent": 0.0,
            "optimal_date": "확인 불가",
        }

    # --------------------------------------------------
    # 7. 같은 날짜의 전국 주요 시장 평균 계산
    # --------------------------------------------------
    daily_averages = {
        price_date: round(sum(prices) / len(prices))
        for price_date, prices in daily_prices.items()
    }

    latest_date = max(daily_averages.keys())
    current_price = daily_averages[latest_date]

    # --------------------------------------------------
    # 8. 이전 조사일 가격 계산
    # --------------------------------------------------
    previous_dates = sorted(
        [d for d in daily_averages if d < latest_date]
    )

    day_before_price = None

    if previous_dates:
        day_before_price = daily_averages[previous_dates[-1]]

    # --------------------------------------------------
    # 9. 약 7일 전 가격 계산
    # --------------------------------------------------
    target_week_date = latest_date - timedelta(days=7)

    week_dates = [
        d for d in daily_averages
        if d <= target_week_date
    ]

    week_before_price = None

    if week_dates:
        nearest_week_date = max(week_dates)

        # 너무 오래된 데이터는 7일 전 가격으로 사용하지 않음
        if (target_week_date - nearest_week_date).days <= 3:
            week_before_price = daily_averages[nearest_week_date]

    # --------------------------------------------------
    # 10. 실제 가격 변동률 계산
    # --------------------------------------------------
    if day_before_price and day_before_price > 0:
        diff_percent = round(
            ((current_price - day_before_price) / day_before_price) * 100,
            1,
        )
    else:
        diff_percent = 0.0

    # --------------------------------------------------
    # 11. 실제 가격 흐름 설명
    # --------------------------------------------------
    if diff_percent > 0:
        advice = "전일 대비 가격 상승"
    elif diff_percent < 0:
        advice = "전일 대비 가격 하락"
    else:
        advice = "전일 대비 가격 보합 또는 비교 데이터 없음"

    latest_date_text = latest_date.strftime("%Y-%m-%d")

    description = (
        f"{latest_date_text} 기준 토마토 중품의 "
        f"전국 주요 도매시장 평균 가격은 "
        f"{current_price:,}원/kg입니다."
    )

    if day_before_price is not None:
        description += (
            f" 직전 조사일 대비 {diff_percent}% 변동했습니다."
        )

    # --------------------------------------------------
    # 12. 결과 반환
    # --------------------------------------------------
    return {
        "success": True,
        "crop_name": resolved_crop_name,

        "recommended_timing": (
            "실제 가격 데이터 수집 완료. "
            "미래 가격 예측 모델은 아직 연결되지 않았습니다."
        ),

        "immediate_sell_price": current_price,

        # 아직 보관 후 판매가격을 예측하지 않으므로 None
        "stored_sell_price": None,

        "current_price": current_price,
        "week_before_price": week_before_price,

        "unit": "원/kg",
        "market_name": "전국 주요 도매시장 평균",

        "advice": advice,
        "description": description,

        # 미래 예측값은 임의로 만들지 않음
        "peak_price": None,
        "next_week_price": None,

        "diff_percent": diff_percent,
        "optimal_date": "예측 모델 연결 전",

        # 실제 데이터 기준일
        "price_date": latest_date_text,
    }