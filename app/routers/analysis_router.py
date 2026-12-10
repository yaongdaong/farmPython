# analysis_router.py
from datetime import datetime, timedelta
import logging
import os
from typing import Optional
import uuid
import time
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from app.utils.auth import get_current_user
from app.config import CROP_TEMP_MASTER
from app.database import get_db
from app.models import Crop, Farm, PestDiagnosisLogModel, User
from app.schemas.crop import CropAnalysisRequest, CropAnalysisResponse, NotificationTrigger, WeatherInfo
from app.services.ai_service import fetch_and_calculate_market_prediction, pest_predictor
from app.services.weather_service import fetch_historical_gdd, fetch_weather_data, get_grid_coords

logger = logging.getLogger("farm_analytics")
router = APIRouter(prefix="/api", tags=["Analysis"])

UPLOAD_DIR = "uploads"
ESTIMATED_DAILY_GDD = 8.0
os.makedirs(UPLOAD_DIR, exist_ok=True)


def get_crop_spec(crop_name: Optional[str]) -> dict:
    if not crop_name:
        return CROP_TEMP_MASTER["default"]
    for key, spec in CROP_TEMP_MASTER.items():
        if key != "default" and key in crop_name:
            return spec
    return CROP_TEMP_MASTER["default"]


def _save_and_predict_pest(upload_dir: str, original_filename: Optional[str], file_obj) -> tuple[str, dict]:
    safe_name = os.path.basename(original_filename or "leaf.jpg")
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    file_path = os.path.join(upload_dir, unique_name)

    with open(file_path, "wb") as buffer:
        while chunk := file_obj.read(1024 * 1024):
            buffer.write(chunk)

    prediction = pest_predictor.predict_pest(file_path)
    return unique_name, prediction



@router.get("/crops/list")
async def get_farm_crops(
    user_id: str = Header(..., alias="X-User-Id"),
    db: Session = Depends(get_db)
):
    """현재 로그인한 사용자가 소유한 농장의 작물 목록 조회"""

    try:
        # 1. 실제 로그인 사용자 조회
        user = get_current_user(db, user_id)

        # 2. 해당 사용자의 농장에 등록된 작물 조회
        rows = (
            db.query(Crop.name)
            .join(Farm, Crop.farmId == Farm.id)
            .filter(
                Farm.userId == user.id,
                Crop.name.isnot(None)
            )
            .all()
        )

        # 3. 작물 이름 목록 추출
        crop_list = [row[0] for row in rows]

        return {
            "success": True,
            "crops": crop_list,
            "has_crops": len(crop_list) > 0,
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.error(
            "농장 작물 목록 조회 실패: %s",
            e,
            exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail="농장 작물 목록 조회 중 오류가 발생했습니다."
        )



@router.post("/analyze-crop", response_model=CropAnalysisResponse)
async def analyze_crop(req: CropAnalysisRequest):
    """작물의 파종일, 영농일지 및 기상 데이터를 기반으로 적산온도(GDD)와 예상 수확일을 분석합니다."""
    try:
        nx, ny, region_name = get_grid_coords(req.address_str)
        weather_data = await fetch_weather_data(nx, ny)

        current_weather = (
            req.recent_weather[-1]
            if req.recent_weather
            else WeatherInfo(
                date=datetime.now().strftime("%Y-%m-%d"),
                temp=weather_data["current_temp"],
                avg_temp=weather_data["avg_temp"],
                humidity=weather_data["humidity"],
                rain=weather_data["rain"],
                sky=weather_data["sky"],
                solHours=weather_data.get("solHours", 8.0),
            )
        )

        crop_spec = get_crop_spec(req.crop_name)
        base_temp = req.base_temp if req.base_temp is not None else crop_spec["base_temp"]
        target_temp = req.target_gdd if req.target_gdd is not None else crop_spec["target_temp"]
        crop_category = crop_spec["category"]
        buffer_days = crop_spec.get("buffer_days", 3)

        current_avg_temp = current_weather.avg_temp if current_weather.avg_temp is not None else current_weather.temp
        today_effective_gdd = max(0.0, current_avg_temp - base_temp)
        expected_yield = round(req.area_pyeong * crop_spec["yield_per_pyeong"], 1)

        if req.status_type == "planned":
            return CropAnalysisResponse(
                crop_name=req.crop_name,
                crop_category=crop_category,
                accuracy_range=crop_spec["accuracy"],
                accumulated_gdd=0.0,
                target_accumulated_temp=target_temp,
                today_effective_gdd=round(today_effective_gdd, 2),
                gdd_progress_percent=0.0,
                estimated_harvest_date=None,
                harvest_buffer_range=None,
                expected_yield_kg=expected_yield,
                fertilizer_schedule=[],
                fertilizer_recommendation=None,
                notification_trigger=None,
                analysis_report=f"📅 [식재 계획 리포트]\n예상 총 수확량: 약 {expected_yield}kg",
                weather=current_weather,
            )

        gdd_result = await fetch_historical_gdd(
            address_str=req.address_str,
            plant_date=req.plant_date,
            base_temp=base_temp,
            target_gdd=target_temp,
            buffer_days=buffer_days,
            crop_category=crop_category,
            grid_x=nx,
            grid_y=ny,
        )

        past_acc_temp = gdd_result["current_accumulated_temp"]
        env_delay_days = gdd_result["environmental_delay_days"]
        remaining_gdd = max(0.0, target_temp - past_acc_temp)
        progress_percent = min(100.0, round((past_acc_temp / target_temp) * 100, 2)) if target_temp > 0 else 0.0

        days_to_harvest = int(-(-remaining_gdd // ESTIMATED_DAILY_GDD)) if remaining_gdd > 0 else 0
        total_days_to_harvest = days_to_harvest + env_delay_days
        expected_harvest_dt = datetime.now() + timedelta(days=total_days_to_harvest)
        expected_harvest_str = expected_harvest_dt.strftime("%Y-%m-%d")

        buffer_start = expected_harvest_dt - timedelta(days=1)
        buffer_end = expected_harvest_dt + timedelta(days=buffer_days)
        harvest_buffer_range = f"{buffer_start.strftime('%m월 %d일')} ~ {buffer_end.strftime('%m월 %d일')}"

        notification_trigger = None
        if req.previous_expected_harvest_date:
            try:
                prev_dt = datetime.strptime(req.previous_expected_harvest_date, "%Y-%m-%d")
                diff_days = (expected_harvest_dt - prev_dt).days
                if abs(diff_days) >= 1:
                    action_str = "연기" if diff_days > 0 else "당겨"
                    notification_trigger = NotificationTrigger(
                        triggered=True,
                        diff_days=diff_days,
                        message=f"기상 및 생육 변화로 예측 수확일이 {abs(diff_days)}일 {action_str}졌습니다. ({expected_harvest_str})",
                        action="SEND_DATE_CHANGE_SMS",
                    )
            except ValueError:
                logger.warning("잘못된 날짜 포맷: %s", req.previous_expected_harvest_date)

        if total_days_to_harvest in (1, 3):
            notification_trigger = NotificationTrigger(
                triggered=True,
                diff_days=total_days_to_harvest,
                message=f"수확 적기 D-{total_days_to_harvest}일 전입니다! 적산온도 도달률: {progress_percent}%",
                action="SEND_HARVEST_PREPARE_SMS",
            )

        report = (
            f"📊 [생육 분석 리포트 - {region_name}]\n"
            f"• 현재 적산온도: {past_acc_temp}℃ / {target_temp}℃ ({progress_percent}%)\n"
            f"• 환경 지연 패널티: +{env_delay_days}일 (일조량/연속 강우 반영)\n"
            f"• 예측 수확일: {expected_harvest_str} (약 {total_days_to_harvest}일 후)"
        )

        return CropAnalysisResponse(
            crop_name=req.crop_name,
            crop_category=crop_category,
            accuracy_range=crop_spec["accuracy"],
            accumulated_gdd=past_acc_temp,
            target_accumulated_temp=target_temp,
            today_effective_gdd=round(today_effective_gdd, 2),
            gdd_progress_percent=progress_percent,
            estimated_harvest_date=expected_harvest_str,
            harvest_buffer_range=harvest_buffer_range,
            expected_yield_kg=expected_yield,
            notification_trigger=notification_trigger,
            analysis_report=report,
            weather=current_weather,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("작물 분석 처리 중 오류 발생: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"작물 생육 분석 처리 중 내부 오류가 발생했습니다: {e}",
        )


@router.post("/pest-diagnosis")
async def pest_diagnosis(image: UploadFile = File(...), db: Session = Depends(get_db)):
    """작물 잎 사진을 업로드받아 AI 비전 모델로 병해충을 진단하고 결과를 DB에 저장합니다."""
    try:
        unique_name, ai_result = await run_in_threadpool(
            _save_and_predict_pest, UPLOAD_DIR, image.filename, image.file
        )

        disease_name = ai_result.get("disease_name")
        probability = ai_result.get("probability")
        prescription = ai_result.get("prescription")
        if not disease_name or probability is None or not prescription:
            raise ValueError("AI 병해충 진단 모델이 필수 예측 필드를 반환하지 않았습니다.")

        db_log = PestDiagnosisLogModel(
            image_path=f"/uploads/{unique_name}",
            disease_name=disease_name,
            probability=float(probability),
            prescription=prescription,
        )
        db.add(db_log)
        db.commit()
        db.refresh(db_log)

        return {
            "success": True,
            "data": {
                "id": db_log.id,
                "imageUrl": db_log.image_path,
                "diseaseName": db_log.disease_name,
                "probability": db_log.probability,
                "prescription": db_log.prescription,
                "createdAt": db_log.created_at.isoformat() if db_log.created_at else None,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error("AI 병해충 진단 처리 중 오류 발생: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"병해충 진단 처리 중 오류가 발생했습니다: {e}",
        )


@router.get("/crops/recommendations")
async def get_crop_recommendations(sigungu: str = "부산 수영구"):
    """기상청 격자 좌표 및 현재 기온·월 정보를 기반으로 파종 추천 작물을 산출합니다."""
    try:
        nx, ny, region_name = get_grid_coords(sigungu)
        weather_data = await fetch_weather_data(nx, ny)
        current_temp = weather_data.get("current_temp")
        current_month = datetime.now().month

        if current_month in (10, 11, 12):
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "월동 마늘 / 양파",
                    "description": f"{region_name} 지역 월동 재배 최적기. 현재 기온({current_temp}℃) 기준 토양 피복 및 서리·냉해 대비 필수.",
                    "d_day": "D-5",
                    "category": "채소류",
                },
                {
                    "rank": 2,
                    "crop_name": "하우스 시금치 / 상추",
                    "description": "온실 및 비닐하우스 내 단기 재배로 겨울철 직거래 수익 창출에 유리한 엽채류.",
                    "d_day": "즉시 파종 가능",
                    "category": "엽채류",
                },
            ]
        elif current_month in (3, 4, 5):
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "샤인머스캣 (포도)",
                    "description": f"{region_name} 지역 일조량 최적화. 초기 파종/묘목 수배 및 파종적기 4월 중순.",
                    "d_day": "D-12",
                    "category": "과수",
                },
                {
                    "rank": 2,
                    "crop_name": "참두릅 (봄나물)",
                    "description": "소비자 직거래 단가가 높은 귀한 임산물. 노지 및 경사지 재배 적합.",
                    "d_day": "D-18",
                    "category": "특용작물",
                },
            ]
        else:
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "여름 고추 / 상추",
                    "description": f"{region_name} 여름철 고온다습 환경 대응 병해충 관리형 작물.",
                    "d_day": "즉시 관리 필요",
                    "category": "채소류",
                },
                {
                    "rank": 2,
                    "crop_name": "가을 배추 / 무 사전 준비",
                    "description": "폭염 이후 가을 재배를 위한 육묘장 정비 및 토양 소독 시기.",
                    "d_day": "D-30",
                    "category": "채소류",
                },
            ]

        return {
            "success": True,
            "sigungu": region_name,
            "current_temp": current_temp,
            "season_month": current_month,
            "recommendations": recommendations,
        }
    except Exception as e:
        logger.error("파종 추천 조회 중 오류 발생: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"파종 추천 조회 중 오류가 발생했습니다: {e}",
        )


@router.get("/market/price-prediction")
async def get_market_price_prediction(
    crop_name: Optional[str] = None,
    estimated_harvest_date: Optional[str] = None,
    expected_yield_kg: Optional[float] = None,
    db: Session = Depends(get_db),
):
    try:
        return await fetch_and_calculate_market_prediction(
            db=db,
            crop_name=crop_name,
            estimated_harvest_date=estimated_harvest_date,
            expected_yield_kg=expected_yield_kg,
        )
    except Exception as e:
        logger.error("시세 예측 조회 중 오류 발생: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/weather/hazards")
async def analyze_weather_hazards(sigungu: str = "부산 수영구"):
    """기상청 API 데이터를 분석해 농작물 기상 재해 위험도를 산출합니다."""
    try:
        nx, ny, region_name = get_grid_coords(sigungu)
        weather_data = await fetch_weather_data(nx, ny)

        min_temp = weather_data.get("min_temp")
        max_wind = weather_data.get("max_wind")
        expected_rain = weather_data.get("rain")

        hazards = []

        if min_temp is not None and min_temp <= 3.0:
            hazards.append({
                "type": "frost",
                "title": f"서리·냉해 주의 (최저 {min_temp}℃)",
                "level": "주의",
                "description": "저온 피해 가능성이 있습니다. 미세살수 관수 또는 피복 조치를 검토하세요.",
            })
        else:
            hazards.append({
                "type": "frost",
                "title": f"기온 안정 (최저 {min_temp}℃)",
                "level": "정상",
                "description": "냉해 위험이 낮은 기온 상태입니다.",
            })

        if max_wind is not None and max_wind >= 10.0:
            hazards.append({
                "type": "wind",
                "title": f"강풍 예보 (최대 {max_wind}m/s)",
                "level": "시설점검",
                "description": "하우스 개폐기 고정 상태와 측창 밀폐 여부를 점검하세요.",
            })
        else:
            hazards.append({
                "type": "wind",
                "title": f"풍속 안정 (최대 {max_wind}m/s)",
                "level": "정상",
                "description": "강풍으로 인한 시설물 위험이 낮은 상태입니다.",
            })

        if expected_rain is not None and expected_rain >= 20.0:
            hazards.append({
                "type": "rain",
                "title": f"집중 강수 예보 ({expected_rain}mm)",
                "level": "스마트관수",
                "description": "토양 과습 우려가 있습니다. 예정된 관수량을 줄여 조정하세요.",
            })
        else:
            hazards.append({
                "type": "rain",
                "title": f"강수량 양호 ({expected_rain}mm)",
                "level": "정상",
                "description": "기존 관수 계획을 유지해도 무방한 강수 수준입니다.",
            })

        return {
            "success": True,
            "sigungu": region_name,
            "hazards": hazards,
        }
    except Exception as e:
        logger.error("기상 재해 분석 중 오류 발생: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"기상 재해 분석 중 오류가 발생했습니다: {e}",
        )


@router.get("/crop/{crop_id}/integrated-analysis")
async def get_integrated_farm_analysis(
    crop_id: int,
    user_id: str = Header(..., alias="X-User-Id"),
    db: Session = Depends(get_db),
):
    """crop_id를 기반으로 작물·농장 정보를 조회하고 GDD 및 KAMIS 시세 통합 분석을 수행합니다."""
    try:
        start_time = time.perf_counter()
        print("\n========== 통합 분석 API 시작 ==========")
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="로그인 사용자를 찾을 수 없습니다.")

        row = (
            db.query(Crop, Farm)
            .join(Farm, Crop.farmId == Farm.id)
            .filter(Crop.id == crop_id, Farm.userId == user.id)
            .first()
        )
        if not row:
            raise HTTPException(status_code=404, detail="해당 작물을 찾을 수 없거나 접근 권한이 없습니다.")

        crop, farm_info = row
        crop_name = crop.name
        address = farm_info.address

        if crop.cultivationMethod == "DIRECT_SEEDING":
            gdd_start_date = crop.plantDate
        elif crop.cultivationMethod == "TRANSPLANTING":
            gdd_start_date = crop.transplantDate
        else:
            raise HTTPException(status_code=400, detail="재배 방식을 선택해주세요.")

        if not gdd_start_date:
            raise HTTPException(status_code=400, detail="재배 방식에 맞는 파종일 또는 정식일을 등록해주세요.")

        if hasattr(gdd_start_date, "strftime"):
            gdd_start_date = gdd_start_date.strftime("%Y-%m-%d")

        crop_profile = get_crop_spec(crop_name)
        base_temp = crop.baseTemp if crop.baseTemp is not None else crop_profile["base_temp"]
        target_gdd = crop.targetGdd if crop.targetGdd is not None else crop_profile["target_temp"]
        yield_per_pyeong = crop_profile["yield_per_pyeong"]
        category = crop_profile["category"]

        if crop.area is None or crop.area <= 0:
            raise HTTPException(status_code=400, detail="해당 작물의 재배 면적을 등록해주세요.")

        area_pyeong = float(crop.area)
        grid_x, grid_y, _ = get_grid_coords(address)

        harvest_analysis = await fetch_historical_gdd(
            address_str=address,
            plant_date=gdd_start_date,
            base_temp=base_temp,
            target_gdd=target_gdd,
            grid_x=grid_x,
            grid_y=grid_y,
            db=db,  # DB 세션 전달
        )

        crop.currentGdd = round(harvest_analysis["current_accumulated_temp"])
        db.commit()
        db.refresh(crop)

        expected_total_yield = round(area_pyeong * yield_per_pyeong, 1)
        market_prediction = await fetch_and_calculate_market_prediction(
            db=db,
            crop_name=crop_name,
            estimated_harvest_date=harvest_analysis.get("estimated_harvest_date"),
            expected_yield_kg=expected_total_yield,
        )
        print(
            f"[성능] 통합 분석 API 전체 소요 시간: "
            f"{time.perf_counter() - start_time:.2f}초"
        )
        print("========== 통합 분석 API 종료 ==========\n")
        return {
            "success": True,
            "crop_id": crop.id,
            "farm_id": crop.farmId,
            "crop_name": crop_name,
            "category": category,
            "address": address,
            "cultivation_method": crop.cultivationMethod,
            "plant_date": crop.plantDate,
            "transplant_date": crop.transplantDate,
            "gdd_start_date": gdd_start_date,
            "bloom_date": crop.bloomDate,
            "harvest_info": harvest_analysis,
            "yield_info": {
                "cultivation_area_pyeong": area_pyeong,
                "yield_per_pyeong_kg": yield_per_pyeong,
                "expected_total_yield_kg": expected_total_yield,
            },
            "market_info": market_prediction,
        }
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error("통합 작물 분석 오류: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))