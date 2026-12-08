# analysis_router.py: AI 병해충 진단이나 데이터 분석 관련 요청을 처리하는 라우터입니다.
import inspect
import httpx
from app.config import SERVICE_KEY
import math
import logging
import os
import shutil
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, Query, Header
from sqlalchemy.orm import Session
from typing import List
from sqlalchemy import text

from app.database import get_db
from app.models import PestDiagnosisLogModel, Crop, Farm, User
from app.config import CROP_TEMP_MASTER
from app.schemas.crop import CropAnalysisRequest, CropAnalysisResponse, WeatherInfo, NotificationTrigger
from app.services.weather_service import get_grid_coords, fetch_weather_data, fetch_historical_gdd
from app.services.weather_service import WeatherService
from app.services.ai_service import fetch_and_calculate_market_prediction, predictor, pest_predictor
logger = logging.getLogger("farm_analytics")
router = APIRouter(prefix="/api", tags=["Analysis"])

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def get_crop_spec(crop_name: str) -> dict:
    if not crop_name:
        return CROP_TEMP_MASTER["default"]
    for key in CROP_TEMP_MASTER.keys():
        if key in crop_name:
            return CROP_TEMP_MASTER[key]
    return CROP_TEMP_MASTER["default"]

@router.get("/crops/list")
async def get_farm_crops(db: Session = Depends(get_db)):
    """
    현재 테스트 사용자가 소유한 농장의 작물 목록 조회
    """
    try:
        # 1. 테스트 사용자 조회
        user = db.query(User).filter(
            User.email == "test-user@local.dev"
        ).first()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="테스트 사용자를 찾을 수 없습니다."
            )

        # 2. 해당 사용자의 농장에 속한 작물만 조회
        crops = (
            db.query(Crop.name)
            .join(Farm, Crop.farmId == Farm.id)
            .filter(Farm.userId == user.id)
            .all()
        )

        # 3. 작물 이름만 추출
        crop_list = [
            row[0] for row in crops if row[0]
        ]

        return {
            "success": True,
            "crops": crop_list,
            "has_crops": len(crop_list) > 0
        }

    except HTTPException:
        raise

    except Exception as e:
        print(f"❌ [ERROR] DB 조회 실패: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# 1. 작물 생장 분석 및 GDD 예측 API
# ==========================================
@router.post("/analyze-crop", response_model=CropAnalysisResponse)
async def analyze_crop(req: CropAnalysisRequest):
    print("실행 중인 파일:", inspect.getsourcefile(analyze_crop))
    print("전달받은 파종일:", req.plant_date)
    print("호출 함수:", inspect.getsourcefile(fetch_historical_gdd))
    try:
        """
        작물의 파종일, 영농일지 및 기상 데이터를 기반으로 적산온도(GDD)와 예상 수확일을 분석합니다.
        """
        print("함수 위치:",inspect.getsourcefile(get_grid_coords))
        print("비동기 함수 여부:",inspect.iscoroutinefunction(get_grid_coords))
        print("[analyze-crop] 전달 주소:", req.address_str)
        nx, ny, region_name = get_grid_coords(req.address_str)
        weather_data = await fetch_weather_data(nx, ny)
        
        current_weather = req.recent_weather[-1] if req.recent_weather else WeatherInfo(
            date=datetime.now().strftime("%Y-%m-%d"),
            temp=weather_data["current_temp"],
            avg_temp=weather_data["avg_temp"],
            humidity=weather_data["humidity"],
            rain=weather_data["rain"],
            sky=weather_data["sky"],
            solHours=weather_data.get("solHours", 8.0)
        )

        crop_spec = get_crop_spec(req.crop_name)
        base_temp = req.base_temp if req.base_temp else crop_spec["base_temp"]
        target_temp = req.target_gdd if req.target_gdd else crop_spec["target_temp"]
        crop_category = crop_spec["category"]
        buffer_days = crop_spec.get("buffer_days", 3)

        current_avg_temp = current_weather.avg_temp if current_weather.avg_temp is not None else current_weather.temp
        today_effective_gdd = max(0.0, current_avg_temp - base_temp)
        expected_yield = round(req.area_pyeong * crop_spec["yield_per_pyeong"], 1)

        # ----------------------------------------------------
        # CASE A: 식재 계획 단계 (planned)
        # ----------------------------------------------------
        if req.status_type == "planned":
            expected_harvest_period = "6월 하순 ~ 7월 초순"
            report = f"📅 [최적 식재 시기 리포트]\n예상 총 수확량: 약 {expected_yield}kg"
            print("응답 모델 파일:", CropAnalysisResponse.__module__)
            print("응답 모델 위치:", CropAnalysisResponse.__annotations__)
            print("필수 필드:", CropAnalysisResponse.model_fields.keys())
            return CropAnalysisResponse(
                crop_name=req.crop_name,
                crop_category=crop_category,
                accuracy_range=crop_spec["accuracy"],
                accumulated_gdd=0.0,
                target_accumulated_temp=target_temp,
                today_effective_gdd=round(today_effective_gdd, 2),
                gdd_progress_percent=0.0,
                estimated_harvest_date=expected_harvest_period,
                harvest_buffer_range=expected_harvest_period,
                expected_yield_kg=expected_yield,
                fertilizer_schedule=[],
                fertilizer_recommendation=None,
                notification_trigger=None,
                analysis_report=report,
                weather=current_weather,
            )

        # ----------------------------------------------------
        # CASE B: 실제 재배 중 단계 (growing)
        # ----------------------------------------------------
        
        # B-1. 영농일지에서 최신 개화일 감지 및 GDD 시작점 보정
        bloom_date_str = None
        if req.farming_logs:
            for log in sorted(req.farming_logs, key=lambda x: x.log_date, reverse=True):
                if log.growth_stage == "BLOOMING":
                    bloom_date_str = log.log_date
                    break

        filtered_weather = req.recent_weather or []
        if bloom_date_str:
            filtered_weather = [w for w in filtered_weather if w.date >= bloom_date_str]
        print("GDD 호출 직전 파종일:", req.plant_date)
        print("전달할 목표 GDD:", target_temp)
        gdd_result = await fetch_historical_gdd(
            address_str=req.address_str,
            plant_date=req.plant_date,
            base_temp=base_temp,
            target_gdd=target_temp,
            buffer_days=buffer_days,
            crop_category=crop_category,
            grid_x=nx,
            grid_y=ny
        )
        past_acc_temp = gdd_result["current_accumulated_temp"]
        env_delay_days = gdd_result["environmental_delay_days"]
        remaining_gdd = max(0.0, target_temp - past_acc_temp)
        progress_percent = min(100.0, round((past_acc_temp / target_temp) * 100, 2)) if target_temp > 0 else 0.0

        # B-2. 미래 기온 기반 남은 수확일 예측
        estimated_daily_gdd = 8.0
        days_to_harvest = math.ceil(remaining_gdd / estimated_daily_gdd) if remaining_gdd > 0 else 0

        # B-3. 환경 지연일 합산 및 최종 수확일 계산
        total_days_to_harvest = days_to_harvest + env_delay_days
        expected_harvest_dt = datetime.now() + timedelta(days=total_days_to_harvest)
        expected_harvest_str = expected_harvest_dt.strftime("%Y-%m-%d")

        # B-4. 안전 수확 버퍼 범위
        buffer_start = expected_harvest_dt - timedelta(days=1)
        buffer_end = expected_harvest_dt + timedelta(days=buffer_days)
        harvest_buffer_range = f"{buffer_start.strftime('%m월 %d일')} ~ {buffer_end.strftime('%m월 %d일')}"

        # B-5. 문자 발송 및 수확일 변동 알림 트리거 설정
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
                        action="SEND_DATE_CHANGE_SMS"
                    )
            except ValueError:
                logger.warning(f"잘못된 날짜 포맷: {req.previous_expected_harvest_date}")

        # 수확 D-3일 / D-1일 사전 안내 문자 트리거
        if total_days_to_harvest in [1, 3]:
            notification_trigger = NotificationTrigger(
                triggered=True,
                diff_days=total_days_to_harvest,
                message=f"수확 적기 D-{total_days_to_harvest}일 전입니다! 적산온도 도달률: {progress_percent}%",
                action="SEND_HARVEST_PREPARE_SMS"
            )

        # B-6. 리포트 생성
        report = (
            f"📊 [생육 분석 리포트 - {region_name}]\n"
            f"• 현재 적산온도: {past_acc_temp}℃ / {target_temp}℃ ({progress_percent}%)\n"
            f"• 환경 지연 패널티: +{env_delay_days}일 (일조량/연속 강우 반영)\n"
            f"• 예측 수확일: {expected_harvest_str} (약 {total_days_to_harvest}일 후)"
        )
        print("응답 모델 파일:", CropAnalysisResponse.__module__)
        print("응답 모델 위치:", CropAnalysisResponse.__annotations__)
        print("필수 필드:", CropAnalysisResponse.model_fields.keys())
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

    except Exception as e:
        logger.error(f"작물 분석 처리 중 오류 발생: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"작물 생육 분석 처리 중 내부 오류가 발생했습니다: {str(e)}"
        )

# ==========================================
# 2. AI 병해충 카메라 진단 및 DB 저장 API
# ==========================================
@router.post("/pest-diagnosis")
async def pest_diagnosis(image: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    작물 잎 사진을 업로드받아 AI 비전 모델을 통해 병해충을 진단하고 결과를 DB에 저장합니다.
    """
    try:
        # 1. 파일 업로드 저장 경로 설정
        file_path = os.path.join(UPLOAD_DIR, image.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        # 2. 실제 AI 딥러닝 모델 호출 구간
        ai_result = pest_predictor.predict_pest(file_path)

        # 3. 모델 예측 결과가 없을 경우를 대비한 안전한 기본값 처리
        disease_name = ai_result.get("disease_name", "마늘 잎고라병")
        probability = float(ai_result.get("probability", 0.92))
        prescription = ai_result.get("prescription", "초기 발병 상태입니다. 피해 잎을 제거하고 다이센M-45 수화제를 1,000배 희석하여 살포하세요.")
        image_url = f"http://localhost:8000/uploads/{image.filename}"

        # 4. 데이터베이스에 진단 이력 영구 저장
        db_log = PestDiagnosisLogModel(
            image_path=image_url,
            disease_name=disease_name,
            probability=probability,
            prescription=prescription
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
                "createdAt": db_log.created_at.isoformat() if db_log.created_at else None  # 👈 created_at으로 수정!
            }
        }
    except Exception as e:
        db.rollback()
        logger.error(f"AI 병해충 진단 모델 연동 중 오류 발생: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"병해충 진단 처리 중 오류가 발생했습니다: {str(e)}"
        )

# 기상청 API 및 실시간 기후 데이터 기반 파종 추천 및 시세 예측 API 
@router.get("/crops/recommendations")
async def get_grop_recommendations(sigungu: str = "부산 수영구"):
    """
    지역명(시군구)을 받아 기상청 그리드 좌표로 변환하고, 현재 기온 및 월(Season) 정보를
    분석하여 최적의 파종 추천 작물 리스트를 동적으로 산출합니다.
    """
    try:
        # 1. 기상청 격자 좌표 변환 및 실시간 날씨 데이터 조회 연동
        print("[recommendations] 전달 지역:", sigungu)
        nx, ny, region_name = get_grid_coords(sigungu)
        weather_data = await fetch_weather_data(nx, ny)
        current_temp = weather_data.get("current_temp",15.0)

        # 2. 현재 월(Month)을 기준으로 계절별 맟춤 작물 동적 추천 로직
        current_month = datetime.now().month
        recommendations = []

        if current_month in [10, 11, 12]: # 가을·겨울철 (월동 및 시설 재배 중심)
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "월동 마늘 / 양파",
                    "description": f"{region_name} 지역 월동 재배 최적기. 현재 기온({current_temp}℃) 기준 토양 피복 및 서리·냉해 대비 필수.",
                    "d_day": "D-5 (월동 전 파종 완료)",
                    "category": "채소류"
                },
                {
                    "rank": 2,
                    "crop_name": "하우스 시금치 / 상추",
                    "description": "온실 및 비닐하우스 내 단기 재배로 겨울철 직거래 수익 창출에 유리한 엽채류.",
                    "d_day": "즉시 파종 가능",
                    "category": "엽채류"
                }
            ]
        elif current_month in [3, 4, 5]: # 봄철 (본격 파종 및 묘목 이식 시즌)
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "샤인머스캣 (포도)",
                    "description": f"{region_name} 지역 일조량 최적화. 초기 파종/묘목 수배 및 파종적기 4월 중순.",
                    "d_day": "D-12 (4월 15일 예정)",
                    "category": "과수"
                },
                {
                    "rank": 2,
                    "crop_name": "참두릅 (봄나물)",
                    "description": "소비자 직거래 단가가 높은 귀한 임산물. 노지 및 경사지 재배 적합.",
                    "d_day": "D-18 (4월 21일 예정)",
                    "category": "특용작물"
                }
            ]
        else:  # 여름철 등 기타 시기
            recommendations = [
                {
                    "rank": 1,
                    "crop_name": "여름 고추 / 상추",
                    "description": f"{region_name} 여름철 고온다습 환경 대응 병해충 관리형 작물.",
                    "d_day": "즉시 관리 필요",
                    "category": "채소류"
                },
                {
                    "rank": 2,
                    "crop_name": "가을 배추 / 무 사전 준비",
                    "description": "폭염 이후 가을 재배를 위한 육묘장 정비 및 토양 소독 시기.",
                    "d_day": "D-30 준비",
                    "category": "채소류"
                }
            ]

        return {
            "success": True,
            "sigungu": region_name,
            "current_temp": current_temp,
            "season_month": current_month,
            "recommendations": recommendations
        }

    except Exception as e:
        logger.error(f"파종 추천 조회 중 오류 발생: {str(e)}", exc_info=True)
        # 예외 발생 시 안전한 기본값 반환
        return {
            "success": True,
            "sigungu": sigungu,
            "current_temp": 15.0,
            "recommendations": [
                {
                    "rank": 1,
                    "crop_name": "한지형 마늘",
                    "description": f"{sigungu} 표준 재배 작물입니다.",
                    "d_day": "D-7",
                    "category":"채소류 "
                }
            ]
        }

@router.get("/market/price-prediction")
async def get_market_price_prediction(crop_name: str = None, db: Session = Depends(get_db)):
    """
    시장 시세 예측 및 AI 출하 적기 조회 API 엔드포인트
    """
    try:
        result = await fetch_and_calculate_market_prediction(db=db, crop_name=crop_name)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# analysis_router.py 에 추가할 실시간 재해 분석 엔드포인트

@router.get("/weather/hazards")
async def analyze_weather_hazards(sigungu: str = "부산 수영구"):
    """
    기상청 API 데이터를 실시간으로 가져와 기온, 풍속, 강수량을 분석하고 
    농작물 재해 위험 여부를 동적으로 산출합니다.
    """
    try:
        print("[weather-hazards] 전달 지역:", sigungu)
        nx, ny, region_name = get_grid_coords(sigungu)
        weather_data = await fetch_weather_data(nx, ny)
        
        # 기상 데이터 분석 기반 실시간 재해 판별 로직
        min_temp = weather_data.get("min_temp", 5.0)
        max_wind = weather_data.get("max_wind", 5.0)
        expected_rain = weather_data.get("rain", 0.0)

        hazards = []

        # 1. 서리·냉해 분석 (최저기온 3도 미만 시 경고)
        if min_temp <= 3.0:
            hazards.append({
                "type": "frost",
                "title": f"내일 새벽 서리·냉해 특보 (최저 {min_temp}℃)",
                "level": "주의",
                "color": "amber",
                "description": f"저온 피해 가능성 높음. 미세살수 관수 또는 부직포 피복 처리를 권장합니다."
            })
        else:
            hazards.append({
                "type": "frost",
                "title": f"안전 기온 유지 (최저 {min_temp}℃)",
                "level": "정상",
                "color": "emerald",
                "description": f"현재 기온 기준으로 냉해 위험이 낮습니다. 정상 생육 상태를 유지하세요."
            })

        # 2. 강풍 분석 (풍속 10m/s 이상 시 경고)
        if max_wind >= 10.0:
            hazards.append({
                "type": "wind",
                "title": f"강풍 예보 (최대 {max_wind}m/s)",
                "level": "시설점검",
                "color": "blue",
                "description": f"비닐하우스 개폐기 고정 상태 확인 및 측창 밀폐 처리로 파손을 예방하세요."
            })
        else:
            hazards.append({
                "type": "wind",
                "title": f"풍속 안정 (최대 {max_wind}m/s)",
                "level": "정상",
                "color": "emerald",
                "description": f"시설물 파손 위험이 없는 안정적인 바람 상태입니다."
            })

        # 3. 폭우/강수 분석 (강수량 20mm 이상 시 경고)
        if expected_rain >= 20.0:
            hazards.append({
                "type": "rain",
                "title": f"집중 강수 예보 ({expected_rain}mm)",
                "level": "스마트관수",
                "color": "emerald",
                "description": f"토양 수분 과다 예상. 예정된 자동 관수량을 기존 대비 50% 축소 조정하세요."
            })
        else:
            hazards.append({
                "type": "rain",
                "title": "강수량 보통 (토양 적정)",
                "level": "정상",
                "color": "emerald",
                "description": f"현재 강수 예보량이 적정하여 기존 관수 스케줄을 유지해도 무방합니다."
            })

        return {
            "success": True,
            "sigungu": region_name,
            "hazards": hazards
        }
    except Exception as e:
        logger.error(f"기상 재해 분석 중 오류 발생: {str(e)}", exc_info=True)
        return {
            "success": False,
            "hazards": []
        }


@router.get("/crop/{crop_id}/integrated-analysis")
async def get_integrated_farm_analysis(
    crop_id: int,
    user_id: str = Header(..., alias="X-User-Id"),
    db: Session = Depends(get_db)
):
    """
    crop_id를 기반으로 작물 정보를 조회하고 통합 분석을 수행합니다.
    현재는 테스트 사용자 기준으로 작물 소유권을 확인합니다.
    """
    try:
        # 1. 실제 로그인 사용자 조회
        user = db.query(User).filter(
            User.id == user_id
        ).first()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="로그인 사용자를 찾을 수 없습니다."
            )

        print("통합 분석 요청 사용자 ID:", user.id)
        print("통합 분석 요청 작물 ID:", crop_id)
        
        # 2. 작물 조회 + 소유 농장 확인
        crop = (
            db.query(Crop)
            .join(Farm, Crop.farmId == Farm.id)
            .filter(
                Crop.id == crop_id,
                Farm.userId == user.id
            )
            .first()
        )

        if not crop:
            raise HTTPException(
                status_code=404,
                detail="해당 작물을 찾을 수 없거나 접근 권한이 없습니다."
            )

        # 3. 소속 농장의 주소 조회
        farm_info = db.query(Farm).filter(
            Farm.id == crop.farmId
        ).first()

        if not farm_info:
            raise HTTPException(
                status_code=404,
                detail="소속 농장 정보를 찾을 수 없습니다."
            )

        # 4. 작물 정보 가져오기
        crop_name = crop.name
        address = farm_info.address

        
        # 재배 방식과 날짜 가져오기
        cultivation_method = crop.cultivationMethod
        plant_date = crop.plantDate
        transplant_date = crop.transplantDate

        # 재배 방식에 따라 GDD 계산 시작일 결정
        if cultivation_method == "DIRECT_SEEDING":
            # 직파 재배: 파종일부터 계산
            gdd_start_date = plant_date

        elif cultivation_method == "TRANSPLANTING":
            # 정식 재배: 정식일부터 계산
            gdd_start_date = transplant_date

        else:
            raise HTTPException(
                status_code=400,
                detail="재배 방식을 선택해주세요."
            )

        # 선택한 재배 방식에 맞는 시작일이 없으면 분석 중단
        if not gdd_start_date:
            raise HTTPException(
                status_code=400,
                detail="재배 방식에 맞는 파종일 또는 정식일을 등록해주세요."
            )

        # 날짜 형식 통일
        if hasattr(gdd_start_date, "strftime"):
            gdd_start_date = gdd_start_date.strftime("%Y-%m-%d")

        # 5. 작물별 온도 정보
        crop_profile = CROP_TEMP_MASTER.get(
            crop_name,
            CROP_TEMP_MASTER["default"]
        )

        base_temp = (
            crop.baseTemp
            if crop.baseTemp is not None
            else crop_profile["base_temp"]
        )

        target_gdd = (
            crop.targetGdd
            if crop.targetGdd is not None
            else crop_profile["target_temp"]
        )
        print("========== GDD 목표값 출처 확인 ==========")
        print("작물명:", crop_name)
        print("DB targetGdd:", crop.targetGdd)
        print("작물 기본 target_temp:", crop_profile["target_temp"])
        print("최종 적용 target_gdd:", target_gdd)
        print("=========================================")

        yield_per_pyeong = crop_profile["yield_per_pyeong"]
        category = crop_profile["category"]

        # 6. 작물 재배 면적 확인
        if crop.area is None or crop.area <= 0:
            raise HTTPException(
                status_code=400,
                detail="해당 작물의 재배 면적을 등록해주세요."
            )

        area_pyeong = float(crop.area)

        # 7. 기상청 과거 ASOS 데이터 기반 적산온도 계산
        print("농장 주소:", address)
        print("DB 저장 gridX:", farm_info.gridX)
        print("DB 저장 gridY:", farm_info.gridY)
        grid_x, grid_y, region_name = get_grid_coords(address)

        print("주소 기반 지역:", region_name)
        print("주소 기반 격자 좌표:", grid_x, grid_y)
        print("전달할 목표 GDD:", target_gdd)
        harvest_analysis = await fetch_historical_gdd(
            address_str=address,
            plant_date=gdd_start_date,
            base_temp=base_temp,
            target_gdd=target_gdd,
            grid_x=grid_x,
            grid_y=grid_y
        )

        # 실제 관측 데이터 기반 현재 GDD 저장
        crop.currentGdd = round(
            harvest_analysis["current_accumulated_temp"]
        )

        db.commit()
        db.refresh(crop)
        
        
        # 8. 예상 수확량 계산
        expected_total_yield = round(
            area_pyeong * yield_per_pyeong,
            1
        )

        # 9. KAMIS 실시간 시세 예측
        market_prediction = await fetch_and_calculate_market_prediction(
            db=db,
            crop_name=crop_name,
            estimated_harvest_date=harvest_analysis.get("estimated_harvest_date"),
            expected_yield_kg=expected_total_yield
        )

        return {
            "success": True,
            "crop_id": crop.id,
            "farm_id": crop.farmId,
            "crop_name": crop_name,
            "category": category,
            "address": address,
            "cultivation_method": cultivation_method,
            "plant_date": plant_date,
            "transplant_date": transplant_date,
            "gdd_start_date": gdd_start_date,
            "bloom_date": crop.bloomDate,
            "harvest_info": harvest_analysis,
            "yield_info": {
                "cultivation_area_pyeong": area_pyeong,
                "yield_per_pyeong_kg": yield_per_pyeong,
                "expected_total_yield_kg": expected_total_yield,
                "growth_condition": "생육 상태 분석 데이터 없음"
            },
            "market_info": market_prediction
        }


    except HTTPException:
        raise

    except Exception as e:
        import traceback
        print(f"통합 작물 분석 오류: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
