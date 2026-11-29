# weather_router.py: 기상청 날씨 및 기상 재해 예보 데이터를 조회하는 라우터입니다.

from fastapi import APIRouter, Query
from app.schemas.crop import WeatherRequest, WeatherInfo
from app.services.weather_service import WeatherService, get_grid_coords, fetch_weather_data

router = APIRouter(prefix="/api", tags=["Weather"])

@router.post("/weather", response_model=WeatherInfo)
async def get_current_weather(req: WeatherRequest):
    nx, ny, _ = get_grid_coords(req.address_str)
    realtime = await fetch_weather_data(nx, ny)
    return WeatherInfo(
        temp=realtime["current_temp"],
        avg_temp=realtime["avg_temp"],
        humidity=realtime["humidity"],
        rain=realtime["rain"],
        sky=realtime["sky"],
        solHours=0.0,
    )

@router.post("/grid-coords")
async def get_farm_grid_coords(req:WeatherRequest):
    """
    농장 주소를 받아 기상청 격자 좌표를 반환합니다.
    """
    nx, ny, region_name = get_grid_coords(req.address_str)

    return {
        "success": True,
        "gridX": nx,
        "gridY": ny,
        "regionName": region_name
    }

@router.get("/weather/hazards")
async def get_weather_hazards(sigungu: str = Query("부산 수영구", description="대상 지역 시군구")):
    """
    선택된 지역(시군구)의 기상청 격자 좌표를 구하고, 실시간 기상 분석을 통해 
    서리·냉해, 강풍, 폭우 등의 재해 예보 스마트 알림 리포트를 동적으로 반환합니다.
    """
    try:
        # 1. 격자 좌표 변환
        nx, ny, region_name = get_grid_coords(sigungu)
        
        # 2. 실시간 날씨 데이터 조회
        weather = await WeatherService.fetch_weather_data(nx, ny)
        
        min_temp = weather.get("min_temp", 2.1)
        max_wind = weather.get("max_wind", 4.0)
        rain = weather.get("rain", 0.0)

        hazards = []

        # 3. 실시간 임계값 기반 재해 위험 판별
        if min_temp <= 3.0:
            hazards.append({
                "type": "FROST",
                "title": f"[{region_name}] 내일 새벽 서리·냉해 특보 (최저 {min_temp}℃)",
                "level": "주의",
                "color": "amber",
                "description": "저온 피해 가능성 높음. 미세살수 관수 또는 부직포 피복 처리를 권장합니다."
            })
        else:
            hazards.append({
                "type": "FROST",
                "title": f"[{region_name}] 안전 기온 유지 (최저 {min_temp}℃)",
                "level": "정상",
                "color": "emerald",
                "description": "현재 기온 기준으로 냉해 위험이 낮습니다. 정상 생육 상태를 유지하세요."
            })

        if max_wind >= 10.0:
            hazards.append({
                "type": "WIND",
                "title": f"[{region_name}] 모레 강풍 예보 (최대 {max_wind}m/s)",
                "level": "시설점검",
                "color": "blue",
                "description": "비닐하우스 개폐기 고정 상태 확인 및 측창 밀폐 처리를 하세요."
            })
        else:
            hazards.append({
                "type": "WIND",
                "title": f"[{region_name}] 풍속 안정 (최대 {max_wind}m/s)",
                "level": "정상",
                "color": "emerald",
                "description": "시설물 파손 위험이 없는 안정적인 바람 상태입니다."
            })

        if rain >= 20.0:
            hazards.append({
                "type": "RAIN",
                "title": f"[{region_name}] 집중 강수 예보 ({rain}mm)",
                "level": "스마트관수",
                "color": "emerald",
                "description": "토양 수분 과다 예상. 예정된 자동 관수량을 기존 대비 50% 축소 조정하세요."
            })
        else:
            hazards.append({
                "type": "RAIN",
                "title": f"[{region_name}] 강수량 보통 (토양 적정)",
                "level": "정상",
                "color": "emerald",
                "description": "현재 강수 예보량이 적정하여 기존 관수 스케줄을 유지해도 무방합니다."
            })

        return {
            "success": True,
            "sigungu": region_name,
            "hazards": hazards
        }
    except Exception as e:
        print(f"❌ 기상 재해 분석 API 오류: {e}")
        return {
            "success": False,
            "sigungu": sigungu,
            "hazards": []
        }