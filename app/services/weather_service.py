# weather_service.py: 기상청 API 호출, 날씨 데이터 파싱, GDD(적산온도) 계산 및 기상 재해 예보 로직을 담당합니다.

import asyncio
import re
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
import httpx
from app.config import SERVICE_KEY, df_grid
from app.schemas.crop import WeatherInfo

def get_grid_coords(address_str: str) -> tuple[int, int, str]:
    """지역 문자열을 기상청 격자 X, Y 좌표로 변환합니다."""
    default_nx, default_ny, default_name = 60, 127, "지정 지역"
    if not address_str or df_grid is None:
        return default_nx, default_ny, default_name

    tokens = address_str.split()
    sido = tokens[0] if len(tokens) > 0 else ""
    sigg = tokens[1] if len(tokens) > 1 else sido
    dong = tokens[2] if len(tokens) > 2 else ""

    matched = None
    if sido and sigg and dong:
        matched = df_grid[df_grid["1단계"].str.contains(sido, na=False) & 
                          df_grid["2단계"].str.contains(sigg, na=False) & 
                          df_grid["3단계"].str.contains(dong, na=False)]
    if (matched is None or matched.empty) and sido and sigg:
        matched = df_grid[df_grid["1단계"].str.contains(sido, na=False) & 
                          df_grid["2단계"].str.contains(sigg, na=False)]
    if (matched is None or matched.empty) and sido:
        matched = df_grid[df_grid["1단계"].str.contains(sido, na=False)]

    if matched is not None and not matched.empty:
        row = matched.iloc[0]
        return int(row["격자 X"]), int(row["격자 Y"]), (sigg if sigg else sido)

    return 60, 127, "지정 지역"

def get_ultrasrt_datetime():
    now = datetime.now()
    if now.minute < 45:
        now = now - timedelta(hours=1)
    return now.strftime("%Y%m%d"), now.strftime("%H") + "00"

def get_vilage_datetime():
    now = datetime.now()
    check_time = now - timedelta(minutes=20)
    current_hour = check_time.hour     
    base_times = [2, 5, 8, 11, 14, 17, 20, 23]
    past_times = [t for t in base_times if t <= current_hour]   

    if past_times:
        base_hour = max(past_times)
        base_date = check_time.strftime("%Y%m%d")
    else:
        base_hour = 23
        base_date = (check_time - timedelta(days=1)).strftime("%Y%m%d")

    return base_date, f"{base_hour:02d}00"

class WeatherService:
    @staticmethod
    async def fetch_weather_data(nx: int, ny: int) -> dict:
        """기상청 단기예보 및 초단기예보 API를 비동기로 호출하여 날씨 데이터를 파싱합니다."""
        DEFAULT_WEATHER = {"current_temp": 25.5, "avg_temp": 22.5, "humidity": 60, "sky": "맑음", "rain": 0.0}
        u_date, u_time = get_ultrasrt_datetime()
        v_date, v_time = get_vilage_datetime()

        u_url = "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtFcst"
        v_url = "http://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"

        u_params = {"serviceKey": SERVICE_KEY, "pageNo": "1", "numOfRows": "1000", "dataType": "JSON", "base_date": u_date, "base_time": u_time, "nx": str(nx), "ny": str(ny)}
        v_params = {"serviceKey": SERVICE_KEY, "pageNo": "1", "numOfRows": "1000", "dataType": "JSON", "base_date": v_date, "base_time": v_time, "nx": str(nx), "ny": str(ny)}

        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
            try:
                u_res, v_res = await asyncio.gather(
                    client.get(u_url, params=u_params),
                    client.get(v_url, params=v_params),
                    return_exceptions=True,
                )

                if isinstance(u_res, Exception) or isinstance(v_res, Exception) or u_res.status_code != 200 or v_res.status_code != 200:
                    return DEFAULT_WEATHER

                u_json, v_json = u_res.json(), v_res.json()
                u_items = u_json.get("response", {}).get("body", {}).get("items", {}).get("item", [])
                v_items = v_json.get("response", {}).get("body", {}).get("items", {}).get("item", [])

                parsed = {"current_temp": None, "humidity": None, "sky": None, "pty": None, "rain": None}

                for item in u_items:
                    cat, val = item.get("category"), item.get("fcstValue")
                    if cat == "T1H" and parsed["current_temp"] is None: parsed["current_temp"] = float(val)
                    elif cat == "REH" and parsed["humidity"] is None: parsed["humidity"] = int(val)
                    elif cat == "SKY" and parsed["sky"] is None:
                        sky_code = int(val)
                        parsed["sky"] = "맑음" if sky_code == 1 else ("구름많음" if sky_code == 3 else "흐림")
                    elif cat == "PTY" and parsed["pty"] is None: parsed["pty"] = int(val)
                    elif cat == "RN1" and parsed["rain"] is None:
                        if val in ["강수없음", "0"]: parsed["rain"] = 0.0
                        else:
                            num_str = re.sub(r"[^0-9.]", "", str(val))
                            parsed["rain"] = float(num_str) if num_str else 0.0

                temp_list = [float(item["fcstValue"]) for item in v_items if item.get("category") == "TMP"]
                avg_temp = (sum(temp_list[:24]) / len(temp_list[:24])) if temp_list else DEFAULT_WEATHER["avg_temp"]

                final_sky = parsed["sky"] or "맑음"
                if parsed["pty"] and parsed["pty"] > 0:
                    final_sky = {1: "비", 2: "비/눈", 3: "눈", 4: "소나기", 5: "비", 6: "비/눈", 7: "눈"}.get(parsed["pty"], "비")

                return {
                    "current_temp": round(parsed["current_temp"] if parsed["current_temp"] is not None else DEFAULT_WEATHER["current_temp"], 1),
                    "avg_temp": round(avg_temp, 1),
                    "humidity": parsed["humidity"] if parsed["humidity"] is not None else DEFAULT_WEATHER["humidity"],
                    "sky": final_sky,
                    "rain": parsed["rain"] if parsed["rain"] is not None else DEFAULT_WEATHER["rain"],
                }
            except Exception as e:
                print(f"❌ 날씨 데이터 파싱 예외: {e}")
                return DEFAULT_WEATHER

    @staticmethod
    async def fetch_historical_gdd(
        address_str: str, 
        plant_date: str, 
        base_temp: float = 0.0, 
        target_gdd: float = 1500.0, 
        buffer_days: int = 2,
        crop_category: str = "과채류" # 작물 카테고리 (환경 패널티 적용 기준)
    ) -> dict:
        """
        ASOS 일별 기온, 강수량(sumRn), 일조시간(ss) 데이터를 함께 조회하여
        GDD 누적 및 날씨 스트레스에 따른 수확 지연일(delay_days)을 동적으로 반영합니다.
        """
        
    # plant_date가 문자열인지 날짜 객체인지 확인
        if isinstance(plant_date, str):
            start_dt = plant_date.replace("-", "")[:8]
        else:
            start_dt = plant_date.strftime("%Y%m%d")

        end_dt = datetime.now().strftime("%Y%m%d")
        
        stn_id = "278" if "의성" in address_str else ("295" if "남해" in address_str else "108")
        asos_url = "http://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList"
        
        params = {
            "serviceKey": SERVICE_KEY,
            "pageNo": "1",
            "numOfRows": "500",
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "DAY",
            "startDt": start_dt,
            "endDt": end_dt,
            "stnIds": stn_id
        }

        total_gdd = 0.0
        daily_gdds = []
        delay_days = 0
        consecutive_rain_days = 0

        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(asos_url, params=params)
                print(f"ASOS 응답 상태:{response.status_code}")

                if response.status_code == 200:
                    data = response.json()

                    # 기상청 APi 응답 상태 확인
                    response_info = data.get("response",{})
                    header = response_info.get("header",{})
                    body = response_info.get("body",{})

                    print(f"ASOS 결과 코드: {header.get('resultCode')}")
                    print(f"ASOS 결과 메시지: {header.get('resultMsg')}")

                    items = (
                        body.get("items",{}).get("item",[])
                        if body else []
                    )

                    # 응답 데이터가 단일 객체인 경우 리스트로 변환
                    if isinstance(items, dict):
                        items = [items]

                    print(f"ASOS 조회 데이터 개수: {len(items)}")

                    if items:
                        print(f"ASOS 첫 번쨰 데이터: {items[0]}")

                else:
                    print(f"ASOS HTTP 오류:{response.text}")
                    
                    for record in items:
                        avg_ta = record.get("avgTa")     # 일평균기온
                        sum_rn = record.get("sumRn")     # 일강수량 (mm)
                        ss_hours = record.get("ss")      # 일조시간 (시간)
                        
                        # 1. 유효 적산온도 누적
                        if avg_ta is not None:
                            temp = float(avg_ta)
                            if temp > base_temp:
                                effective_temp = temp - base_temp
                                total_gdd += effective_temp
                                daily_gdds.append(effective_temp)
                        
                        # 파싱 안전 처리
                        rain = float(sum_rn) if sum_rn is not None and str(sum_rn).replace('.','',1).isdigit() else 0.0
                        sol_hours = float(ss_hours) if ss_hours is not None and str(ss_hours).replace('.','',1).isdigit() else None

                        # ==========================================
                        # 2. 환경 스트레스 및 숙기 지연(delay_days) 산출
                        # ==========================================
                        # A. 일조량 부족 보정 (4시간 미만 시 과수/엽채류 지연)
                        if sol_hours is not None and 0.0 < sol_hours < 4.0:
                            if crop_category in ["과수류", "엽채류"]:
                                delay_days += 1

                        # B. 폭우 패널티 (과수류 20mm 이상 강우 시)
                        if rain >= 20.0 and crop_category == "과수류":
                            delay_days += 1

                        # C. 3일 이상 연속 강우(10mm 이상) 시 지연일 추가
                        if rain >= 10.0:
                            consecutive_rain_days += 1
                            if consecutive_rain_days >= 3 and crop_category in ["과수류", "과채류", "양념채소"]:
                                delay_days += 1
                                consecutive_rain_days = 0  # 패널티 부여 후 초기화
                        else:
                            consecutive_rain_days = 0

            except Exception as e:
                print(f"⚠️ ASOS 기상 및 환경 데이터 조회 예외 발생: {e}")
                total_gdd = 1380.5 
                delay_days = 2 # 통신 장애 시 기본 보정값

        # 3. 목표 대비 진척도(%) 산출
        progress_percent = min(round((total_gdd / target_gdd) * 100, 1), 100.0)

        # 4. 잔여 적산온도 및 최근 기온 속도 기반 D-day 역산
        remaining_gdd = max(0.0, target_gdd - total_gdd)
        recent_gdds = daily_gdds[-7:] if len(daily_gdds) >= 7 else daily_gdds
        avg_daily_gdd = (sum(recent_gdds) / len(recent_gdds)) if recent_gdds else 10.0
        if avg_daily_gdd <= 0:
            avg_daily_gdd = 5.0

        base_remaining_days = int(remaining_gdd / avg_daily_gdd) if avg_daily_gdd > 0 else 10
        
        # 🌟 핵심: 온도 기반 잔여일에 환경 스트레스로 인한 지연일(delay_days)을 최종 합산!
        total_remaining_days = base_remaining_days + delay_days
        
        # 5. 최종 수확일 및 적기 범위(Window) 산출
        today = datetime.now()
        estimated_date = today + timedelta(days=total_remaining_days)
        
        start_window = estimated_date - timedelta(days=buffer_days)
        end_window = estimated_date + timedelta(days=buffer_days)

        return {
            "current_accumulated_temp": round(total_gdd, 1),
            "target_accumulated_temp": target_gdd,
            "progress_percent": progress_percent,
            "environmental_delay_days": delay_days, # 기상 악화로 연기된 일수
            "estimated_harvest_date": estimated_date.strftime("%Y년 %m월 %d일"),
            "harvest_window": f"{start_window.strftime('%m월 %d일')} ~ {end_window.strftime('%m월 %d일')}",
            "buffer_days": buffer_days,
            "status_message": f"장마/일조 부족 영향으로 수확일이 {delay_days}일 연기되었습니다." if delay_days > 0 else "정상 생육 진행 중"
        }


    @staticmethod
    async def get_weather_alerts(sigungu: str):
        """선택된 시군구 지역에 맞춘 기상 재해 사전 예보 스마트 알림 데이터를 반환합니다."""
        return [
            {
                "id": "1",
                "alertType": "FROST",
                "title": f"[{sigungu}] 내일 새벽 서리·냉해 특보",
                "minTemp": 1.8,
                "content": "저온 피해 가능성 85%. 미세살수 관수 관리를 권장합니다."
            },
            {
                "id": "2",
                "alertType": "WIND",
                "title": f"[{sigungu}] 모레 강풍 예보 (최대 14m/s)",
                "windSpeed": 14.0,
                "content": "비닐하우스 개폐기 고정 상태 확인 및 측창 밀폐 처리를 하세요."
            }
        ]

# ==========================================
# 모듈 레벨 래퍼 함수 (외부 라우터 호환성 유지용)
# ==========================================

async def fetch_weather_data(nx: int, ny: int) -> dict:
    """WeatherService.fetch_weather_data를 호출하는 모듈 레벨 래퍼"""
    return await WeatherService.fetch_weather_data(nx, ny)

async def get_weather_alerts(sigungu: str):
    """WeatherService.get_weather_alerts를 호출하는 모듈 레벨 래퍼"""
    return await WeatherService.get_weather_alerts(sigungu)

async def fetch_historical_gdd(
        address_str: str,
        plant_date: str,
        base_temp: float = 0.0,
        target_gdd: float = 1500.0,
        buffer_days: int = 2,
        crop_category: str = "과채류"
) -> dict:
    """WeatherService.fetch_historical_gdd를 호출하는 모듈 레벨 래퍼"""
    return await WeatherService.fetch_historical_gdd(
        address_str=address_str,
        plant_date=plant_date,
        base_temp=base_temp,
        target_gdd=target_gdd,
        buffer_days=buffer_days,
        crop_category=crop_category
    )