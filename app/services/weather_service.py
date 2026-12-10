# weather_service.py: 기상청 API 호출, 날씨 데이터 파싱, GDD(적산온도) 계산 및 기상 재해 예보 로직을 담당합니다.
import csv
import math
from pathlib import Path
from functools import lru_cache
import asyncio
import re
from datetime import datetime, timedelta, date
from typing import List, Dict, Any, Tuple
import httpx
from app.config import SERVICE_KEY, df_grid
from app.models import AsosDailyTemperature, AsosYearlySync
from app.schemas.crop import WeatherInfo
import time
from sqlalchemy.orm import Session
import time

# ==========================================
# 1. 전국 ASOS 관측소 목록 불러오기
# ==========================================

@lru_cache(maxsize=1)
def load_asos_stations():
    csv_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "asos_stations.csv"
    )

    stations = []

    with open(csv_path, "r", encoding="cp949") as file:
        reader = csv.DictReader(
            (line for line in file if line.strip())
        )

        for row in reader:
            stations.append({
                "id": str(row["지점"]).strip(),
                "name": row["지점명"].strip(),
                "lat": float(row["위도"]),
                "lon": float(row["경도"])
            })

    if not stations:
        raise ValueError("ASOS 관측소 목록이 비어 있습니다.")

    print(f"ASOS 관측소 {len(stations)}개 로드 완료")

    return stations


# ==========================================
# 2. 기상청 격자 좌표 → 위도, 경도 변환
# ==========================================

def convert_grid_to_latlon(x, y):
    RE = 6371.00877
    GRID = 5.0
    SLAT1 = 30.0
    SLAT2 = 60.0
    OLON = 126.0
    OLAT = 38.0
    XO = 43
    YO = 136

    DEGRAD = math.pi / 180.0

    re = RE / GRID
    slat1 = SLAT1 * DEGRAD
    slat2 = SLAT2 * DEGRAD
    olon = OLON * DEGRAD
    olat = OLAT * DEGRAD

    sn = math.log(
        math.cos(slat1) / math.cos(slat2)
    ) / math.log(
        math.tan(math.pi / 4 + slat2 / 2)
        / math.tan(math.pi / 4 + slat1 / 2)
    )

    sf = (
        math.tan(math.pi / 4 + slat1 / 2) ** sn
        * math.cos(slat1) / sn
    )

    ro = (
        re * sf
        / math.tan(math.pi / 4 + olat / 2) ** sn
    )

    xn = x - XO
    yn = ro - (y - YO)

    ra = math.sqrt(xn * xn + yn * yn)

    alat = 2 * math.atan(
        (re * sf / ra) ** (1 / sn)
    ) - math.pi / 2

    theta = math.atan2(xn, yn)

    if theta > math.pi:
        theta -= 2 * math.pi

    alon = theta / sn + olon

    return (
        alat / DEGRAD,
        alon / DEGRAD
    )


# ==========================================
# 3. 두 좌표 사이 거리 계산 (Haversine)
# ==========================================

def calculate_distance(lat1, lon1, lat2, lon2):
    radius = 6371.0

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return radius * 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )


# ==========================================
# 4. 농장과 가장 가까운 ASOS 관측소 찾기
# ==========================================

def get_nearest_asos_station(grid_x, grid_y):

    farm_lat, farm_lon = convert_grid_to_latlon(
        grid_x,
        grid_y
    )

    stations = load_asos_stations()


    print("농장 격자 좌표:", grid_x, grid_y)

    nearest_station = min(
        stations,
        key=lambda station: calculate_distance(
            farm_lat,
            farm_lon,
            station["lat"],
            station["lon"]
        )
    )

    distance = calculate_distance(
        farm_lat,
        farm_lon,
        nearest_station["lat"],
        nearest_station["lon"]
    )

    print(
        f"🌤️ 선택된 ASOS 관측소: "
        f"{nearest_station['name']} "
        f"(지점번호 {nearest_station['id']})"
    )

    print(f"🌤️ 농장과 관측소 거리: {distance:.1f}km")

    return nearest_station["id"]



def get_grid_coords(address_str: str) -> tuple[int, int, str]:
    """지역 문자열을 기상청 격자 X, Y 좌표로 변환합니다."""

    if not address_str or df_grid is None:
        raise ValueError("지역 주소가 없거나 기상청 격자 데이터가 로드되지 않았습니다.")

    tokens = address_str.split()

    sido = tokens[0] if len(tokens) > 0 else ""
    sigg = tokens[1] if len(tokens) > 1 else ""
    dong = tokens[2] if len(tokens) > 2 else ""

    # 1. 전체 주소(시도 + 시군구 + 읍면동) 검색
    matched = None

    if sido and sigg and dong:
        matched = df_grid[
            df_grid["1단계"].astype(str).str.contains(sido, na=False, regex=False) &
            df_grid["2단계"].astype(str).str.contains(sigg, na=False, regex=False) &
            df_grid["3단계"].astype(str).str.contains(dong, na=False, regex=False)
        ]

    # 2. 시도 + 시군구 검색
    if (matched is None or matched.empty) and sido and sigg:
        matched = df_grid[
            df_grid["1단계"].astype(str).str.contains(sido, na=False, regex=False) &
            df_grid["2단계"].astype(str).str.contains(sigg, na=False, regex=False)
        ]

    # 3. 시군구만 입력된 경우
    if (matched is None or matched.empty) and len(tokens) == 1:
        region = tokens[0]

        matched = df_grid[
            df_grid["2단계"].astype(str).str.contains(
                region, na=False, regex=False
            )
        ]

    # 4. 시도만 입력된 경우
    if (matched is None or matched.empty) and sido:
        matched = df_grid[
            df_grid["1단계"].astype(str).str.contains(
                sido, na=False, regex=False
            )
        ]

    if matched is None or matched.empty:
        raise ValueError(f"기상청 격자 좌표를 찾을 수 없습니다: {address_str}")


    # 여러 읍면동이 검색되면 가장 많이 사용되는 좌표 선택
    coordinate_counts = (
        matched.groupby(["격자 X", "격자 Y"])
        .size()
        .sort_values(ascending=False)
    )

    nx, ny = coordinate_counts.index[0]

    print("최종 격자 좌표:", nx, ny)

    region_name = sigg if sigg else sido

    return int(nx), int(ny), region_name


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
    async def fetch_daily_forecast_temps(nx: int, ny: int) -> dict:
        """
        기상청 단기예보를 날짜별로 정리한다.

        반환 예시:
        {
            "2026-11-30": {
                "avg_temp": 11.3,
                "min_temp": 5.0,
                "max_temp": 19.0,
                "pop": 0,
                "sky": "맑음",
                "pty": "없음"
            }
        }
        """

        base_date, base_time = get_vilage_datetime()

        url = (
            "http://apis.data.go.kr/1360000/"
            "VilageFcstInfoService_2.0/getVilageFcst"
        )

        params = {
            "serviceKey": SERVICE_KEY,
            "pageNo": "1",
            "numOfRows": "1000",
            "dataType": "JSON",
            "base_date": base_date,
            "base_time": base_time,
            "nx": str(nx),
            "ny": str(ny),
        }

        tomorrow = datetime.now().date() + timedelta(days=1)

        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            data = response.json()

            response_info = data.get("response", {})
            header = response_info.get("header", {})

            if header.get("resultCode") != "00":
                raise RuntimeError(
                    f"기상청 단기예보 오류: {header.get('resultMsg')}"
                )

            items = (
                response_info
                .get("body", {})
                .get("items", {})
                .get("item", [])
            )

            if isinstance(items, dict):
                items = [items]

            if not items:
                raise ValueError("기상청 예보 데이터가 없습니다.")

            # 날짜별 데이터 저장
            daily_data = {}

            for item in items:
                category = item.get("category")
                forecast_date = item.get("fcstDate")
                forecast_value = item.get("fcstValue")

                if not forecast_date or forecast_value is None:
                    continue

                forecast_day = datetime.strptime(
                    forecast_date, "%Y%m%d"
                ).date()

                # 오늘 예보 제외
                if forecast_day < tomorrow:
                    continue

                date_key = forecast_day.strftime("%Y-%m-%d")

                if date_key not in daily_data:
                    daily_data[date_key] = {
                        "TMP": [],
                        "TMN": [],
                        "TMX": [],
                        "POP": [],
                        "SKY": [],
                        "PTY": [],
                    }

                if category not in daily_data[date_key]:
                    continue

                daily_data[date_key][category].append(forecast_value)

            # 코드값을 한글 날씨로 변환
            sky_names = {
                "1": "맑음",
                "3": "구름많음",
                "4": "흐림",
            }

            pty_names = {
                "0": "없음",
                "1": "비",
                "2": "비/눈",
                "3": "눈",
                "4": "소나기",
                "5": "빗방울",
                "6": "빗방울눈날림",
                "7": "눈날림",
            }

            result = {}

            for date_key, values in sorted(daily_data.items()):

                # 시간별 기온
                temps = [
                    float(v) for v in values["TMP"]
                    if v not in (None, "")
                ]

                if not temps:
                    continue

                # 최저/최고기온
                tmn_values = [
                    float(v) for v in values["TMN"]
                    if v not in (None, "")
                ]

                tmx_values = [
                    float(v) for v in values["TMX"]
                    if v not in (None, "")
                ]

                # 강수확률: 해당 날짜 예보 중 가장 높은 값
                pop_values = [
                    float(v) for v in values["POP"]
                    if v not in (None, "")
                ]

                # 하늘 상태: 가장 자주 등장한 예보값
                sky_values = values["SKY"]

                sky = "정보없음"

                if sky_values:
                    sky_counts = {}

                    for value in sky_values:
                        sky_counts[value] = sky_counts.get(value, 0) + 1

                    sky_code = max(
                        sky_counts,
                        key=sky_counts.get
                    )

                    sky = sky_names.get(sky_code, "정보없음")

                # 강수 형태: 강수 코드가 하나라도 있으면
                # 가장 자주 등장한 강수 코드 사용
                pty_values = [
                    value for value in values["PTY"]
                    if value != "0"
                ]

                pty = "없음"

                if pty_values:
                    pty_counts = {}

                    for value in pty_values:
                        pty_counts[value] = pty_counts.get(value, 0) + 1

                    pty_code = max(
                        pty_counts,
                        key=pty_counts.get
                    )

                    pty = pty_names.get(pty_code, "정보없음")

                
                result[date_key] = {
                    "avg_temp": round(
                        sum(temps) / len(temps), 1
                    ),
                    "min_temp": (
                        min(tmn_values)
                        if tmn_values
                        else None
                    ),
                    "max_temp": (
                        max(tmx_values)
                        if tmx_values
                        else None
                    ),
                    "pop": (
                        max(pop_values)
                        if pop_values
                        else None
                    ),
                    "sky": sky,
                    "pty": pty,

                    # 하루에 수집된 시간별 기온 개수
                    "temp_sample_count": len(temps),

                    # 표본이 18개 미만이면 일평균 추정에 사용하지 않음
                    "is_complete": len(temps) >= 18,
                }

            # 모든 날짜의 데이터 처리 완료 후 실행
            if not result:
                raise ValueError(
                    "날짜별 미래 기온 예보를 계산할 수 없습니다."
                )

            print("날짜별 미래 예보:", result)

            return result

    @staticmethod
    async def fetch_asos_historical_avg_temps(
        db: Session,
        stn_id: int,
        years: int = 5
    ) -> dict:
        """
        최근 5년간 ASOS 일별 평균기온을 조회하여
        월-일별 평균기온을 계산한다.

        반환 예시:
        {
            "12-07": 5.2,
            "12-08": 4.8,
            "12-09": 3.9
        }
        """

        asos_url = (
            "http://apis.data.go.kr/1360000/"
            "AsosDalyInfoService/getWthrDataList"
        )

        current_year = datetime.now().year

        # 장기 ASOS 조회 전체 시간 측정 시작
        asos_total_start = time.perf_counter()

        # 월-일별 기온 데이터 저장
        monthly_daily_temps = {}

        async with httpx.AsyncClient(timeout=15.0) as client:

            # 최근 5년의 완료된 연도 데이터 조회
            for year in range(current_year - years, current_year):

                start_dt = f"{year}0101"
                end_dt = f"{year}1231"

                params = {
                    "serviceKey": SERVICE_KEY,
                    "pageNo": "1",
                    "numOfRows": "500",
                    "dataType": "JSON",
                    "dataCd": "ASOS",
                    "dateCd": "DAY",
                    "startDt": start_dt,
                    "endDt": end_dt,
                    "stnIds": str(stn_id),
                }

                year_start = time.perf_counter()

                print(
                    f"ASOS 장기 기온 조회: "
                    f"{year}년 / 관측소 {stn_id}"
                )

                response = await client.get(
                    asos_url,
                    params=params
                )

                response.raise_for_status()

                data = response.json()

                response_info = data.get("response", {})
                header = response_info.get("header", {})

                if header.get("resultCode") != "00":
                    raise RuntimeError(
                        f"ASOS 장기 기온 API 오류: "
                        f"{header.get('resultMsg')}"
                    )

                items = (
                    response_info
                    .get("body", {})
                    .get("items", {})
                    .get("item", [])
                )

                if isinstance(items, dict):
                    items = [items]

                for record in items:

                    avg_ta = record.get("avgTa")
                    observed_date = record.get("tm")

                    if not avg_ta or not observed_date:
                        continue

                    try:
                        temperature = float(avg_ta)
                    except (ValueError, TypeError):
                        continue

                    # YYYY-MM-DD에서 MM-DD 추출
                    month_day = observed_date[5:10]

                    monthly_daily_temps.setdefault(
                        month_day, []
                    ).append(temperature)

        print(
            f"[성능] ASOS {year}년 데이터 처리: "
            f"{time.perf_counter() - year_start:.2f}초 "
            f"(조회 건수: {len(items)}건)"
        )

        if not monthly_daily_temps:
            raise ValueError(
                "최근 5년간 ASOS 평균기온 데이터가 없습니다."
            )

        # 월-일별 최근 5년 평균기온 계산
        historical_avg_temps = {
            month_day: round(
                sum(temperatures) / len(temperatures), 1
            )
            for month_day, temperatures
            in monthly_daily_temps.items()
        }

        print(
            "ASOS 장기 평균기온 데이터 생성 완료:",
            len(historical_avg_temps),
            "일"
        )

        print(
            f"[성능] ASOS 장기 기온 전체 조회: "
            f"{time.perf_counter() - asos_total_start:.2f}초"
        )

        return historical_avg_temps

    @staticmethod
    async def fetch_historical_gdd(
        db: Session,
        address_str: str, 
        plant_date: str, 
        base_temp: float = 0.0, 
        target_gdd: float = 1500.0, 
        buffer_days: int = 2,
        crop_category: str = "과채류", # 작물 카테고리 (환경 패널티 적용 기준)
        grid_x: int = None,
        grid_y: int = None,
        
    ) -> dict:
        """
        ASOS 일별 기온, 강수량(sumRn), 일조시간(ss) 데이터를 함께 조회하여
        GDD 누적 및 날씨 스트레스에 따른 수확 지연일(delay_days)을 동적으로 반영합니다.
        """
        

        # plant_date가 문자열인지 날짜 객체인지 확인
        if isinstance(plant_date, str):
            start_date = datetime.strptime(
                plant_date[:10],
                "%Y-%m-%d"
            ).date()
        else:
            start_date = plant_date.date() if isinstance(
                plant_date, datetime
            ) else plant_date

        today = datetime.now().date()
        yesterday = today - timedelta(days=1)

        start_dt = start_date.strftime("%Y%m%d")
        end_dt = yesterday.strftime("%Y%m%d")

        # 재배 시작일이 미래라면 과거 기상 데이터 조회하지 않음
        if start_date > today:
            print("아직 재배 시작 전입니다.")
            print("GDD 계산 시작 예정일:", start_date)

            return {
                "current_accumulated_temp": 0.0,
                "target_accumulated_temp": target_gdd,
                "progress_percent": 0.0,
                "environmental_delay_days": 0,
                "estimated_harvest_date": "재배 시작 전",
                "harvest_window": "재배 시작일 이후 예측 가능",
                "buffer_days": buffer_days,
                "status_message": (
                    f"재배 시작 예정일은 {start_date.strftime('%Y-%m-%d')}입니다. "
                    "재배 시작 후 기상 데이터를 수집하여 수확일을 예측합니다."
                ),
                "projected_accumulated_temp": 0.0,
                "forecast_used_days": 0,
            }

        print("농장 주소:", address_str)
        print("전달받은 grid_x:", grid_x)
        print("전달받은 grid_y:", grid_y)

        if grid_x is not None and grid_y is not None:
            stn_id = get_nearest_asos_station(grid_x, grid_y)
        else:
            raise ValueError(
                "농장 위치 좌표가 없어 ASOS 관측소를 선택할 수 없습니다."
            )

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

        print("ASOS 조회 시작일:", start_dt)
        print("ASOS 조회 종료일:", end_dt)
        print("ASOS 관측소 번호:", stn_id)
        print("ASOS 요청 파라미터:", {
            key: value for key, value in params.items()
            if key != "serviceKey"
        })

        total_gdd = 0.0
        daily_gdds = []
        historical_estimated_date = None
        historical_delay_days = None
        delay_days = 0
        consecutive_rain_days = 0

        
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(asos_url, params=params)

                # HTTP 오류 확인
                response.raise_for_status()

                data = response.json()

                response_info = data.get("response", {})
                header = response_info.get("header", {})
                body = response_info.get("body", {})

                if header.get("resultCode") != "00":
                    raise ValueError(
                        f"기상청 API 오류: {header.get('resultMsg')}"
                    )

                # 응답 데이터 추출
                items = body.get("items", {}).get("item", [])
                
                if isinstance(items, dict):
                    items = [items]

                if not items:
                    raise ValueError("ASOS 관측 데이터가 없습니다.")

                # 숫자 변환 함수
                def safe_float(value):
                    try:
                        if value is None or str(value).strip() in ("", "-"):
                            return None
                        return float(value)
                    except (ValueError, TypeError):
                        return None

                # ASOS 데이터를 날짜순으로 정렬
                items = sorted(items, key=lambda x: x.get("tm", ""))

                # 실제 적산온도 및 환경 스트레스 계산
                for record in items:
                    avg_ta = safe_float(record.get("avgTa"))
                    sum_rn = safe_float(record.get("sumRn"))
                    ss_hours = safe_float(record.get("ss"))

                    # 1. 적산온도 계산
                    if avg_ta is not None:
                        effective_temp = max(0.0, avg_ta - base_temp)
                        total_gdd += effective_temp

                        daily_gdds.append({
                            "date": record.get("tm"),
                            "gdd": effective_temp,
                            "accumulated_gdd": total_gdd
                        })
                      
                    rain = sum_rn if sum_rn is not None else 0.0

                    # 2. 일조량 부족 패널티
                    if (
                        ss_hours is not None
                        and 0.0 < ss_hours < 4.0
                        and crop_category in ["과수류", "엽채류"]
                    ):
                        delay_days += 1

                    # 3. 폭우 패널티
                    if rain >= 20.0 and crop_category == "과수류":
                        delay_days += 1

                    # 4. 연속 강우 패널티
                    if rain >= 10.0:
                        consecutive_rain_days += 1

                        if (
                            consecutive_rain_days >= 3
                            and crop_category in [
                                "과수류", "과채류", "양념채소"
                            ]
                        ):
                            delay_days += 1
                            consecutive_rain_days = 0
                    else:
                        consecutive_rain_days = 0

                    # 목표 GDD 최초 도달일과 해당 날짜까지의 환경 지연 기록
                    if (
                        historical_estimated_date is None
                        and total_gdd >= target_gdd
                    ):
                        historical_estimated_date = datetime.strptime(
                            record.get("tm"),
                            "%Y-%m-%d"
                        )

                        historical_delay_days = delay_days

            except Exception as e:
                raise RuntimeError(
                    f"적산온도 계산을 위한 기상 데이터 조회 실패: {e}"
                ) from e


        
        # ==========================================
        # 3. 과거 실제 GDD 진척도 계산
        # ==========================================

        # 과거 실제 기상 데이터에서 이미 목표 GDD에 도달한 경우
        if historical_estimated_date is not None:

            progress_percent = 100.0

            estimated_date = historical_estimated_date

            start_window = estimated_date - timedelta(
                days=buffer_days
            )

            end_window = estimated_date + timedelta(
                days=buffer_days
            )

            estimated_harvest_date = estimated_date.strftime(
                "%Y년 %m월 %d일"
            )

            harvest_window = (
                f"{start_window.strftime('%m월 %d일')} ~ "
                f"{end_window.strftime('%m월 %d일')}"
            )

            status_message = (
                "실제 관측 기상 데이터 기준 목표 GDD 도달"
            )

            print("실제 목표 GDD 도달일:", estimated_harvest_date)

            return {
                "current_accumulated_temp": round(total_gdd, 1),
                "target_accumulated_temp": target_gdd,
                "progress_percent": progress_percent,
                "environmental_delay_days": (
                    historical_delay_days
                    if historical_delay_days is not None
                    else delay_days
                ),
                "estimated_harvest_date": estimated_harvest_date,
                "harvest_window": harvest_window,
                "buffer_days": buffer_days,
                "status_message": status_message,
                "projected_accumulated_temp": round(total_gdd, 1),
                "forecast_used_days": 0,
            }
        
        if target_gdd <= 0:
            raise ValueError("target_gdd는 0보다 커야 합니다.")

        progress_percent = min(
            round((total_gdd / target_gdd) * 100, 1),
            100.0
        )

        remaining_gdd = max(0.0, target_gdd - total_gdd)

        # ==========================================
        # 4. 미래 기상청 예보 조회
        # ===================================
        
        forecast_start = time.perf_counter()

        forecast_data = await WeatherService.fetch_daily_forecast_temps(
            grid_x,
            grid_y
        )

        print(
            f"[성능] 미래 기상 예보 조회: "
            f"{time.perf_counter() - forecast_start:.2f}초"
        )

        projected_gdd = total_gdd
        estimated_date = None
        forecast_used_days = 0
        last_forecast_date = None

        # ==========================================
        # 5. 날짜별 미래 GDD 누적
        # ==========================================

        for forecast_date, weather in sorted(forecast_data.items()):

            # 불완전한 날짜별 예보는 계산에서 제외
            if not weather.get("is_complete", False):
                print(
                    f"예보 제외: {forecast_date} "
                    f"(기온 표본 부족)"
                )
                continue

            avg_temp = weather.get("avg_temp")

            if avg_temp is None:
                continue

            # 작물 기준온도보다 높은 부분만 GDD로 계산
            daily_gdd = max(
                0.0,
                float(avg_temp) - base_temp
            )

            projected_gdd += daily_gdd
            forecast_used_days += 1
            last_forecast_date = datetime.strptime(
                forecast_date,
                "%Y-%m-%d"
            ).date()

            print(
                f"미래 GDD: {forecast_date} "
                f"평균기온={avg_temp}℃ "
                f"일일GDD={daily_gdd:.1f} "
                f"누적GDD={projected_gdd:.1f}"
            )

            # 목표 GDD 도달 여부 확인
            if projected_gdd >= target_gdd:
                estimated_date = datetime.strptime(
                    forecast_date,
                    "%Y-%m-%d"
                )
                break

        # ==========================================
        # 6. 장기 GDD 예측
        # ==========================================

        prediction_type = "단기예보"

        if estimated_date is None:

            print("단기예보 이후 장기 기온 통계 분석 시작")

            # 단기예보 마지막 날짜 다음 날부터 예측
            base_date = (
                last_forecast_date
                if last_forecast_date is not None
                else datetime.now().date()
            )

            next_date = base_date + timedelta(days=1)

            # 최근 5년간 ASOS 같은 날짜의 평균기온 조회

            historical_start = time.perf_counter()

            historical_avg_temps = (
                await WeatherService.fetch_asos_historical_avg_temps(
                    db=db,
                    stn_id=stn_id,
                    years=5
                )
            )

            print(
                f"[성능] 장기 기온 통계 함수 호출: "
                f"{time.perf_counter() - historical_start:.2f}초"
            )
            
            long_term_used_days = 0

            for day in range(365):

                target_date = next_date + timedelta(days=day)

                month_day = target_date.strftime("%m-%d")

                avg_temp = historical_avg_temps.get(month_day)

                if avg_temp is None:
                    continue

                daily_gdd = max(
                    0.0,
                    float(avg_temp) - base_temp
                )

                projected_gdd += daily_gdd
                long_term_used_days += 1

                print(
                    f"장기 통계 GDD: {target_date}"
                    f"평균기온={avg_temp}"
                    f"일일GDD={daily_gdd:.1f}"
                    f"누적GDD={projected_gdd:.1f}"
                )

                if projected_gdd >= target_gdd:
                    estimated_date = datetime.combine(
                        target_date,
                        datetime.min.time()
                    )

                    prediction_type = "과거 5년 평균기온 통계 기반"

                    break

                print(
                    "장기 통계 사용 일수",
                    long_term_used_days
                )

        # ==========================================
        # 7. 수확 예정일 및 수확 가능 범위
        # ==========================================
        if estimated_date is not None:

            start_window = estimated_date - timedelta(
                days=buffer_days
            )

            end_window = estimated_date + timedelta(
                days=buffer_days
            )

            estimated_harvest_date = estimated_date.strftime(
                "%Y년 %m월 %d일"
            )

            harvest_window = ()

            start_window = estimated_date - timedelta(
                days=buffer_days
            )

            end_window = estimated_date + timedelta(
                days=buffer_days
            )

            estimated_harvest_date = estimated_date.strftime(
                "%Y년 %m월 %d일"
            )

            harvest_window = (
                f"{start_window.strftime('%m월 %d일')} ~ "
                f"{end_window.strftime('%m월 %d일')}"
            )

            status_message = (
                "기상청 단기예보 기반 목표 GDD 도달 예상"
            )

        else:
            # 단기예보 기간 안에 목표 GDD에 도달하지 못한 경우
            estimated_harvest_date = (
                "단기예보 범위 내 수확일 예측 불가"
            )

            harvest_window = (
                "기후 평년 자료 연동 후 예측 가능"
            )

            status_message = (
                "현재 단기예보 기간 안에는 목표 GDD에 "
                "도달하지 않습니다. 장기 기후자료 분석이 필요합니다."
            )

        print("과거 누적 GDD:", round(total_gdd, 1))
        print("미래 예측 누적 GDD:", round(projected_gdd, 1))
        print("목표 GDD:", target_gdd)
        print("미래 예보 사용 일수:", forecast_used_days)
        print("수확 예상일:", estimated_harvest_date)

        return {
            "current_accumulated_temp": round(total_gdd, 1),
            "target_accumulated_temp": target_gdd,
            "progress_percent": progress_percent,
            "environmental_delay_days": delay_days,
            "estimated_harvest_date": estimated_harvest_date,
            "harvest_window": harvest_window,
            "buffer_days": buffer_days,
            "status_message": status_message,
            "projected_accumulated_temp": round(projected_gdd, 1),
            "forecast_used_days": forecast_used_days,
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
        db: Session,
        address_str: str,
        plant_date: str,
        base_temp: float = 0.0,
        target_gdd: float = 1500.0,
        buffer_days: int = 2,
        crop_category: str = "과채류",
        grid_x: int = None,
        grid_y: int = None,
) -> dict:
    """WeatherService.fetch_historical_gdd를 호출하는 모듈 레벨 래퍼"""
    return await WeatherService.fetch_historical_gdd(
        db=db,
        address_str=address_str,
        plant_date=plant_date,
        base_temp=base_temp,
        target_gdd=target_gdd,
        buffer_days=buffer_days,
        crop_category=crop_category,
        grid_x=grid_x,
        grid_y=grid_y
    )