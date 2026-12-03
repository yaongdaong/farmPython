
import asyncio

from app.services.weather_service import (
    WeatherService,
    get_grid_coords,
)


async def main():

    # 전주 농장 기상청 격자 좌표
    nx, ny, region = get_grid_coords(
        "전북특별자치도 전주시"
    )

    print("지역:", region)
    print("격자 좌표:", nx, ny)
    print("전체 주소:", get_grid_coords("전북특별자치도 전주시"))
    print("시군구:", get_grid_coords("전주시"))
    # 날짜별 미래 기온 조회
    forecast = await WeatherService.fetch_daily_forecast_temps(
        nx,
        ny
    )

    
    print("\n===== 날짜별 미래 예보 =====")

    for date, weather in forecast.items():
        print(f"\n날짜: {date}")
        print(f"평균기온: {weather['avg_temp']}℃")
        print(f"최저기온: {weather['min_temp']}℃")
        print(f"최고기온: {weather['max_temp']}℃")
        print(f"강수확률: {weather['pop']}%")
        print(f"하늘상태: {weather['sky']}")
        print(f"강수형태: {weather['pty']}")
        print(f"기온 표본 개수: {weather['temp_sample_count']}")
        print(f"일평균 사용 가능: {weather['is_complete']}")

if __name__ == "__main__":
    asyncio.run(main())
