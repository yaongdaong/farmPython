# config.py: 환경 변수(env)나 애플리케이션 전역 설정 값을 관리하는 파일입니다.

import os
from pathlib import Path
from dotenv import load_dotenv
from urllib.parse import unquote
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "app" / "data" / "weather_history.csv"
MODEL_PATH = BASE_DIR / "app" / "models" / "weather_lstm.pt"
SCALER_SAVE_PATH = BASE_DIR / "app" / "models" / "weather_scaler.joblib"
CSV_PATH = BASE_DIR / "app" / "data" / "kma_coords.csv"

load_dotenv(BASE_DIR / ".env")

RAW_KEY = os.getenv("PUBLIC_SERVICE_KEY", "")
SERVICE_KEY = unquote(RAW_KEY)

# 기상청 격자 좌표 CSV 로드
try:
    df_grid = pd.read_csv(CSV_PATH, encoding="euc-kr")
except UnicodeDecodeError:
    try:
        df_grid = pd.read_csv(CSV_PATH, encoding="cp949")
    except Exception:
        df_grid = None
except Exception:
    df_grid = None

# 작물 마스터 데이터
# config.py: 확장된 작물 마스터 데이터 (기준온도, 목표적산온도, 평당 수확량 등)
CROP_TEMP_MASTER = {
    # --- 서늘채소 / 양념류 ---
    "한지형 마늘": {"category": "양념채소", "base_temp": 0.0, "target_temp": 1500.0, "yield_per_pyeong": 11.5, "accuracy": "90~95%", "buffer_days": 3},
    "난지형 마늘": {"category": "양념채소", "base_temp": 2.0, "target_temp": 1400.0, "yield_per_pyeong": 13.0, "accuracy": "90~95%", "buffer_days": 3},
    "양파": {"category": "양념채소", "base_temp": 5.0, "target_temp": 1150.0, "yield_per_pyeong": 25.0, "accuracy": "90~95%", "buffer_days": 3},
    "대파": {"category": "양념채소", "base_temp": 6.0, "target_temp": 1200.0, "yield_per_pyeong": 20.0, "accuracy": "85~90%", "buffer_days": 4},
    
    # --- 뿌리채소 / 서류 ---
    "감자 (봄작기)": {"category": "뿌리채소", "base_temp": 4.0, "target_temp": 950.0, "yield_per_pyeong": 22.0, "accuracy": "85~90%", "buffer_days": 3},
    "고구마": {"category": "뿌리채소", "base_temp": 12.0, "target_temp": 1300.0, "yield_per_pyeong": 18.0, "accuracy": "85~90%", "buffer_days": 4},
    "무 (가을작기)": {"category": "뿌리채소", "base_temp": 5.0, "target_temp": 700.0, "yield_per_pyeong": 30.0, "accuracy": "90~95%", "buffer_days": 2},

    # --- 엽채류 ---
    "배추 (김장용)": {"category": "엽채류", "base_temp": 5.0, "target_temp": 750.0, "yield_per_pyeong": 35.0, "accuracy": "85~90%", "buffer_days": 3},
    "상추": {"category": "엽채류", "base_temp": 4.0, "target_temp": 500.0, "yield_per_pyeong": 6.0, "accuracy": "80~85%", "buffer_days": 2},
    "시금치": {"category": "엽채류", "base_temp": 3.0, "target_temp": 600.0, "yield_per_pyeong": 8.0, "accuracy": "80~85%", "buffer_days": 2},

    # --- 과채류 ---
    "토마토": {"category": "과채류", "base_temp": 10.0, "target_temp": 1100.0, "yield_per_pyeong": 30.0, "accuracy": "90~95%", "buffer_days": 2},
    "딸기": {"category": "과채류", "base_temp": 5.0, "target_temp": 900.0, "yield_per_pyeong": 8.0, "accuracy": "90~95%", "buffer_days": 2},
    "고추 (풋고추/홍고추)": {"category": "과채류", "base_temp": 13.0, "target_temp": 1300.0, "yield_per_pyeong": 4.5, "accuracy": "90~95%", "buffer_days": 3},
    "수박": {"category": "과채류", "base_temp": 12.0, "target_temp": 1000.0, "yield_per_pyeong": 15.0, "accuracy": "90~95%", "buffer_days": 2},
    "오이": {"category": "과채류", "base_temp": 11.0, "target_temp": 850.0, "yield_per_pyeong": 25.0, "accuracy": "90~95%", "buffer_days": 2},
    "호박 (애호박/단호박)": {"category": "과채류", "base_temp": 10.0, "target_temp": 950.0, "yield_per_pyeong": 16.0, "accuracy": "85~90%", "buffer_days": 2},

    # --- 과수류 ---
    "사과 (후지 등)": {"category": "과수류", "base_temp": 7.0, "target_temp": 1400.0, "yield_per_pyeong": 10.0, "accuracy": "85~90%", "buffer_days": 5},
    "배 (원황/신고)": {"category": "과수류", "base_temp": 7.5, "target_temp": 1350.0, "yield_per_pyeong": 11.0, "accuracy": "85~90%", "buffer_days": 5},
    "포도 (캠벨/샤인머스캣)": {"category": "과수류", "base_temp": 10.0, "target_temp": 1200.0, "yield_per_pyeong": 7.0, "accuracy": "85~90%", "buffer_days": 4},
    "복숭아": {"category": "과수류", "base_temp": 8.0, "target_temp": 1150.0, "yield_per_pyeong": 8.5, "accuracy": "85~90%", "buffer_days": 3},
    "감 (단감/홍시)": {"category": "과수류", "base_temp": 9.0, "target_temp": 1300.0, "yield_per_pyeong": 12.0, "accuracy": "85~90%", "buffer_days": 4},

    # --- 식량작물 ---
    "쌀 (벼)": {"category": "식량작물", "base_temp": 10.0, "target_temp": 1250.0, "yield_per_pyeong": 22.0, "accuracy": "90~95%", "buffer_days": 3},
    "콩 (대두)": {"category": "식량작물", "base_temp": 10.0, "target_temp": 1100.0, "yield_per_pyeong": 5.0, "accuracy": "85~90%", "buffer_days": 3},
    "옥수수": {"category": "식량작물", "base_temp": 10.0, "target_temp": 1000.0, "yield_per_pyeong": 10.0, "accuracy": "85~90%", "buffer_days": 2},

    # --- 기본 Fallback ---
    "default": {"category": "기타", "base_temp": 5.0, "target_temp": 1000.0, "yield_per_pyeong": 10.0, "accuracy": "80%", "buffer_days": 3},
}

FERTILIZER_MASTER_100_PYEONG = {
    "토마토": [
        {"stage": "밑거름 (식재 14일 전)", "days_offset": -14, "item_name": "퇴비/복합비료", "base_kg": 150.0},
        {"stage": "1차 추비 (식재 30일 후)", "days_offset": 30, "item_name": "요소 비료", "base_kg": 5.0},
        {"stage": "2차 추비 (식재 60일 후)", "days_offset": 60, "item_name": "NK 비료", "base_kg": 6.0},
    ],
    "고추": [
        {"stage": "밑거름 (식재 14일 전)", "days_offset": -14, "item_name": "퇴비/석회", "base_kg": 200.0},
        {"stage": "1차 추비 (식재 25일 후)", "days_offset": 25, "item_name": "고추 전용 추비", "base_kg": 4.0},
        {"stage": "2차 추비 (식재 50일 후)", "days_offset": 50, "item_name": "NK 비료", "base_kg": 5.0},
    ],
    "default": [
        {"stage": "밑거름", "days_offset": -14, "item_name": "일반 복합비료", "base_kg": 100.0},
        {"stage": "1차 추비", "days_offset": 30, "item_name": "요소 비료", "base_kg": 4.0},
    ],
}