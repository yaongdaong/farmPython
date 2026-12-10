# auth_router.py
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User, Farm
from app.utils.auth import get_current_user

router = APIRouter(prefix="/api", tags=["Auth"])

@router.get("/auth/me")
async def get_user_info(
    request: Request,
    db: Session = Depends(get_db)
):
    """
    실제 로그인한 사용자의 정보와 연결된 농장 정보를 반환합니다.
    """

    # 1. 로그인 사용자 ID 확인
    user_id = request.headers.get("X-User-Id")

    # 2. 공통 함수로 실제 사용자 조회
    user = get_current_user(db, user_id)

    # 3. 해당 사용자의 농장 조회
    farm = db.query(Farm).filter(
        Farm.userId == user.id
    ).first()

    # 4. 사용자 정보 반환
    return {
        "success": True,
        "userId": user.id,
        "email": user.email,
        "name": user.name,
        "farmId": farm.id if farm else None,
        "farmName": farm.name if farm else "등록된 농장 없음"
    }
