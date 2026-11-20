# auth_router.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User, Farm
router = APIRouter(prefix="/api", tags=["Auth"])

@router.get("/auth/me")
async def get_user_info(db: Session = Depends(get_db)):
    """
    로그인 기능 구현 전 테스트 사용자를 반환합니다.
    테스트 사용자에게 연결된 농장 정보도 함께 반환합니다.
    """
    # 1. 테스트 사용자 조회
    user = db.query(User).filter(
        User.email == "test-user@local.dev"
    ).first()

    if not user:
        raise HTTPException(
            status_code=404,
            detail="테스트 사용자를 찾을 수 없습니다."
        )
    
    # 2. 테스트 사용자의 농장 조회
    farm = db.query(Farm).filter(Farm.userId == user.id).first()

    return {
        "success": True,
        "userId": user.id,
        "email": user.email,
        "name": user.name,
        "farmId": farm.id if farm else None,
        "farmName": farm.name if farm else "등록된 농장 없음"
    }