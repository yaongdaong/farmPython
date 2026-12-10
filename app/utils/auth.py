# app/utils/auth.py

from fastapi import  HTTPException
from sqlalchemy.orm import Session
from app.models import User

def get_current_user(db: Session, user_id: str):
    """로그인한 실제 사용자 조회"""

    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="로그인이 필요합니다."
        )

    user = db.query(User).filter(
        User.id == user_id
    ).first()

    if not user:
        raise HTTPException(
            status_code=404,
            detail="사용자를 찾을 수 없습니다."
        )

    return user