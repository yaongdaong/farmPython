# auth_router.py
from app.database import get_db
from sqlalchemy.orm import Session
router = APIRouter(prefix="/api", tags=["Farm"])

@router.get("/auth/me")
async def get_current_user_info(db: Session = Depends(get_db))
    """
    JWT 토큰이나 세션으로 현재 로그인한 유저를 판별한 뒤,
    해당 유저에 매핑된 농장(Farm) 정보를 함께 반환합니다.
    """
    # 1. 유저가 소유하거나 관리하는 농장 정보 조회
    farm = db.query(Farm).filter(Farm.user_id == current_user.id).first()

    return {
        "success": True,
        "userId": current_user.id,
        "email": current_user.email,
        "name": current_user_name,
        "farmId": farm.id if farm else None,
        "farmName": farm.name if farm else "등록된 농장 없음"
    }