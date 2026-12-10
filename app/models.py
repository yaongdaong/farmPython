from datetime import datetime
from app.database import Base
from sqlalchemy import Column, Date, DateTime, Float, ForeignKey, Integer, String, Text, Boolean, UniqueConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import ARRAY
import uuid


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    email = Column(String, unique=True, index=True, nullable=True)
    name = Column(String, nullable=True)
    password = Column(String, nullable=True)
    social_id = Column(String, unique=True, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # 1:N 관계: 한 명의 유저는 여러 농장을 가질 수 있음
    farms = relationship("Farm", back_populates="owner", cascade="all, delete-orphan")

class Farm(Base):
    __tablename__ = "farm"

    id = Column(Integer, primary_key=True, index=True)
    name = Column("name", String, nullable=False)
    address = Column("address", String, nullable=False)
    selectedSido = Column("selectedSido", String, nullable=True)
    selectedSigungu = Column("selectedSigungu", String, nullable=True)
    actualArea = Column("actualArea", Float, nullable=False)
    totalArea = Column("totalArea", Float, nullable=False)
    gridX = Column("gridX", Integer, nullable=False)
    gridY = Column("gridY", Integer, nullable=False)
    statusType = Column("statusType", String, default="PLANNED")
    growthStatus = Column("growthStatus", String, default="영농생장기")
    facilityType = Column("facilityType", String, nullable=True)
    createdAt = Column("createdAt", DateTime(timezone=True), default=datetime.utcnow)
    updatedAt = Column("updatedAt", DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow)

    userId = Column(String, ForeignKey("users.id"),nullable=False)
    owner = relationship("User", back_populates="farms")
    crops = relationship("Crop", back_populates="farm", cascade="all, delete-orphan")
    farmLogs = relationship("FarmLog", back_populates="farm", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="farm", cascade="all, delete-orphan")
    harvests = relationship("Harvest", back_populates="farm", cascade="all, delete-orphan")


class Crop(Base):
    __tablename__ = "crop"

    id = Column(Integer, primary_key=True, index=True)
    farmId = Column("farmId", Integer, ForeignKey("farm.id"), nullable=False)
    name = Column("name", String, nullable=False)
    variety = Column("variety", String, nullable=True)
    status = Column("status", String, default="ACTIVE", nullable=False)
    
    # 프론트엔드 UI용 필드 추가
    area = Column("area", Integer, nullable=True)
    stage = Column("stage", String, nullable=True)
    facilityType = Column("facilityType", String, nullable=True)
    currentGdd = Column("currentGdd", Integer, nullable=True)

    # 재배 방식
    cultivationMethod = Column(
        "cultivationMethod",
        String,
        default="DIRECT_SEEDING",
        nullable=False
    )

    # Gdd 및 예측 필드 
    baseTemp = Column("baseTemp", Float, default=10.0, nullable=False)
    upperTemp = Column("upperTemp", Float, default=30.0, nullable=False)
    targetGdd = Column("targetGdd", Float, default=1500.0, nullable=False)
    accumulatedTemp = Column("accumulatedTemp", Float, default=0.0, nullable=False)
    expectedYield = Column("expectedYield", Float, nullable=True)
    plantDate = Column("plantDate", DateTime(timezone=True), nullable=True)
    transplantDate = Column("transplantDate", DateTime(timezone=True), nullable=True)
    bloomDate = Column("bloomDate", DateTime(timezone=True), nullable=True)
    harvestDate = Column("harvestDate", DateTime(timezone=True), nullable=True)
    createdAt = Column("createdAt", DateTime(timezone=True), default=datetime.utcnow)

    farm = relationship("Farm", back_populates="crops")
    stages = relationship("CropStageGdd", back_populates="crop", cascade="all, delete-orphan")
    logs = relationship("UserCropLog", back_populates="crop", cascade="all, delete-orphan")
    farmLogs = relationship("FarmLog", back_populates="crop", cascade="all, delete-orphan")


class CropStageGdd(Base):
    __tablename__ = "crop_stage_gdds"

    id = Column(Integer, primary_key=True, index=True)
    cropId = Column("cropId", Integer, ForeignKey("crop.id"), nullable=False)
    stageName = Column("stageName", String, nullable=False)
    targetGdd = Column("targetGdd", Float, nullable=False)

    crop = relationship("Crop", back_populates="stages")


class UserCropLog(Base):
    __tablename__ = "user_crop_logs"

    id = Column(Integer, primary_key=True, index=True)
    userId = Column("userId", String, ForeignKey("users.id"), nullable=False)
    cropId = Column("cropId", Integer, ForeignKey("crop.id"), nullable=False)
    lastEventType = Column("lastEventType", String, default="PLANTED")
    lastEventDate = Column("lastEventDate", Date, nullable=False)
    accumulatedGddSinceEvent = Column("accumulatedGddSinceEvent", Float, default=0.0)
    estimatedHarvestDate = Column("estimatedHarvestDate", Date, nullable=True)
    updatedAt = Column("updatedAt", DateTime(timezone=True), default=datetime.utcnow)

    crop = relationship("Crop", back_populates="logs")
    user = relationship("User")


class FarmLog(Base):
    __tablename__ = "farmLog"

    id = Column(Integer, primary_key=True, index=True)
    farmId = Column("farmId", Integer, ForeignKey("farm.id"), nullable=True)
    cropId = Column("cropId", Integer, ForeignKey("crop.id"), nullable=True)
    date = Column("date", DateTime(timezone=True), nullable=False)
    growthStage = Column("growthStage", String, nullable=False)
    workType = Column("workType", String, nullable=False)
    selectedTasks = Column("selectedTasks", ARRAY(String), nullable=True)  # 추가 완료
    avgTemp = Column("avgTemp", Float, nullable=True)
    memo = Column("memo", Text, nullable=True)
    createdAt = Column("createdAt", DateTime(timezone=True), default=datetime.utcnow)

    farm = relationship("Farm", back_populates="farmLogs")
    crop = relationship("Crop", back_populates="farmLogs")
    accountItems = relationship("AccountItem", back_populates="farmLog", cascade="all, delete-orphan")


class AccountItem(Base):
    __tablename__ = "account_items"

    id = Column(String, primary_key=True, default=lambda: str(datetime.utcnow().timestamp()))
    calcType = Column("calcType", String, nullable=False)
    category = Column("category", String, nullable=False)
    item = Column("item", String, nullable=False)
    quantity = Column("quantity", String, nullable=False)
    amount = Column("amount", Integer, nullable=False)
    farmLogId = Column("farmLogId", Integer, ForeignKey("farmLog.id", ondelete="CASCADE"), nullable=False)

    farmLog = relationship("FarmLog", back_populates="accountItems")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    farmId = Column("farmId", Integer, ForeignKey("farm.id"), nullable=False)
    predictedHarvestDate = Column("predictedHarvestDate", Date, nullable=True)
    predictedYield = Column("predictedYield", Float, nullable=True)
    predictedGdd = Column("predictedGdd", Float, nullable=True)
    predictionDate = Column("predictionDate", DateTime(timezone=True), default=datetime.utcnow)

    farm = relationship("Farm", back_populates="predictions")


class Harvest(Base):
    __tablename__ = "harvests"

    id = Column(Integer, primary_key=True, index=True)
    farmId = Column("farmId", Integer, ForeignKey("farm.id"), nullable=False)
    actualHarvestDate = Column("actualHarvestDate", Date, nullable=False)
    actualYield = Column("actualYield", Float, nullable=False)
    memo = Column("memo", Text, nullable=True)
    createdAt = Column("createdAt", DateTime(timezone=True), default=datetime.utcnow)

    farm = relationship("Farm", back_populates="harvests")


class HarvestReservationModel(Base):
    __tablename__ = "harvest_reservations"

    id = Column(String, primary_key=True, default=lambda: str(datetime.utcnow().timestamp()))
    farmId = Column(String, nullable=False, default="default-farm-id")
    cropName = Column(String, nullable=False)
    harvestDate = Column(DateTime, nullable=False)
    expectedKg = Column(Float, nullable=False)
    expectedRevenue = Column(Float, nullable=False)
    popupLinked = Column(Boolean, default=True)
    smsSent = Column(Boolean, default=True)
    createdAt = Column(DateTime, default=datetime.utcnow)


class NotificationSubscriptionModel(Base):
    __tablename__ = "notification_subscriptions"

    id = Column(String, primary_key=True, default=lambda: str(datetime.utcnow().timestamp()))
    phoneNumber = Column(String, nullable=False)
    sigungu = Column(String, nullable=False)
    isSubscribed = Column(Boolean, default=True)
    createdAt = Column(DateTime, default=datetime.utcnow)


class PestDiagnosisLogModel(Base):
    __tablename__ = "pest_diagnosis_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    disease_name = Column(String(100), nullable=False)
    probability = Column(Float, nullable=False)
    prescription = Column(Text, nullable=True)
    image_path = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class AsosDailyTemperature(Base):
    """ASOS 관측소별 일별 평균기온 원본 데이터"""

    __tablename__ = "asos_daily_temperatures"

    __table_args__ = (
        UniqueConstraint(
            "stn_id",
            "observed_date",
            name="uq_asos_station_date"
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    stn_id = Column(String(10), nullable=False, index=True)
    observed_date = Column(Date, nullable=False, index=True)
    avg_temp = Column(Float, nullable=False)

class AsosYearlySync(Base):
    __tablename__ = "asos_yearly_sync"

    __table_args__ = (
        UniqueConstraint(
            "stn_id",
            "year",
            name="uq_asos_station_year"
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    stn_id = Column(String(10), nullable=False, index=True)
    year = Column(Integer, nullable=False)
    last_synced_at = Column(
        DateTime,
        default=datetime.utcnow,
        nullable=False
    )