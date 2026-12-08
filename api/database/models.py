
from sqlalchemy import (
    Column,
    Integer,
    String,
    Date,
    Numeric,
    UniqueConstraint,
    Index
)

from api.database.connection import Base


from sqlalchemy import Column, Integer, String, Date, Numeric
from sqlalchemy import UniqueConstraint, Index
from api.database.connection import Base


class MarketPrice(Base):
    __tablename__ = "market_prices"

    id = Column(Integer, primary_key=True, index=True)

    date = Column(Date, nullable=False)

    ticker = Column(String(20), nullable=False)

    close_price = Column(Numeric(18, 6), nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "date",
            "ticker",
            name="uq_market_price_date_ticker"
        ),
        Index("idx_market_price_date", "date"),
        Index("idx_market_price_ticker", "ticker"),
    )

    def __repr__(self):
        return (
            f"<MarketPrice("
            f"date={self.date}, "
            f"ticker={self.ticker}, "
            f"close_price={self.close_price})>"
        )

class Asset(Base):
    __tablename__ = "assets"

    id = Column(Integer, primary_key=True, index=True)

    ticker = Column(String(20), unique=True, nullable=False)

    asset_name = Column(String(100), nullable=False)

    asset_type = Column(String(50), nullable=False)

    exchange = Column(String(50), nullable=True)
