
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy import select, func

from api.database.connection import engine
from api.database.models import Asset


ASSETS = [
    {"ticker": "AAPL", "asset_name": "Apple Inc.", "asset_type": "US Stock", "exchange": "NASDAQ"},
    {"ticker": "MSFT", "asset_name": "Microsoft Corporation", "asset_type": "US Stock", "exchange": "NASDAQ"},
    {"ticker": "NVDA", "asset_name": "NVIDIA Corporation", "asset_type": "US Stock", "exchange": "NASDAQ"},
    {"ticker": "AMZN", "asset_name": "Amazon.com Inc.", "asset_type": "US Stock", "exchange": "NASDAQ"},
    {"ticker": "GOOGL", "asset_name": "Alphabet Inc.", "asset_type": "US Stock", "exchange": "NASDAQ"},
    {"ticker": "ASML", "asset_name": "ASML Holding N.V.", "asset_type": "International Stock", "exchange": "NASDAQ"},
    {"ticker": "TSM", "asset_name": "Taiwan Semiconductor Manufacturing Company", "asset_type": "International Stock", "exchange": "NYSE"},
    {"ticker": "BABA", "asset_name": "Alibaba Group Holding Limited", "asset_type": "International Stock", "exchange": "NYSE"},
    {"ticker": "SPY", "asset_name": "SPDR S&P 500 ETF Trust", "asset_type": "Equity ETF", "exchange": "NYSE Arca"},
    {"ticker": "QQQ", "asset_name": "Invesco QQQ Trust", "asset_type": "Equity ETF", "exchange": "NASDAQ"},
    {"ticker": "EFA", "asset_name": "iShares MSCI EAFE ETF", "asset_type": "Equity ETF", "exchange": "NYSE Arca"},
    {"ticker": "EEM", "asset_name": "iShares MSCI Emerging Markets ETF", "asset_type": "Equity ETF", "exchange": "NYSE Arca"},
    {"ticker": "GLD", "asset_name": "SPDR Gold Shares", "asset_type": "Gold ETF", "exchange": "NYSE Arca"},
    {"ticker": "IAU", "asset_name": "iShares Gold Trust", "asset_type": "Gold ETF", "exchange": "NYSE Arca"},
]


def seed_assets():
    statement = (
        pg_insert(Asset)
        .values(ASSETS)
        .on_conflict_do_update(
            index_elements=["ticker"],
            set_={
                "asset_name": pg_insert(Asset).excluded.asset_name,
                "asset_type": pg_insert(Asset).excluded.asset_type,
                "exchange": pg_insert(Asset).excluded.exchange,
            }
        )
    )

    with engine.begin() as connection:
        connection.execute(statement)

        total = connection.execute(
            select(func.count()).select_from(Asset)
        ).scalar_one()

    print("ASSET METADATA IMPORT COMPLETE")
    print(f"Assets in database: {total}")
    print(f"Assets provided: {len(ASSETS)}")


if __name__ == "__main__":
    seed_assets()
