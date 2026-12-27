"""SQL baseline: filters on per-scenario statistics, without any events."""

import sqlite3

import pandas as pd


class SQLBaseline:
    """What a plain table of scenario statistics can answer."""

    def __init__(self, summary_df: pd.DataFrame) -> None:
        """Load the summary table without its written description."""
        self.conn = sqlite3.connect(":memory:")
        summary_df.drop(columns=["description"], errors="ignore").to_sql("scenarios", self.conn, index=False)

    def search(self, where: str, k: int = 10) -> list[str]:
        """Run ``where`` (filter and order, written by us) and return scenario ids."""
        rows = self.conn.execute(f"SELECT scenario_id FROM scenarios WHERE {where}, scenario_id LIMIT {int(k)}")
        return [row[0] for row in rows]

    def close(self) -> None:
        """Close database connection."""
        self.conn.close()
