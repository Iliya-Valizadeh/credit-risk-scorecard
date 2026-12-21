"""Second round of features, one function per family, aggregated with DuckDB.

Families (the order is the order of the ablation in ablation_v2.py):

  app_domain      ratios and summaries of the application columns
  bureau_balance  month-by-month status of the loans in bureau.csv
  pos_cash        point-of-sale and cash loan history
  credit_card     credit-card balances, limits and payments
  recent_history  the last year of installments and the split of earlier applications

Each function takes an open DuckDB connection in which the raw tables are visible under
the names in TABLES, and returns one row per SK_ID_CURR as float32 (the key stays int32).
None of them selects TARGET, so none can leak it; tests/test_features_v2.py checks that
on frames that have no TARGET column and on the SQL text.

Memory: the raw CSVs are never loaded into pandas. DuckDB streams them from disk, with a
memory limit and two threads (see connect). Only the aggregated rows, one per applicant,
come back.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd

from .config import DATA_DIR

ID_COL = "SK_ID_CURR"
FEATURES_DIR = DATA_DIR / "features"
DAYS_EMPLOYED_SENTINEL = 365243
MEMORY_LIMIT = "1500MB"
THREADS = 2

# View name -> (csv file, columns read with their DuckDB type). Columns that are not
# listed are never read.
TABLES: dict[str, tuple[str, dict[str, str]]] = {
    "application": (
        "application_train.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "AMT_INCOME_TOTAL": "DOUBLE",
            "AMT_CREDIT": "DOUBLE",
            "AMT_ANNUITY": "DOUBLE",
            "AMT_GOODS_PRICE": "DOUBLE",
            "CNT_FAM_MEMBERS": "DOUBLE",
            "DAYS_BIRTH": "DOUBLE",
            "DAYS_EMPLOYED": "DOUBLE",
            "DAYS_ID_PUBLISH": "DOUBLE",
            "DAYS_LAST_PHONE_CHANGE": "DOUBLE",
            "EXT_SOURCE_1": "DOUBLE",
            "EXT_SOURCE_2": "DOUBLE",
            "EXT_SOURCE_3": "DOUBLE",
            **{f"FLAG_DOCUMENT_{i}": "DOUBLE" for i in range(2, 22)},
            **{
                f"AMT_REQ_CREDIT_BUREAU_{s}": "DOUBLE"
                for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")
            },
        },
    ),
    "bureau": ("bureau.csv", {"SK_ID_CURR": "INTEGER", "SK_ID_BUREAU": "INTEGER"}),
    "bureau_balance": (
        "bureau_balance.csv",
        {"SK_ID_BUREAU": "INTEGER", "MONTHS_BALANCE": "INTEGER", "STATUS": "VARCHAR"},
    ),
    "pos_cash": (
        "POS_CASH_balance.csv",
        {
            "SK_ID_PREV": "INTEGER",
            "SK_ID_CURR": "INTEGER",
            "MONTHS_BALANCE": "INTEGER",
            "NAME_CONTRACT_STATUS": "VARCHAR",
            "SK_DPD": "DOUBLE",
            "SK_DPD_DEF": "DOUBLE",
        },
    ),
    "credit_card": (
        "credit_card_balance.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "MONTHS_BALANCE": "INTEGER",
            "AMT_BALANCE": "DOUBLE",
            "AMT_CREDIT_LIMIT_ACTUAL": "DOUBLE",
            "AMT_DRAWINGS_CURRENT": "DOUBLE",
            "CNT_DRAWINGS_CURRENT": "DOUBLE",
            "AMT_INST_MIN_REGULARITY": "DOUBLE",
            "AMT_PAYMENT_TOTAL_CURRENT": "DOUBLE",
            "SK_DPD": "DOUBLE",
            "SK_DPD_DEF": "DOUBLE",
        },
    ),
    "installments": (
        "installments_payments.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "DAYS_INSTALMENT": "DOUBLE",
            "DAYS_ENTRY_PAYMENT": "DOUBLE",
            "AMT_INSTALMENT": "DOUBLE",
            "AMT_PAYMENT": "DOUBLE",
        },
    ),
    "previous": (
        "previous_application.csv",
        {
            "SK_ID_CURR": "INTEGER",
            "NAME_CONTRACT_STATUS": "VARCHAR",
            "DAYS_DECISION": "DOUBLE",
            "AMT_ANNUITY": "DOUBLE",
            "AMT_CREDIT": "DOUBLE",
            "CNT_PAYMENT": "DOUBLE",
        },
    ),
}

# Columns that count rows. An applicant with no rows in the table has a count of 0, not
# a missing value. Every other column stays missing for them.
COUNT_COLUMNS = frozenset(
    {
        "BB_N_LOANS",
        "POS_N_MONTHS",
        "POS_N_MONTHS_L12",
        "CC_N_MONTHS",
        "INST365_N",
        "PREVR_N_APPROVED_2Y",
        "PREVR_N_REFUSED_2Y",
    }
)

_DOCS = " + ".join(f"FLAG_DOCUMENT_{i}" for i in range(2, 22))
_LATE = "STATUS IN ('1', '2', '3', '4', '5')"

APP_DOMAIN_SQL = f"""
WITH a AS (
    SELECT *,
           -- the EXT_SOURCE scores that are present, as a list
           list_filter([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], lambda x: x IS NOT NULL) AS ext,
           NULLIF(DAYS_EMPLOYED, {DAYS_EMPLOYED_SENTINEL}) AS employed_days
    FROM application
)
SELECT
    SK_ID_CURR,
    list_avg(ext)                                             AS APP_EXT_MEAN,
    list_min(ext)                                             AS APP_EXT_MIN,
    list_max(ext)                                             AS APP_EXT_MAX,
    list_aggregate(ext, 'stddev_samp')                        AS APP_EXT_STD,
    -- the product only means something when all three scores are there
    CASE WHEN len(ext) = 3 THEN list_aggregate(ext, 'product') END AS APP_EXT_PRODUCT,
    3 - len(ext)                                              AS APP_EXT_N_MISSING,
    AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)                       AS APP_LOAN_TERM_MONTHS,
    AMT_GOODS_PRICE / NULLIF(AMT_CREDIT, 0)                   AS APP_GOODS_TO_CREDIT,
    employed_days / NULLIF(DAYS_BIRTH, 0)                     AS APP_EMPLOYED_TO_BIRTH,
    AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)             AS APP_INCOME_PER_PERSON,
    DAYS_ID_PUBLISH / NULLIF(DAYS_BIRTH, 0)                   AS APP_ID_PUBLISH_TO_BIRTH,
    DAYS_LAST_PHONE_CHANGE / NULLIF(DAYS_BIRTH, 0)            AS APP_PHONE_CHANGE_TO_BIRTH,
    {_DOCS}                                                   AS APP_N_DOCUMENTS,
    -- the six AMT_REQ_CREDIT_BUREAU_* columns are missing together
    CASE WHEN AMT_REQ_CREDIT_BUREAU_YEAR IS NULL THEN NULL ELSE
        COALESCE(AMT_REQ_CREDIT_BUREAU_HOUR > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_DAY > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_WEEK > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_MON > 0, false)::INT
        + COALESCE(AMT_REQ_CREDIT_BUREAU_QRT > 0, false)::INT
        + (AMT_REQ_CREDIT_BUREAU_YEAR > 0)::INT END           AS APP_N_BUREAU_REQ_NONZERO
FROM a
"""

BUREAU_BALANCE_SQL = f"""
WITH loan AS (
    -- one row per bureau loan. MONTHS_BALANCE is 0 in the application month and
    -- negative before it, so -MONTHS_BALANCE is the number of months ago.
    SELECT SK_ID_BUREAU,
           count(*)                                              AS months,
           avg(({_LATE})::INT)                                   AS late_share,
           max(TRY_CAST(STATUS AS INTEGER))                      AS worst_status,
           -max(MONTHS_BALANCE) FILTER (WHERE {_LATE})           AS months_since_late
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
)
SELECT
    b.SK_ID_CURR,
    count(*)                      AS BB_N_LOANS,
    avg(months)                   AS BB_MONTHS_MEAN,
    max(months)                   AS BB_MONTHS_MAX,
    avg(late_share)               AS BB_LATE_SHARE_MEAN,
    max(late_share)               AS BB_LATE_SHARE_MAX,
    avg(worst_status)             AS BB_WORST_STATUS_MEAN,
    max(worst_status)             AS BB_WORST_STATUS_MAX,
    avg(months_since_late)        AS BB_MONTHS_SINCE_LATE_MEAN,
    max(months_since_late)        AS BB_MONTHS_SINCE_LATE_MAX,
    min(months_since_late)        AS BB_MONTHS_SINCE_LATE_MIN
FROM loan
JOIN (SELECT DISTINCT SK_ID_BUREAU, SK_ID_CURR FROM bureau) b USING (SK_ID_BUREAU)
GROUP BY b.SK_ID_CURR
"""

POS_CASH_SQL = """
WITH contract AS (
    -- a contract counts as completed if any of its months says Completed
    SELECT SK_ID_CURR, SK_ID_PREV,
           bool_or(NAME_CONTRACT_STATUS = 'Completed') AS completed
    FROM pos_cash
    GROUP BY SK_ID_CURR, SK_ID_PREV
),
done AS (
    SELECT SK_ID_CURR, avg(completed::INT) AS POS_COMPLETED_SHARE
    FROM contract
    GROUP BY SK_ID_CURR
),
month AS (
    SELECT SK_ID_CURR,
           count(*)                                          AS POS_N_MONTHS,
           avg(SK_DPD)                                       AS POS_DPD_MEAN,
           max(SK_DPD)                                       AS POS_DPD_MAX,
           avg(SK_DPD_DEF)                                   AS POS_DPD_DEF_MEAN,
           max(SK_DPD_DEF)                                   AS POS_DPD_DEF_MAX,
           avg((SK_DPD > 0)::INT)                            AS POS_DPD_SHARE,
           -- the last 12 months before the application
           count(*) FILTER (WHERE MONTHS_BALANCE >= -12)     AS POS_N_MONTHS_L12,
           avg(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)  AS POS_DPD_MEAN_L12,
           max(SK_DPD) FILTER (WHERE MONTHS_BALANCE >= -12)  AS POS_DPD_MAX_L12,
           avg(SK_DPD_DEF) FILTER (WHERE MONTHS_BALANCE >= -12) AS POS_DPD_DEF_MEAN_L12,
           max(SK_DPD_DEF) FILTER (WHERE MONTHS_BALANCE >= -12) AS POS_DPD_DEF_MAX_L12,
           avg((SK_DPD > 0)::INT) FILTER (WHERE MONTHS_BALANCE >= -12) AS POS_DPD_SHARE_L12
    FROM pos_cash
    GROUP BY SK_ID_CURR
)
SELECT * FROM month JOIN done USING (SK_ID_CURR)
"""

CREDIT_CARD_SQL = """
WITH m AS (
    SELECT *, AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0) AS util
    FROM credit_card
)
SELECT
    SK_ID_CURR,
    count(*)                                                 AS CC_N_MONTHS,
    avg(util)                                                AS CC_UTIL_MEAN,
    max(util)                                                AS CC_UTIL_MAX,
    avg(util) FILTER (WHERE MONTHS_BALANCE >= -6)            AS CC_UTIL_MEAN_L6,
    sum(AMT_DRAWINGS_CURRENT) / count(*)                     AS CC_DRAWN_PER_MONTH,
    sum(CNT_DRAWINGS_CURRENT) / count(*)                     AS CC_DRAWINGS_PER_MONTH,
    -- total paid in the month over the minimum instalment due
    avg(AMT_PAYMENT_TOTAL_CURRENT / NULLIF(AMT_INST_MIN_REGULARITY, 0)) AS CC_PAY_TO_MIN_MEAN,
    avg(SK_DPD)                                              AS CC_DPD_MEAN,
    max(SK_DPD)                                              AS CC_DPD_MAX,
    avg(SK_DPD_DEF)                                          AS CC_DPD_DEF_MEAN,
    max(SK_DPD_DEF)                                          AS CC_DPD_DEF_MAX,
    avg((SK_DPD > 0)::INT)                                   AS CC_DPD_SHARE
FROM m
GROUP BY SK_ID_CURR
"""

RECENT_HISTORY_SQL = """
WITH inst AS (
    -- instalments due in the last 365 days. Days late is the payment date minus the
    -- due date, floored at zero; unpaid rows stay out of the lateness numbers.
    SELECT SK_ID_CURR,
           count(*)                                              AS INST365_N,
           avg((late > 0)::INT) FILTER (WHERE paid)              AS INST365_SHARE_LATE,
           avg(late) FILTER (WHERE paid)                         AS INST365_DAYS_LATE_MEAN,
           avg((AMT_INSTALMENT - COALESCE(AMT_PAYMENT, 0) > 0.01)::INT)
                                                                 AS INST365_SHARE_UNDERPAID
    FROM (
        SELECT *,
               DAYS_ENTRY_PAYMENT IS NOT NULL AS paid,
               greatest(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0) AS late
        FROM installments
        WHERE DAYS_INSTALMENT >= -365
    )
    GROUP BY SK_ID_CURR
),
prev AS (
    -- earlier applications split by decision. The rate is the total of the planned
    -- payments over the amount granted, minus 1: a rough interest rate, not an APR.
    SELECT SK_ID_CURR,
           count(*) FILTER (WHERE approved AND DAYS_DECISION >= -730)  AS PREVR_N_APPROVED_2Y,
           count(*) FILTER (WHERE refused AND DAYS_DECISION >= -730)   AS PREVR_N_REFUSED_2Y,
           count(*) FILTER (WHERE refused AND DAYS_DECISION >= -730)::DOUBLE
               / NULLIF(count(*) FILTER (WHERE DAYS_DECISION >= -730), 0)
                                                                       AS PREVR_REFUSED_SHARE_2Y,
           avg(rate) FILTER (WHERE approved)                           AS PREVR_RATE_APPROVED_MEAN,
           max(rate) FILTER (WHERE approved)                           AS PREVR_RATE_APPROVED_MAX,
           -max(DAYS_DECISION) FILTER (WHERE approved)                 AS PREVR_DAYS_SINCE_APPROVED,
           -max(DAYS_DECISION) FILTER (WHERE refused)                  AS PREVR_DAYS_SINCE_REFUSED
    FROM (
        SELECT *,
               NAME_CONTRACT_STATUS = 'Approved' AS approved,
               NAME_CONTRACT_STATUS = 'Refused'  AS refused,
               CASE WHEN CNT_PAYMENT > 0 AND AMT_CREDIT > 0 AND AMT_ANNUITY > 0
                    THEN AMT_ANNUITY * CNT_PAYMENT / AMT_CREDIT - 1 END AS rate
        FROM previous
    )
    GROUP BY SK_ID_CURR
)
SELECT * FROM inst FULL JOIN prev USING (SK_ID_CURR)
"""

# family -> SQL. The order is the order of the cumulative ablation.
QUERIES: dict[str, str] = {
    "app_domain": APP_DOMAIN_SQL,
    "bureau_balance": BUREAU_BALANCE_SQL,
    "pos_cash": POS_CASH_SQL,
    "credit_card": CREDIT_CARD_SQL,
    "recent_history": RECENT_HISTORY_SQL,
}
FAMILIES = tuple(QUERIES)


def connect(
    data_dir: Path = DATA_DIR, temp_dir: Path | None = None, memory_limit: str = MEMORY_LIMIT
) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with one view per raw CSV, under the names in TABLES.

    Needs a memory limit and spill folder because this PC has little free RAM.
    """
    temp_dir = temp_dir or data_dir.parent / ".duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={THREADS}")
    con.execute("SET enable_progress_bar=false")
    con.execute(f"SET temp_directory='{temp_dir.as_posix()}'")
    for view, (csv, cols) in TABLES.items():
        types = ", ".join(f"'{c}': '{t}'" for c, t in cols.items())
        con.execute(
            f"CREATE VIEW {view} AS SELECT {', '.join(cols)} "
            f"FROM read_csv('{(data_dir / csv).as_posix()}', header=true, types={{{types}}})"
        )
    return con


def _run(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    out = con.execute(sql).df().sort_values(ID_COL).reset_index(drop=True)
    keys = out[ID_COL].astype("int32")
    out = out.drop(columns=ID_COL).astype("float32")
    out.insert(0, ID_COL, keys)
    return out


def app_domain(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Ratios and summaries of the application columns. CODE_GENDER is not used."""
    return _run(con, APP_DOMAIN_SQL)


def bureau_balance(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Monthly status history of the bureau loans, summarised per applicant.

    STATUS 1 to 5 means the loan was that many bands past due; C (closed) and X (unknown)
    are not late.
    """
    return _run(con, BUREAU_BALANCE_SQL)


def pos_cash(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Past-due days on point-of-sale and cash loans, all months and the last 12."""
    return _run(con, POS_CASH_SQL)


def credit_card(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Utilisation, drawings, payment against the minimum and past-due days on cards.

    CC_N_MONTHS counts card-months: two cards in one month count twice.
    """
    return _run(con, CREDIT_CARD_SQL)


def recent_history(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The last year of instalments, and earlier applications split by decision."""
    return _run(con, RECENT_HISTORY_SQL)


FAMILY_FUNCTIONS: dict[str, Callable[[duckdb.DuckDBPyConnection], pd.DataFrame]] = {
    "app_domain": app_domain,
    "bureau_balance": bureau_balance,
    "pos_cash": pos_cash,
    "credit_card": credit_card,
    "recent_history": recent_history,
}


def write_family(df: pd.DataFrame, name: str, out_dir: Path = FEATURES_DIR) -> Path:
    """Save one family as float32 parquet, keyed by SK_ID_CURR."""
    return write_table(df, out_dir / f"{name}.parquet")


def write_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("t", df)
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT parquet)")
    con.close()
    return path


def read_table(path: Path) -> pd.DataFrame:
    con = duckdb.connect()
    out = con.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
    con.close()
    return out


def read_family(name: str, out_dir: Path = FEATURES_DIR) -> pd.DataFrame:
    return read_table(out_dir / f"{name}.parquet")


def attach(ids: pd.Series, family: pd.DataFrame) -> pd.DataFrame:
    """The family's columns for the given applicant ids, in the order of `ids`.

    Applicants with no rows get 0 in the count columns and stay missing elsewhere.
    """
    keyed = family.set_index(ID_COL)
    out = keyed.reindex(ids.to_numpy()).astype("float32")
    for c in out.columns.intersection(list(COUNT_COLUMNS)):
        out[c] = out[c].fillna(0)
    return out.reset_index(drop=True)


def build_all(
    data_dir: Path = DATA_DIR,
    out_dir: Path = FEATURES_DIR,
    families: tuple[str, ...] = FAMILIES,
    log: Callable[[str], None] = print,
) -> dict[str, list[str]]:
    """Aggregate every family with DuckDB and write data/features/<family>.parquet.

    One family at a time, each with a fresh connection, so peak memory is one query.
    """
    columns: dict[str, list[str]] = {}
    for name in families:
        con = connect(data_dir)
        df = FAMILY_FUNCTIONS[name](con)
        con.close()
        write_family(df, name, out_dir)
        columns[name] = [c for c in df.columns if c != ID_COL]
        log(f"[{name}] {len(df):,} applicants, {len(columns[name])} columns")
        del df
    return columns


if __name__ == "__main__":
    build_all()
