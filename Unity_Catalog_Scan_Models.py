# Databricks notebook source
# MAGIC %pip install mlflow
# MAGIC %pip install --upgrade typing_extensions

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from databricks.sdk.runtime import dbutils
import os
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional
import pathlib

import pandas as pd
from mlflow import MlflowClient, set_registry_uri
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import RestException
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

# COMMAND ----------

REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", "")
if REGISTRY_URI:
    set_registry_uri(REGISTRY_URI)

dbutils.widgets.text("CATALOGS", "")  # comma separated list, e.g. catalog_a, catalog_b
dbutils.widgets.text("SCHEMAS", "")   # comma separated list, e.g. default, mlops

dbutils.widgets.text("RESCAN_MAX_AGE_DAYS", os.getenv("RESCAN_MAX_AGE_DAYS", "30"))
dbutils.widgets.dropdown("FORCE_IF_MISSING_TAGS", os.getenv("FORCE_IF_MISSING_TAGS", "true"), ["true", "false"], "FORCE_IF_MISSING_TAGS")
dbutils.widgets.dropdown("FILTER_NEEDS_RESCAN", os.getenv("FILTER_NEEDS_RESCAN", "false"), ["true", "false"], "FILTER_NEEDS_RESCAN")

dbutils.widgets.text("CSV_PATH", os.getenv("CSV_PATH", "dbfs:/tmp/hl_models_rescan_report.csv"))

TAG_LAST_SCAN_AT = "hl_scan_updated_at"
TAG_SCANNER_VER = "hl_scan_scanner_version"
TAG_THREAT_LEVEL = "hl_scan_threat_level"
TAG_SCAN_URL = "hl_scan_url"
TAG_SCAN_MESSAGE = "hl_scan_message"

# COMMAND ----------

def _parse_dt(value: str) -> Optional[datetime]:
    if not value:
        return None
    fmts = [
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S.%f%z",  
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]
    for f in fmts:
        try:
            dt = datetime.strptime(value, f)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            continue
    return None

def _mlflow_client() -> MlflowClient:
    return MlflowClient()

def _ws_client() -> WorkspaceClient:
    return WorkspaceClient()

def _get_owner_uc(full_name: str) -> str:
    """Fetch owner from Unity Catalog registered model."""
    try:
        info = _ws_client().registered_models.get(full_name=full_name)
        return getattr(info, "owner", "") or ""
    except NotFound:
        return ""
    except Exception:
        return ""

def should_rescan(mv: ModelVersion, policy: Dict) -> Tuple[bool, str]:
    tags = getattr(mv, "tags", {}) or {}
    last_scan_raw = tags.get(TAG_LAST_SCAN_AT, "")
    last_scan_dt = _parse_dt(last_scan_raw)
    age_days = (datetime.now(timezone.utc) - last_scan_dt).days if last_scan_dt else None

    if policy["FORCE_IF_MISSING_TAGS"]:
        needed_keys = [TAG_LAST_SCAN_AT, TAG_SCANNER_VER]
        missing = [k for k in needed_keys if not tags.get(k)]
        if missing:
            return True, f"missing tags: {', '.join(missing)}"

    if policy["MAX_AGE_DAYS"] and (age_days is None or age_days > policy["MAX_AGE_DAYS"]):
        return True, f"last scan age {None if age_days is None else age_days} d exceeds {policy['MAX_AGE_DAYS']} d"

    return False, "up to date"

def gather_registry(catalog: str, schema: str) -> List[Tuple[ModelVersion, str]]:
    """
    Enumerate all models, filter by catalog.schema prefix, and attach owner from UC.
    Returns list of (ModelVersion, owner).
    """
    c = _mlflow_client()
    result: List[Tuple[ModelVersion, str]] = []

    prefix = f"{catalog}.{schema}."
    for rm in c.search_registered_models():  
        name = getattr(rm, "name", "")
        if not name.startswith(prefix):
            continue
        owner = _get_owner_uc(name)
        for v in c.search_model_versions(f"name = '{name}'"):  
            mv = c.get_model_version(name=name, version=v.version)
            result.append((mv, owner))
    return result

def generate_report(policy: Dict, catalog: str, schema: str) -> List[Dict]:
    rows: List[Dict] = []
    for mv, owner in gather_registry(catalog, schema):
        tags = getattr(mv, "tags", {}) or {}
        last_scan = tags.get(TAG_LAST_SCAN_AT, "")
        needs_rescan, reason = should_rescan(mv, policy)
        rows.append({
            "model_name": mv.name,
            "version": mv.version,
            "owner": owner,
            "status": getattr(mv, "status", ""),
            "created_at": (
                datetime.fromtimestamp(int(getattr(mv, "creation_timestamp", 0))/1000.0, tz=timezone.utc).isoformat()
                if getattr(mv, "creation_timestamp", None) else ""
            ),
            "last_scan_at": last_scan,
            "scanner_version": tags.get(TAG_SCANNER_VER, ""),
            "threat_level": tags.get(TAG_THREAT_LEVEL, ""),
            "scan_url": tags.get(TAG_SCAN_URL, ""),
            "scan_message": tags.get(TAG_SCAN_MESSAGE, ""),
            "location": getattr(mv, "source", ""),   
            "needs_rescan": needs_rescan,
            "reason": reason,
        })
    return rows

def _write_csv_safely(df: pd.DataFrame, path: str) -> None:
    """Write CSV without relying on /dbfs mount."""
    try:
        if path.startswith("/dbfs/"):
            path = "dbfs:/" + path[len("/dbfs/"):]
        if path.startswith("dbfs:/"):
            tmp_local = f"/tmp/{pathlib.Path(path).name}"
            pathlib.Path("/tmp").mkdir(parents=True, exist_ok=True)
            df.to_csv(tmp_local, index=False)
            parent_dbfs = "dbfs:" + str(pathlib.PurePosixPath(path[len("dbfs:"):]).parent)
            dbutils.fs.mkdirs(parent_dbfs)
            dbutils.fs.cp(f"file:{tmp_local}", path, True)
            print(f"Wrote CSV to: {path}")
        elif path.startswith("file:"):
            local_path = path[len("file:"):]
            pathlib.Path(local_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(local_path, index=False)
            print(f"Wrote CSV to: {path}")
        else:
            pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
            print(f"Wrote CSV to: {path}")
    except Exception as e:
        print(f"Failed to write CSV safely: {e}")

# COMMAND ----------

CATALOGS = [c.strip() for c in dbutils.widgets.get("CATALOGS").split(",") if c.strip()]
SCHEMAS = [s.strip() for s in dbutils.widgets.get("SCHEMAS").split(",") if s.strip()]

if not CATALOGS or not SCHEMAS:
    raise ValueError("Please set at least one CATALOG and one SCHEMA.")

MAX_AGE_DAYS = int(dbutils.widgets.get("RESCAN_MAX_AGE_DAYS"))
FORCE_IF_MISSING_TAGS = dbutils.widgets.get("FORCE_IF_MISSING_TAGS").lower() == "true"
FILTER_NEEDS_RESCAN = dbutils.widgets.get("FILTER_NEEDS_RESCAN").lower() == "true"

policy = {
    "MAX_AGE_DAYS": MAX_AGE_DAYS,
    "FORCE_IF_MISSING_TAGS": FORCE_IF_MISSING_TAGS,
}

CSV_PATH = dbutils.widgets.get("CSV_PATH")

# COMMAND ----------

all_rows: List[Dict] = []
for catalog in CATALOGS:
    for schema in SCHEMAS:
        try:
            rows = generate_report(policy, catalog, schema)
            all_rows.extend(rows)
        except RestException as e:
            print(f"Error scanning {catalog}.{schema}: {e}")

df = pd.DataFrame(all_rows)

if FILTER_NEEDS_RESCAN:
    df = df[df["needs_rescan"]]

display(df)

_write_csv_safely(df, CSV_PATH)

exit_code = 1 if any(r.get("needs_rescan", False) for r in all_rows) else 0
dbutils.jobs.taskValues.set(key="needs_rescan", value=bool(exit_code))
print(f"Scoped to catalogs={CATALOGS} schemas={SCHEMAS} - Any rescan needed: {bool(exit_code)}")