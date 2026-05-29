import os
import sys
import csv
import ssl
import base64
import asyncio
import logging
from pathlib import Path

import certifi
import aiohttp
import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv

load_dotenv()

OPEN_ROUTER_KEY = os.getenv("OPEN_ROUTER_KEY")
BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "SPARC_Bench.csv"
IMAGES_DIR = BASE_DIR / "Images"

SYSTEM_PROMPT = (
    """ 
    You are an expert radiologist. 
    Interpret the provided image and return only the final answer. 
    Do not include explanations, reasoning, or any additional text. 
    Output must contain only the answer.
    """
)

models = [
    "anthropic/claude-opus-4.7",
    "openai/gpt-5.4",
    "google/gemini-3.1-pro-preview",
]

MAX_CONCURRENT = 10
MAX_RETRIES = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def find_image(image_number: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = IMAGES_DIR / f"{image_number}{ext}"
        if p.exists():
            return p
    return None


def encode_image(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}[suffix]
    data = base64.b64encode(path.read_bytes()).decode()
    return data, mime


async def call_model(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    model: str,
    question: str,
    image_b64: str,
    mime_type: str,
) -> str:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPEN_ROUTER_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                    },
                    {"type": "text", "text": question},
                ],
            },
        ],
    }

    for attempt in range(1, MAX_RETRIES + 1):
        async with semaphore:
            try:
                async with session.post(url, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                    if resp.status == 429:
                        retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
                        logger.warning(f"Rate limited on {model}, retrying in {retry_after}s (attempt {attempt}/{MAX_RETRIES})")
                        await asyncio.sleep(retry_after)
                        continue
                    resp.raise_for_status()
                    data = await resp.json()
                    return data["choices"][0]["message"]["content"]
            except (aiohttp.ClientError, asyncio.TimeoutError, KeyError) as e:
                wait = 2 ** attempt
                logger.warning(f"Error calling {model}: {e} — retrying in {wait}s (attempt {attempt}/{MAX_RETRIES})")
                await asyncio.sleep(wait)

    logger.error(f"All {MAX_RETRIES} retries failed for {model}")
    return "ERROR: Failed after retries"


def init_csv(path: Path, fieldnames: list[str]):
    if not path.exists():
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def append_row(path: Path, fieldnames: list[str], row: dict):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def get_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(df["id"].astype(str))


async def process_model(rows: list[dict], model: str):
    safe_name = model.replace("/", "_")
    out_path = BASE_DIR / f"{safe_name}_results.csv"
    fieldnames = ["id", "image_number", "modality", "organ_system", "question", "ground_truth", "llm_response"]

    init_csv(out_path, fieldnames)
    completed = get_completed_ids(out_path)

    pending = [r for r in rows if r["id"] not in completed]
    if not pending:
        logger.info(f"{model}: all rows already completed, skipping")
        return

    logger.info(f"{model}: {len(pending)} rows to process ({len(completed)} already done)")
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_ctx)
    async with aiohttp.ClientSession(connector=connector) as session:
        async def handle_row(row: dict) -> None:
            image_path = find_image(row["image_number"])
            if image_path is None:
                logger.error(f"Image not found for {row['image_number']}, skipping")
                return
            image_b64, mime = encode_image(image_path)
            response = await call_model(session, semaphore, model, row["question"], image_b64, mime)
            result = {
                "id": row["id"],
                "image_number": row["image_number"],
                "modality": row["modality"],
                "organ_system": row["organ_system"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "llm_response": response,
            }
            append_row(out_path, fieldnames, result)

        tasks = [handle_row(r) for r in pending]
        await tqdm_asyncio.gather(*tasks, desc=f"{model}")


async def process_model_update(rows: list[dict], model: str):
    """Re-run specific questions and update the existing results CSV in place."""
    safe_name = model.replace("/", "_")
    out_path = BASE_DIR / f"{safe_name}_results.csv"
    fieldnames = ["id", "image_number", "modality", "organ_system", "question", "ground_truth", "llm_response"]

    if not out_path.exists():
        logger.warning(f"{out_path.name} does not exist, running these questions as new rows")
        init_csv(out_path, fieldnames)
        existing = pd.DataFrame(columns=fieldnames)
    else:
        existing = pd.read_csv(out_path)
        existing["id"] = existing["id"].astype(str)

    target_ids = {r["id"] for r in rows}
    logger.info(f"{model}: re-running {len(rows)} question(s): {', '.join(sorted(target_ids))}")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    results: dict[str, dict] = {}

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_ctx)
    async with aiohttp.ClientSession(connector=connector) as session:
        async def handle_row(row: dict) -> None:
            image_path = find_image(row["image_number"])
            if image_path is None:
                logger.error(f"Image not found for {row['image_number']}, skipping")
                return
            image_b64, mime = encode_image(image_path)
            response = await call_model(session, semaphore, model, row["question"], image_b64, mime)
            results[row["id"]] = {
                "id": row["id"],
                "image_number": row["image_number"],
                "modality": row["modality"],
                "organ_system": row["organ_system"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "llm_response": response,
            }

        tasks = [handle_row(r) for r in rows]
        await tqdm_asyncio.gather(*tasks, desc=f"{model} (update)")

    # Update existing rows or append new ones
    updated_ids = set()
    out_rows = []
    for _, row in existing.iterrows():
        rid = str(row["id"])
        if rid in results:
            out_rows.append(results[rid])
            updated_ids.add(rid)
        else:
            out_rows.append(row.to_dict())

    # Append any IDs that weren't in the existing CSV
    for rid, result in results.items():
        if rid not in updated_ids:
            out_rows.append(result)

    # Write back
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            writer.writerow(r)

    logger.info(f"{model}: updated {len(results)} row(s) in {out_path.name}")


def load_rows() -> list[dict]:
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "id": str(r["ID"]),
            "image_number": str(r["Image Number"]),
            "modality": str(r["Modality"]),
            "organ_system": str(r["Organ System"]),
            "question": str(r["Question"]),
            "ground_truth": str(r["Ground Truth"]),
        })
    return rows


async def main():
    rows = load_rows()
    question_ids = sys.argv[1:]

    if question_ids:
        # Update mode: re-run specific question IDs
        id_set = set(question_ids)
        filtered = [r for r in rows if r["id"] in id_set]
        missing = id_set - {r["id"] for r in filtered}
        if missing:
            logger.error(f"Question IDs not found in CSV: {', '.join(sorted(missing))}")
        if not filtered:
            logger.error("No valid question IDs to process")
            return
        logger.info(f"Update mode: re-running {len(filtered)} question(s)")
        for model in models:
            await process_model_update(filtered, model)
    else:
        # Full run mode
        logger.info(f"Loaded {len(rows)} rows from {CSV_PATH}")
        for model in models:
            await process_model(rows, model)

    logger.info("Done.")


if __name__ == "__main__":
    asyncio.run(main())
