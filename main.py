import asyncio
import io
import json
import shutil
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import database
import image_engine

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
THUMBS_DIR = UPLOADS_DIR / "thumbs"
STATIC_DIR = BASE_DIR / "static"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_EXECUTOR = ThreadPoolExecutor(max_workers=4)


class ExportRequest(BaseModel):
    photo_ids: List[int] = Field(..., min_length=1, description="List of photo IDs to export as ZIP")


app = FastAPI(
    title="SnapSort AI",
    description="Smart Photo Curation, Scene Filtering & Face Recognition Engine",
    version="1.0.0"
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")


@app.on_event("startup")
def startup_event() -> None:
    """Ensure SQLite tables exist when the application starts."""
    database.init_db()


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the main Single Page Application HTML file."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


def _process_single_file(
    unique_filename: str,
    original_name: str,
    destination_path: Path,
    thumb_path: Path
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, str]]]:
    """Worker function executed across threads for fast batch image processing."""
    try:
        metrics = image_engine.analyze_image(destination_path, thumb_path=thumb_path)
    except Exception as exc:
        destination_path.unlink(missing_ok=True)
        thumb_path.unlink(missing_ok=True)
        return None, {
            "filename": original_name,
            "reason": f"Image processing failed: {str(exc)}"
        }

    file_size = destination_path.stat().st_size
    photo_id = database.insert_photo(
        filename=unique_filename,
        original_name=original_name,
        filepath=f"/uploads/{unique_filename}",
        file_size=file_size,
        sharpness_score=metrics["sharpness_score"],
        exposure_score=metrics["exposure_score"],
        overall_score=metrics["overall_score"],
        is_sharp=metrics["is_sharp"],
        exposure_status=metrics["exposure_status"],
        scene_tag=metrics["scene_tag"],
        orientation=metrics["orientation"],
        face_count=metrics["face_count"]
    )
    database.insert_face_embeddings(photo_id, metrics["face_embeddings"])

    return {
        "id": photo_id,
        "filename": unique_filename,
        "original_name": original_name,
        "filepath": f"/uploads/{unique_filename}",
        "thumb_url": f"/uploads/thumbs/{thumb_path.name}",
        "file_size": file_size,
        "sharpness_score": metrics["sharpness_score"],
        "exposure_score": metrics["exposure_score"],
        "overall_score": metrics["overall_score"],
        "is_sharp": metrics["is_sharp"],
        "exposure_status": metrics["exposure_status"],
        "scene_tag": metrics["scene_tag"],
        "orientation": metrics["orientation"],
        "face_count": metrics["face_count"]
    }, None


@app.post("/upload")
async def upload_photos(files: List[UploadFile] = File(...)) -> JSONResponse:
    """
    Save uploaded batch to disk and analyze all images concurrently across worker threads.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided in the upload request.")

    staged_jobs = []
    skipped_files = []

    for upload_file in files:
        original_name = upload_file.filename or "unnamed_image"
        ext = Path(original_name).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            skipped_files.append({
                "filename": original_name,
                "reason": f"Unsupported file extension '{ext}'."
            })
            await upload_file.close()
            continue

        stem_hex = uuid.uuid4().hex
        unique_filename = f"{stem_hex}{ext}"
        destination_path = UPLOADS_DIR / unique_filename
        thumb_path = THUMBS_DIR / f"{stem_hex}.jpg"

        try:
            with destination_path.open("wb") as buffer:
                shutil.copyfileobj(upload_file.file, buffer)
            staged_jobs.append((unique_filename, original_name, destination_path, thumb_path))
        except Exception as exc:
            skipped_files.append({
                "filename": original_name,
                "reason": f"Failed to write file: {str(exc)}"
            })
        finally:
            await upload_file.close()

    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_EXECUTOR, _process_single_file, *job)
        for job in staged_jobs
    ]
    results = await asyncio.gather(*tasks)

    saved_records = []
    for record, error in results:
        if record:
            saved_records.append(record)
        elif error:
            skipped_files.append(error)

    if not saved_records and skipped_files:
        first_reason = skipped_files[0].get("reason", "Unknown error")
        raise HTTPException(
            status_code=400,
            detail={
                "message": f"No valid image files could be processed. ({first_reason})",
                "skipped": skipped_files
            }
        )

    return JSONResponse(
        status_code=201,
        content={
            "message": f"Successfully analyzed and saved {len(saved_records)} photo(s).",
            "uploaded_count": len(saved_records),
            "skipped_count": len(skipped_files),
            "photos": saved_records,
            "skipped": skipped_files
        }
    )


def _attach_thumb_url(photo: Dict[str, Any]) -> Dict[str, Any]:
    stem = Path(photo["filename"]).stem
    thumb_file = THUMBS_DIR / f"{stem}.jpg"
    photo["thumb_url"] = f"/uploads/thumbs/{stem}.jpg" if thumb_file.exists() else photo["filepath"]
    return photo


@app.get("/photos")
async def list_photos(
    scene: Optional[str] = Query(default=None, description="Filter by scene_tag"),
    orientation: Optional[str] = Query(default=None, description="Filter by orientation"),
    min_score: Optional[float] = Query(default=None, description="Minimum overall_score")
) -> JSONResponse:
    """Return stored photos with lightweight thumbnail URLs and optional filters."""
    photos = database.get_all_photos()

    if scene and scene.lower() != "all":
        photos = [p for p in photos if (p.get("scene_tag") or "").lower() == scene.lower()]

    if orientation and orientation.lower() != "all":
        photos = [p for p in photos if (p.get("orientation") or "Landscape").lower() == orientation.lower()]

    if min_score is not None:
        photos = [p for p in photos if float(p["overall_score"]) >= min_score]

    photos = [_attach_thumb_url(p) for p in photos]
    return JSONResponse(content={"count": len(photos), "photos": photos})


@app.post("/filter/person")
async def filter_by_person(
    reference_face: UploadFile = File(...),
    threshold: float = Query(default=0.68, description="Cosine similarity threshold (0.55 to 0.82)")
) -> JSONResponse:
    """
    Find all stored photos (solo or group) where the person in reference_face appears,
    using Facenet512 embeddings and cosine similarity.
    """
    ext = Path(reference_face.filename or "ref.jpg").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        await reference_face.close()
        raise HTTPException(status_code=400, detail="Unsupported reference image format.")

    temp_path = UPLOADS_DIR / f"temp_ref_{uuid.uuid4().hex}{ext}"
    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(reference_face.file, buffer)
        ref_vectors = image_engine.extract_face_embeddings(temp_path)
    finally:
        await reference_face.close()
        temp_path.unlink(missing_ok=True)

    if not ref_vectors:
        raise HTTPException(
            status_code=400,
            detail="No clear face detected in the reference photo. Please upload a clearer front-facing photo."
        )

    target_vec = ref_vectors[0]
    stored_faces = database.get_all_face_embeddings()

    matched_photos: dict[int, dict] = {}
    for row in stored_faces:
        candidate_vec = json.loads(row["embedding_json"])
        sim = image_engine.cosine_similarity(target_vec, candidate_vec)
        if sim >= threshold:
            pid = row["photo_id"]
            score_pct = round(sim * 100, 1)
            if pid not in matched_photos or score_pct > matched_photos[pid]["match_score"]:
                photo_data = {
                    k: v for k, v in row.items()
                    if k not in ("photo_id", "embedding_json")
                }
                photo_data["match_score"] = score_pct
                matched_photos[pid] = _attach_thumb_url(photo_data)

    results = sorted(matched_photos.values(), key=lambda x: x["match_score"], reverse=True)
    return JSONResponse(content={"count": len(results), "photos": results})


@app.post("/export")
async def export_photos_zip(payload: ExportRequest) -> StreamingResponse:
    """Package requested full-resolution photo IDs into a ZIP organized by scene folder."""
    unique_ids = list(dict.fromkeys(payload.photo_ids))
    records = []

    for photo_id in unique_ids:
        photo = database.get_photo_by_id(photo_id)
        if photo:
            disk_path = UPLOADS_DIR / photo["filename"]
            if disk_path.exists() and disk_path.is_file():
                records.append((photo, disk_path))

    if not records:
        raise HTTPException(
            status_code=404,
            detail="None of the requested photos were found on disk."
        )

    zip_buffer = io.BytesIO()
    used_arcnames: set[str] = set()

    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for photo, disk_path in records:
            safe_scene = (photo.get("scene_tag") or "General").replace("/", "_")
            orig_path = Path(photo["original_name"])
            stem = orig_path.stem
            suffix = orig_path.suffix

            candidate_arcname = f"{safe_scene}/{stem}{suffix}"
            counter = 1
            while candidate_arcname.lower() in used_arcnames:
                candidate_arcname = f"{safe_scene}/{stem}_{counter}{suffix}"
                counter += 1

            used_arcnames.add(candidate_arcname.lower())
            zip_file.write(filename=str(disk_path), arcname=candidate_arcname)

    zip_buffer.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    download_filename = f"snapsort_{timestamp}.zip"

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{download_filename}"'
        }
    )


@app.delete("/photos/clear")
async def clear_photos() -> JSONResponse:
    """Remove all uploaded files and thumbnails from disk and clear database records."""
    for folder in (THUMBS_DIR, UPLOADS_DIR):
        for item in folder.iterdir():
            if item.is_file():
                try:
                    item.unlink()
                except OSError:
                    pass
    database.clear_all_photos()
    return JSONResponse(content={"message": "All photos and database records cleared."})