import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

DB_PATH = Path(__file__).resolve().parent / "photos.db"


def get_db_connection() -> sqlite3.Connection:
    """Create and return a thread-safe SQLite database connection."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Initialize SQLite tables for photos and detected face embeddings."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            filepath TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            sharpness_score REAL DEFAULT 0.0,
            exposure_score REAL DEFAULT 0.0,
            overall_score REAL DEFAULT 0.0,
            is_sharp INTEGER DEFAULT 0,
            exposure_status TEXT DEFAULT 'Pending',
            scene_tag TEXT DEFAULT 'Unclassified',
            orientation TEXT DEFAULT 'Landscape',
            face_count INTEGER DEFAULT 0,
            uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("PRAGMA table_info(photos)")
    existing_cols = {row["name"] for row in cursor.fetchall()}
    if "orientation" not in existing_cols:
        cursor.execute("ALTER TABLE photos ADD COLUMN orientation TEXT DEFAULT 'Landscape'")
    if "face_count" not in existing_cols:
        cursor.execute("ALTER TABLE photos ADD COLUMN face_count INTEGER DEFAULT 0")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS photo_faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            photo_id INTEGER NOT NULL,
            face_index INTEGER NOT NULL,
            embedding_json TEXT NOT NULL,
            FOREIGN KEY (photo_id) REFERENCES photos(id) ON DELETE CASCADE
        )
    """)

    conn.commit()
    conn.close()


def insert_photo(
    filename: str,
    original_name: str,
    filepath: str,
    file_size: int,
    sharpness_score: float = 0.0,
    exposure_score: float = 0.0,
    overall_score: float = 0.0,
    is_sharp: int = 0,
    exposure_status: str = "Pending",
    scene_tag: str = "Unclassified",
    orientation: str = "Landscape",
    face_count: int = 0
) -> int:
    """Insert a photo record into the database and return its row ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO photos (
            filename, original_name, filepath, file_size,
            sharpness_score, exposure_score, overall_score,
            is_sharp, exposure_status, scene_tag, orientation, face_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename, original_name, filepath, file_size,
        sharpness_score, exposure_score, overall_score,
        is_sharp, exposure_status, scene_tag, orientation, face_count
    ))
    conn.commit()
    photo_id = cursor.lastrowid
    conn.close()
    return photo_id


def insert_face_embeddings(photo_id: int, embeddings: List[List[float]]) -> None:
    """Save all detected 512-D face vectors for a given photo."""
    if not embeddings:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    for idx, vec in enumerate(embeddings):
        cursor.execute(
            "INSERT INTO photo_faces (photo_id, face_index, embedding_json) VALUES (?, ?, ?)",
            (photo_id, idx, json.dumps(vec))
        )
    conn.commit()
    conn.close()


def get_all_face_embeddings() -> List[Dict[str, Any]]:
    """Retrieve all stored face vectors joined with their parent photo metadata."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT pf.photo_id, pf.embedding_json, p.*
        FROM photo_faces pf
        JOIN photos p ON pf.photo_id = p.id
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_all_photos() -> List[Dict[str, Any]]:
    """Retrieve all stored photos ordered by upload timestamp descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM photos ORDER BY uploaded_at DESC, id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_photo_by_id(photo_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve a single photo record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM photos WHERE id = ?", (photo_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def clear_all_photos() -> None:
    """Delete all photo and face embedding records from the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM photo_faces")
    cursor.execute("DELETE FROM photos")
    conn.commit()
    conn.close()