from pathlib import Path

from fastapi import UploadFile

from app.core.exceptions import BadRequestError


async def save_upload_temporarily(
    *,
    request_id: str,
    file: UploadFile,
    documents_dir: Path,
) -> tuple[str, bytes, Path, Path]:
    if not file.filename:
        raise BadRequestError("Файл атауы бос болмауы керек.")

    safe_name = Path(file.filename).name
    if not safe_name:
        raise BadRequestError("Файл атауы жарамсыз.")

    file_bytes = await file.read()
    temp_dir = documents_dir / ".tmp_uploads" / request_id
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / safe_name
    temp_path.write_bytes(file_bytes)
    return safe_name, file_bytes, temp_dir, temp_path


def cleanup_temp_upload(temp_path: Path, temp_dir: Path) -> None:
    temp_path.unlink(missing_ok=True)
    temp_dir.rmdir()
