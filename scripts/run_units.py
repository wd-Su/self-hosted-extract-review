
#!/usr/bin/env python3
"""Run independent text or image units on an explicitly configured chat API."""
import argparse
import base64
import concurrent.futures
from contextlib import contextmanager, ExitStack
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path, PureWindowsPath
import posixpath
import re
import sys
import tempfile
from threading import Event
import time
import urllib.error
import urllib.parse
import urllib.request

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
WINDOWS_DEVICES = {"con", "prn", "aux", "nul", *(f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10))}
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".webp": "image/webp", ".gif": "image/gif"}
MAX_IMAGE = 20 * 1024 * 1024
MAX_RESPONSE = 8 * 1024 * 1024
MAX_ERROR_RESPONSE = 16 * 1024
TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call", "abort"}
OOM_SIGNAL = re.compile(
    r"\b(?:out[\s_-]+of[\s_-]+memory|outofmemoryerror|"
    r"cuda[\s_-]+(?:oom|(?:error[\s_-]+)?out[\s_-]+of[\s_-]+memory))\b",
    re.IGNORECASE,
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DispatcherBusy(Exception):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def json_file(path, label):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise ValueError(f"Cannot read {label} as UTF-8 JSON.") from None


def image_bytes(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_IMAGE + 1)
    mime = IMAGE_TYPES.get(path.suffix.lower())
    valid = (
        (mime == "image/jpeg" and data.startswith(b"\xff\xd8\xff"))
        or (mime == "image/png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
        or (mime == "image/webp" and data.startswith(b"RIFF") and data[8:12] == b"WEBP")
        or (mime == "image/gif" and data.startswith((b"GIF87a", b"GIF89a")))
    )
    if not valid or len(data) > MAX_IMAGE:
        raise ValueError("invalid image or over 20 MiB")
    return data, mime


def load_units(path, assets):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        raise ValueError("Cannot read units as UTF-8 JSONL.") from None
    units, seen = [], set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"Units line {number}: invalid JSON.") from None
        if not isinstance(row, dict) or set(row) - {"id", "text", "image"}:
            raise ValueError(f"Units line {number}: expected id, text, and optional image.")
        uid, text, relative = row.get("id"), row.get("text"), row.get("image")
        if not isinstance(uid, str) or not ID.fullmatch(uid) or uid.lower() in WINDOWS_DEVICES:
            raise ValueError(f"Units line {number}: invalid ID.")
        if uid.lower() in seen:
            raise ValueError(f"Units line {number}: duplicate ID.")
        if not isinstance(text, str) or (not text.strip() and relative is None):
            raise ValueError(f"Units line {number}: expected text or an image.")
        unit = {"id": uid, "text": text}
        if relative is not None:
            if not isinstance(relative, str) or not relative or PureWindowsPath(relative).anchor:
                raise ValueError(f"Units line {number}: image path must be relative to assets.")
            try:
                asset = (assets / relative.replace("\\", "/")).resolve()
                if not asset.is_relative_to(assets):
                    raise ValueError("asset escapes the asset directory")
                data, mime = image_bytes(asset)
            except (OSError, RuntimeError, ValueError):
                raise ValueError(f"Units line {number}: image unreadable, unsupported, outside assets, or over 20 MiB.") from None
            unit.update(image_path=asset, image_sha256=digest(data), image_type=mime)
        units.append(unit)
        seen.add(uid.lower())
    if not units:
        raise ValueError("No units provided.")
    return units


def endpoint(base):
    try:
        url = urllib.parse.urlsplit(base)
        valid = url.scheme in {"https", "http"} and url.hostname and not (
            url.username or url.password or url.query or url.fragment
        )
        _ = url.port
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Base URL must be an HTTP(S) API root without user info, query, or fragment.")
    return base.rstrip("/") + "/chat/completions"


@contextmanager
def dispatcher_lease(url, pool_id):
    route = urllib.parse.urlsplit(url)
    hostname = route.hostname.rstrip(".").encode("idna").decode("ascii").lower()
    port = route.port if route.port is not None else (443 if route.scheme == "https" else 80)
    path = posixpath.normpath(urllib.parse.unquote(route.path))
    keys = [digest(encode(["endpoint", route.scheme, hostname, port, path]))]
    if pool_id is not None:
        keys.append(digest(encode(["pool", pool_id.casefold()])))
    lock_dir = Path.home() / ".cache" / "self-hosted-extract-review" / "dispatchers"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for key in sorted(keys):
            lock = stack.enter_context((lock_dir / f"{key}.lock").open("a+b", buffering=0))
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise DispatcherBusy from None
                raise
        # Closing the descriptors releases the leases; keep the directory
        # entries so a contender cannot acquire a different inode.
        yield


def measured_usage(value):
    if not isinstance(value, dict):
        return {}
    metrics = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")
    kept = {k: value[k] for k in metrics if type(value.get(k)) is int and value[k] >= 0}
    for key in ("prompt_tokens_details", "completion_tokens_details"):
        details = value.get(key)
        if isinstance(details, dict):
            selected = {k: details[k] for k in ("cached_tokens", "image_tokens", "audio_tokens", "reasoning_tokens")
                        if type(details.get(k)) is int and details[k] >= 0}
            if selected:
                kept[key] = selected
    return kept


def error_result(code, message, **fields):
    return {"status": "error", "error": {"code": code, "message": message}, **fields}


def reports_memory_error(value):
    if isinstance(value, str):
        return bool(OOM_SIGNAL.search(value))
    return isinstance(value, dict) and any(
        isinstance(value.get(key), str) and OOM_SIGNAL.search(value[key])
        for key in ("message", "code", "type", "detail", "reason")
    )


def http_memory_error(response):
    try:
        diagnostic = response.read(MAX_ERROR_RESPONSE)
    except (OSError, http.client.HTTPException, ValueError):
        return False
    try:
        payload = json.loads(diagnostic)
    except (ValueError, RecursionError):
        return reports_memory_error(diagnostic.decode("utf-8", errors="replace"))
    return reports_memory_error(payload) or (isinstance(payload, dict) and reports_memory_error(payload.get("error")))


def memory_error_result(**fields):
    return error_result("provider_out_of_memory", "Provider reported insufficient inference memory.", **fields)


def call_api(url, key, body, timeout):
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE + 1)
    except urllib.error.HTTPError as exc:
        status = exc.code
        wait = exc.headers.get("Retry-After", "")
        try:
            memory_error = http_memory_error(exc)
        finally:
            exc.close()
        if memory_error:
            return memory_error_result(http_status=status), False, None
        delay = min(int(wait), 30) if wait.isdecimal() and len(wait) < 8 else None
        return error_result("http_error", f"Provider returned HTTP {status}.", http_status=status), status in TRANSIENT_HTTP, delay
    except (OSError, http.client.HTTPException, ValueError):
        return error_result("connection_error", "Could not complete the provider connection."), True, None
    if len(raw) > MAX_RESPONSE:
        return error_result("response_too_large", "Provider response exceeded 8 MiB."), False, None
    try:
        answer = json.loads(raw)
        usage = measured_usage(answer.get("usage"))
        if reports_memory_error(answer.get("error")) or ("choices" not in answer and reports_memory_error(answer)):
            return memory_error_result(usage=usage), False, None
        choice = answer["choices"][0]
        finish = choice.get("finish_reason")
        aborted = finish == "abort"
        message = choice.get("message")
        if reports_memory_error(choice.get("error")) or (aborted and (
            reports_memory_error(choice.get("reason"))
            or (isinstance(message, dict) and reports_memory_error(message.get("content")))
        )):
            return memory_error_result(usage=usage, finish_reason="abort" if aborted else None), False, None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return error_result("invalid_response", "Provider did not supply a chat completion."), False, None
    if finish != "stop":
        finish = finish if isinstance(finish, str) and finish in FINISH_REASONS else None
        return error_result("incomplete_response", "Completion did not finish with stop.",
                            usage=usage, finish_reason=finish), False, None
    if not isinstance(message, dict) or "content" not in message:
        return error_result("invalid_response", "Provider did not supply a chat completion."), False, None
    content = message["content"]
    if not isinstance(content, str) or not content.strip():
        return error_result("empty_response", "Completion did not contain text.",
                            usage=usage, finish_reason=finish), False, None
    return {"status": "ok", "text": content, "finish_reason": finish, "usage": usage}, False, None


def save_checkpoint(path, record):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ocr-batch-", suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encode(record) + b"\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def is_current(path, uid, request_hash):
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return (
        isinstance(record, dict) and record.get("id") == uid
        and record.get("request_hash") == request_hash and record.get("status") == "ok"
        and record.get("finish_reason") == "stop" and isinstance(record.get("text"), str)
        and bool(record["text"].strip())
    )


def unit_request_hash(unit, url, model, instruction, options):
    return digest(encode({
        "version": 1, "url": url, "model": model, "options": options,
        "instruction": instruction, "text": unit["text"],
        "image_sha256": unit.get("image_sha256"), "image_type": unit.get("image_type"),
    }))


def run_unit(unit, request_hash, args, url, model, key, instruction, options, halted):
    uid = unit["id"]
    target = args.out_dir / f"{uid}.json"
    if halted.is_set():
        return "pending"
    started = time.monotonic()
    attempts_usage = []
    content = unit["text"]
    try:
        if "image_path" in unit:
            data, mime = image_bytes(unit["image_path"])
            if digest(data) != unit["image_sha256"]:
                raise ValueError("asset changed during run")
            image = base64.b64encode(data).decode("ascii")
            content = [{"type": "text", "text": content},
                       {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image}"}}]
    except (OSError, ValueError):
        result = error_result("image_changed", "Image became unavailable or changed after validation.")
    else:
        body = encode({**options, "model": model, "stream": False, "messages": [
            {"role": "system", "content": instruction}, {"role": "user", "content": content},
        ]})
        for attempt in range(args.attempts):
            if halted.is_set():
                if not attempts_usage:
                    return "pending"
                break
            result, retry, retry_delay = call_api(url, key, body, args.timeout)
            attempts_usage.append(result.get("usage", {}))
            if result.get("error", {}).get("code") == "provider_out_of_memory":
                halted.set()
            if not retry or attempt + 1 == args.attempts:
                break
            if halted.wait(retry_delay if retry_delay is not None else min(2**attempt, 8)):
                break
    save_checkpoint(target, {**result, "id": uid, "model": model, "request_hash": request_hash,
                             "elapsed_seconds": round(time.monotonic() - started, 3),
                             "attempts": len(attempts_usage), "attempts_usage": attempts_usage})
    return result["status"]


def dispatch(units, args, url, key, instruction, options):
    counts = {"ok": 0, "error": 0, "skipped": 0}
    pending = []
    for unit in units:
        uid = unit["id"]
        hashed = unit_request_hash(unit, url, args.model, instruction, options)
        if is_current(args.out_dir / f"{uid}.json", uid, hashed):
            counts["skipped"] += 1
        else:
            pending.append((unit, hashed))

    if not pending:
        return counts
    workers = min(args.workers, len(pending))
    next_unit = iter(pending)
    halted = Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        active = {}
        while active or not halted.is_set():
            while len(active) < workers and not halted.is_set():
                work = next(next_unit, None)
                if work is None:
                    break
                unit, hashed = work
                future = executor.submit(
                    run_unit, unit, hashed, args, url, args.model, key, instruction, options, halted,
                )
                active[future] = unit["id"]
            if not active:
                break
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                uid = active.pop(future)
                try:
                    status = future.result()
                    counts[status] = counts.get(status, 0) + 1
                except Exception:
                    counts["error"] += 1
                    print(f"Could not checkpoint unit {uid}.", file=sys.stderr)
    if halted.is_set():
        counts["stopped_on_oom"] = True
        counts["pending"] = counts.get("pending", 0) + sum(1 for _ in next_unit)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", required=True, type=Path, help="UTF-8 JSONL with id, text, and optional image.")
    parser.add_argument("--instruction", required=True, type=Path, help="Trusted UTF-8 system instruction.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for per-unit checkpoints.")
    parser.add_argument("--assets", type=Path, help="Relative image root, defaulting to the units file directory.")
    parser.add_argument("--request-options", type=Path, help="Optional JSON object with provider request options.")
    parser.add_argument("--base-url", default=os.getenv("OCR_BATCH_BASE_URL"), help="OpenAI-compatible API root, e.g. a local server's /v1.")
    parser.add_argument("--model", default=os.getenv("OCR_BATCH_MODEL"), help="Model passed to the configured provider.")
    parser.add_argument("--workers", type=int, default=4, metavar="N",
                        help="Positive maximum of concurrent requests (default: 4).")
    parser.add_argument("--pool-id", help="Shared local dispatcher name for aliases of one GPU service.")
    parser.add_argument("--attempts", type=int, default=3, choices=range(1, 7), metavar="1..6")
    parser.add_argument("--timeout", type=int, default=120, choices=range(1, 901), metavar="1..900", help="Timeout per attempt in seconds.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without issuing requests or creating output.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer.")
    try:
        try:
            instruction = args.instruction.read_text(encoding="utf-8-sig")
        except (OSError, ValueError):
            raise ValueError("Cannot read instruction as UTF-8 text.") from None
        if not instruction.strip():
            raise ValueError("Instruction is empty.")
        options = json_file(args.request_options, "request options") if args.request_options else {}
        if not isinstance(options, dict) or {"model", "messages", "stream"} & options.keys():
            raise ValueError("Request options must be a JSON object without model, messages, or stream.")
        try:
            encode(options)
        except (ValueError, UnicodeError):
            raise ValueError("Request options must contain finite, UTF-8 encodable JSON values.") from None
        if options.get("n", 1) != 1:
            raise ValueError("Request options must request a single completion per unit.")
        if args.pool_id is not None and not ID.fullmatch(args.pool_id):
            raise ValueError("Pool ID must be 1–128 ASCII letters, numbers, underscores, or hyphens, beginning with a letter or number.")
        units = load_units(args.units, (args.assets or args.units.parent).resolve())
        if args.dry_run:
            print(json.dumps({"dry_run": True, "units": len(units), "image_units": sum("image_path" in u for u in units)}))
            return 0
        if not args.base_url or not args.model or not args.model.strip():
            raise ValueError("Set OCR_BATCH_BASE_URL and OCR_BATCH_MODEL or pass --base-url and --model.")
        url = endpoint(args.base_url)
        key = os.getenv("OCR_BATCH_API_KEY", "").strip()
    except ValueError as exc:
        parser.error(str(exc))
    except OSError:
        parser.error("Cannot access input assets.")
    try:
        with dispatcher_lease(url, args.pool_id):
            args.out_dir.mkdir(parents=True, exist_ok=True)
            counts = dispatch(units, args, url, key, instruction, options)
    except DispatcherBusy:
        parser.exit(1, "Another local dispatcher is already using this endpoint or pool. Wait for it to finish.\n")
    except OSError:
        parser.exit(1, "Cannot acquire the local dispatcher lease or create the output directory.\n")
    print(json.dumps(counts))
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

