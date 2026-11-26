import html as html_lib
import io
import json
import os
import re
import shutil
import tempfile
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import imageio_ffmpeg
import instaloader
import requests
import yt_dlp
from PIL import Image

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.tiff', '.bmp', '.jfif', '.heic', '.avif', '.gif'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.webm', '.mkv', '.m4v', '.flv'}
MAX_MEDIA_BYTES = 200 * 1024 * 1024  # 200 MB

BROWSER_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/124.0.0.0 Safari/537.36'
    ),
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
}


class _HtmlMediaParser(HTMLParser):
    """Extracts OpenGraph/Twitter media meta tags and video/image elements from HTML."""

    def __init__(self):
        super().__init__()
        self.meta_videos: List[str] = []
        self.meta_images: List[str] = []
        self.video_srcs: List[str] = []
        self.img_srcs: List[Tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = {k.lower(): (v or '').strip() for k, v in attrs if k}
        tag = tag.lower()

        if tag == 'meta':
            key = (attr_map.get('property') or attr_map.get('name') or '').lower()
            content = attr_map.get('content', '')
            if not content:
                return
            if key in ('og:video:secure_url', 'og:video:url', 'og:video', 'twitter:player:stream'):
                self.meta_videos.append(content)
            elif key in ('og:image:secure_url', 'og:image:url', 'og:image', 'twitter:image:src', 'twitter:image'):
                self.meta_images.append(content)
        elif tag in ('video', 'source'):
            src = attr_map.get('src', '')
            if src:
                self.video_srcs.append(src)
        elif tag == 'img':
            src = attr_map.get('src') or attr_map.get('data-src') or ''
            cls = attr_map.get('class', '')
            if src:
                self.img_srcs.append((src, cls))


def normalize_url(raw_url: str) -> str:
    """Normalizes user input into a valid http(s) URL."""
    url = (raw_url or '').strip()
    if not url:
        raise ValueError("Empty URL.")
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', url):
        url = f'https://{url}'
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f"Invalid URL format: {raw_url}")
    return url


def _try_decode_image(raw_bytes: bytes) -> Optional[Image.Image]:
    """Attempts to decode raw bytes into an RGB PIL Image."""
    if not raw_bytes:
        return None
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img.convert('RGB')
    except Exception:
        return None


def _looks_like_video_bytes(raw_bytes: bytes, content_type: str, url_path: str) -> bool:
    """Checks content-type, URL path extension, and common video magic headers."""
    if 'video' in (content_type or '').lower():
        return True
    if any(url_path.endswith(ext) for ext in VIDEO_EXTS):
        return True
    head = raw_bytes[:32]
    if len(head) >= 8 and head[4:8] == b'ftyp':
        return True
    if head.startswith(b'\x1a\x45\xdf\xa3'):  # WebM / MKV EBML header
        return True
    if head.startswith(b'RIFF') and len(head) >= 12 and head[8:12] == b'AVI ':
        return True
    return False


def _guess_video_suffix(url_path: str, content_type: str) -> str:
    for ext in VIDEO_EXTS:
        if url_path.endswith(ext):
            return ext
    ct = (content_type or '').lower()
    if 'webm' in ct:
        return '.webm'
    if 'quicktime' in ct:
        return '.mov'
    if 'x-matroska' in ct:
        return '.mkv'
    return '.mp4'


def _download_url_bytes(
    url: str,
    session: requests.Session,
    referer: Optional[str] = None,
    timeout: int = 15,
    max_bytes: int = MAX_MEDIA_BYTES,
) -> Tuple[bytes, str, str]:
    """Downloads URL content up to max_bytes and returns (bytes, content_type, final_url)."""
    headers = dict(BROWSER_HEADERS)
    if referer:
        headers['Referer'] = referer

    with session.get(url, headers=headers, timeout=timeout, allow_redirects=True, stream=True) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get('Content-Type', '').lower()
        chunks: List[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("Media exceeds 200 MB size limit.")
            chunks.append(chunk)
        return b''.join(chunks), content_type, resp.url


def _save_video_bytes(media_bytes: bytes, temp_dir: str, suffix: str = '.mp4') -> str:
    fd, path = tempfile.mkstemp(dir=temp_dir, suffix=suffix)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(media_bytes)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path


def _download_media_candidate(
    candidate_url: str,
    session: requests.Session,
    temp_dir: str,
    referer: Optional[str] = None,
    expect: Optional[str] = None,
) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Downloads a direct media URL and returns either (PIL.Image, None) or (None, video_path)."""
    raw_bytes, c_type, final_url = _download_url_bytes(candidate_url, session, referer=referer)
    url_path = urlparse(final_url).path.lower()

    if expect != 'video':
        img = _try_decode_image(raw_bytes)
        if img is not None:
            return img, None

    if expect != 'image' and _looks_like_video_bytes(raw_bytes, c_type, url_path):
        suffix = _guess_video_suffix(url_path, c_type)
        return None, _save_video_bytes(raw_bytes, temp_dir, suffix=suffix)

    # Last attempt for ambiguous bytes if expect was 'video'
    if expect == 'video' and len(raw_bytes) > 1024 and 'html' not in c_type:
        return None, _save_video_bytes(raw_bytes, temp_dir, suffix='.mp4')

    raise ValueError(f"Unsupported or non-media response ({c_type or 'unknown content-type'}).")


def _extract_instagram(
    url: str,
    session: requests.Session,
    temp_dir: str,
) -> Tuple[Optional[Image.Image], Optional[str], List[str]]:
    """Extracts image or video from public Instagram posts/reels via Instaloader and embed fallback."""
    errors: List[str] = []
    target_url = url

    # Resolve Instagram /share/ links to canonical /p/ or /reel/ URLs
    if '/share/' in urlparse(url).path:
        try:
            resp = session.get(url, headers=BROWSER_HEADERS, timeout=12, allow_redirects=True)
            if resp.url:
                target_url = resp.url
        except Exception as e:
            errors.append(f"Instagram share redirect failed: {e}")

    match = re.search(r'/(p|reel|reels|tv)/([A-Za-z0-9_-]+)', target_url)
    if not match:
        return None, None, errors

    shortcode = match.group(2)

    # Strategy A: Instaloader (fast-fail settings so Streamlit doesn't hang on 401/429)
    try:
        loader = instaloader.Instaloader(
            download_pictures=False,
            download_videos=False,
            download_video_thumbnails=False,
            save_metadata=False,
            sleep=False,
            quiet=True,
            max_connection_attempts=1,
            request_timeout=15.0,
            fatal_status_codes=[400, 401, 403, 404, 429],
        )
        post = instaloader.Post.from_shortcode(loader.context, shortcode)

        if post.is_video and post.video_url:
            img, vid = _download_media_candidate(
                post.video_url, session, temp_dir, referer='https://www.instagram.com/', expect='video'
            )
            return img, vid, errors

        if getattr(post, 'typename', '') == 'GraphSidecar':
            for node in post.get_sidecar_nodes():
                media_url = node.video_url if node.is_video else node.display_url
                if media_url:
                    img, vid = _download_media_candidate(
                        media_url,
                        session,
                        temp_dir,
                        referer='https://www.instagram.com/',
                        expect='video' if node.is_video else 'image',
                    )
                    return img, vid, errors

        if post.url:
            img, vid = _download_media_candidate(
                post.url, session, temp_dir, referer='https://www.instagram.com/', expect='image'
            )
            return img, vid, errors
    except Exception as e:
        errors.append(f"Instaloader: {e}")

    # Strategy B: Instagram public embed endpoint fallback (often works when GraphQL blocks cloud IPs)
    for embed_suffix in ('embed/captioned/', 'embed/'):
        embed_url = f"https://www.instagram.com/p/{shortcode}/{embed_suffix}"
        try:
            html_bytes, c_type, final_url = _download_url_bytes(
                embed_url, session, referer='https://www.instagram.com/', timeout=12
            )
            if 'html' not in c_type and b'<' not in html_bytes[:100]:
                continue
            html_text = html_bytes.decode('utf-8', errors='replace')

            # Look for embedded JSON video_url or display_url first
            for pattern, kind in (
                (r'"video_url"\s*:\s*"([^"]+)"', 'video'),
                (r'"display_url"\s*:\s*"([^"]+)"', 'image'),
            ):
                for raw_match in re.findall(pattern, html_text):
                    try:
                        media_url = json.loads(f'"{raw_match}"')
                    except Exception:
                        media_url = html_lib.unescape(raw_match.replace('\\/', '/'))
                    if media_url.startswith('http'):
                        try:
                            img, vid = _download_media_candidate(
                                media_url, session, temp_dir, referer=final_url, expect=kind
                            )
                            return img, vid, errors
                        except Exception:
                            continue

            parser = _HtmlMediaParser()
            parser.feed(html_text)
            candidates: List[Tuple[str, str]] = []
            for v_url in parser.meta_videos + parser.video_srcs:
                candidates.append((v_url, 'video'))
            for img_url, cls in parser.img_srcs:
                if 'EmbeddedMediaImage' in cls or 's150x150' not in img_url:
                    candidates.append((img_url, 'image'))
            for m_img in parser.meta_images:
                candidates.append((m_img, 'image'))

            for cand_url, kind in candidates:
                resolved = urljoin(final_url, html_lib.unescape(cand_url))
                if not resolved.startswith(('http://', 'https://')):
                    continue
                if any(skip in resolved.lower() for skip in ('sprite', 'favicon', 'rsrc.php', 'static.cdninstagram.com/rsrc')):
                    continue
                try:
                    img, vid = _download_media_candidate(resolved, session, temp_dir, referer=final_url, expect=kind)
                    return img, vid, errors
                except Exception:
                    continue
        except Exception as e:
            errors.append(f"Instagram embed ({embed_suffix}): {e}")

    return None, None, errors


def _unwrap_ytdlp_info(info: dict) -> dict:
    """Unwraps playlist/carousel yt-dlp info dicts to the first valid media entry."""
    if isinstance(info, dict) and 'entries' in info and info['entries']:
        for entry in info['entries']:
            if entry:
                return entry
    return info


def _resolve_ytdlp_filepath(ydl: yt_dlp.YoutubeDL, info: dict, temp_dir: str) -> Optional[str]:
    """Finds the actual downloaded file path produced by yt-dlp."""
    entry = _unwrap_ytdlp_info(info)
    if isinstance(entry, dict):
        requested = entry.get('requested_downloads') or []
        for item in requested:
            fp = item.get('filepath')
            if fp and os.path.exists(fp):
                return fp
        try:
            prep = ydl.prepare_filename(entry)
            if prep and os.path.exists(prep):
                return prep
        except Exception:
            pass

    # Fallback: pick the largest non-part file written into temp_dir
    candidates = []
    for name in os.listdir(temp_dir):
        full = os.path.join(temp_dir, name)
        if os.path.isfile(full) and not name.endswith(('.part', '.ytdl')):
            candidates.append(full)
    if candidates:
        candidates.sort(key=lambda p: os.path.getsize(p), reverse=True)
        return candidates[0]
    return None


def _run_ytdlp_attempt(
    url: str,
    temp_dir: str,
    ffmpeg_exe: Optional[str],
    extra_opts: Optional[dict] = None,
) -> Tuple[Optional[Image.Image], Optional[str]]:
    ydl_opts = {
        # Prefer single pre-merged MP4 (or video-only MP4) so OpenCV decodes cleanly without requiring audio muxing
        'format': 'best[ext=mp4][vcodec!=none]/best[vcodec!=none]/bestvideo[ext=mp4]/bestvideo/best',
        'outtmpl': os.path.join(temp_dir, 'media_%(id)s.%(ext)s'),
        'quiet': True,
        'no_warnings': True,
        'nocheckcertificate': True,
        'noplaylist': True,
        'playlist_items': '1',
        'socket_timeout': 20,
        'retries': 2,
        'max_filesize': MAX_MEDIA_BYTES,
        'http_headers': BROWSER_HEADERS,
    }
    if ffmpeg_exe:
        ydl_opts['ffmpeg_location'] = ffmpeg_exe
    if extra_opts:
        ydl_opts.update(extra_opts)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        file_path = _resolve_ytdlp_filepath(ydl, info, temp_dir)
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError("yt-dlp completed without producing a media file.")

        try:
            with Image.open(file_path) as check_img:
                check_img.verify()
            with Image.open(file_path) as loaded_img:
                return loaded_img.convert('RGB'), None
        except Exception:
            return None, file_path


def _extract_with_ytdlp(url: str, temp_dir: str) -> Tuple[Optional[Image.Image], Optional[str], List[str]]:
    """Extracts video/media using yt-dlp with YouTube client fallback for cloud environments."""
    errors: List[str] = []
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = None

    host = urlparse(url).netloc.lower()
    is_youtube = any(d in host for d in ('youtube.com', 'youtu.be'))

    attempts: List[Optional[dict]] = [None]
    if is_youtube:
        attempts.extend([
            {'extractor_args': {'youtube': {'player_client': ['android_vr', 'ios', 'tv']}}},
            {'extractor_args': {'youtube': {'player_client': ['android', 'mweb']}}},
        ])

    for extra_opts in attempts:
        try:
            img, vid = _run_ytdlp_attempt(url, temp_dir, ffmpeg_exe, extra_opts=extra_opts)
            if img is not None or vid is not None:
                return img, vid, errors
        except Exception as e:
            errors.append(f"yt-dlp: {e}")

    return None, None, errors


def _extract_from_http_or_html(
    url: str,
    session: requests.Session,
    temp_dir: str,
) -> Tuple[Optional[Image.Image], Optional[str], List[str]]:
    """Downloads direct media or parses OpenGraph/HTML media tags from public web pages."""
    errors: List[str] = []
    try:
        raw_bytes, c_type, final_url = _download_url_bytes(url, session, timeout=15)
    except Exception as e:
        errors.append(f"HTTP fetch: {e}")
        return None, None, errors

    url_path = urlparse(final_url).path.lower()

    img = _try_decode_image(raw_bytes)
    if img is not None:
        return img, None, errors

    if _looks_like_video_bytes(raw_bytes, c_type, url_path):
        suffix = _guess_video_suffix(url_path, c_type)
        return None, _save_video_bytes(raw_bytes, temp_dir, suffix=suffix), errors

    if 'html' in c_type or b'<html' in raw_bytes[:512].lower() or b'<!doctype html' in raw_bytes[:512].lower():
        try:
            html_text = raw_bytes.decode('utf-8', errors='replace')
            parser = _HtmlMediaParser()
            parser.feed(html_text)

            candidates: List[Tuple[str, Optional[str], bool]] = []
            for v_url in parser.meta_videos + parser.video_srcs:
                candidates.append((v_url, 'video', False))
            for i_url in parser.meta_images:
                candidates.append((i_url, 'image', False))
            for i_url, _ in parser.img_srcs[:10]:
                if not any(skip in i_url.lower() for skip in ('favicon', 'sprite', 'logo', 'icon', 'avatar')):
                    candidates.append((i_url, 'image', True))

            seen = set()
            for cand_url, kind, require_large_img in candidates:
                resolved = urljoin(final_url, html_lib.unescape(cand_url))
                if resolved in seen or not resolved.startswith(('http://', 'https://')):
                    continue
                seen.add(resolved)
                try:
                    img, vid = _download_media_candidate(resolved, session, temp_dir, referer=final_url, expect=kind)
                    if require_large_img and img is not None and (img.width < 150 or img.height < 150):
                        continue
                    return img, vid, errors
                except Exception:
                    continue

            errors.append("Webpage contained no directly downloadable image or video.")
        except Exception as e:
            errors.append(f"HTML parse: {e}")
    else:
        errors.append(f"Unsupported response content-type: {c_type or 'unknown'}")

    return None, None, errors


def _summarize_errors(errors: List[str]) -> str:
    joined = ' | '.join(errors).lower()
    if 'sign in to confirm' in joined or 'not a bot' in joined:
        return "YouTube blocked automated access from this server IP. Please download the video and upload it directly."
    if '401' in joined or 'login' in joined or 'rate' in joined or '429' in joined:
        return "The platform blocked unauthenticated access or rate-limited this request (try uploading the file directly)."
    if '403' in joined or 'forbidden' in joined:
        return "Access was forbidden (HTTP 403) by the host."
    if '404' in joined or 'not found' in joined:
        return "Media not found at this link (HTTP 404)."
    if 'timed out' in joined or 'timeout' in joined:
        return "Request timed out while fetching media from the link."
    if errors:
        # Strip noisy ANSI escape sequences from yt-dlp messages
        clean = re.sub(r'\x1b\[[0-9;]*m', '', errors[-1])
        return clean[:240]
    return "No supported image or video stream was found at the provided link."


def extract_media_from_url(raw_url: str) -> Dict[str, object]:
    """
    Extracts an image (PIL.Image) or video (local file path) from a social media or web URL.
    Caller must clean up `temp_dir` (if non-None) once video processing completes.
    """
    errors: List[str] = []
    try:
        clean_url = normalize_url(raw_url)
    except ValueError as e:
        return {
            'success': False,
            'media_type': None,
            'image': None,
            'video_path': None,
            'temp_dir': None,
            'error_detail': str(e),
            'errors': [str(e)],
        }

    temp_dir = tempfile.mkdtemp(prefix='df_media_')
    session = requests.Session()

    def _finish_image(img: Image.Image) -> Dict[str, object]:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return {
            'success': True,
            'media_type': 'image',
            'image': img,
            'video_path': None,
            'temp_dir': None,
            'error_detail': None,
            'errors': errors,
        }

    def _finish_video(video_path: str) -> Dict[str, object]:
        return {
            'success': True,
            'media_type': 'video',
            'image': None,
            'video_path': video_path,
            'temp_dir': temp_dir,
            'error_detail': None,
            'errors': errors,
        }

    try:
        parsed = urlparse(clean_url)
        url_path = parsed.path.lower()
        host = parsed.netloc.lower()

        # 1. Fast path for explicit direct image or video URLs (ignoring query strings)
        if any(url_path.endswith(ext) for ext in IMAGE_EXTS) or 'type=profile' in clean_url.lower():
            try:
                img, vid = _download_media_candidate(clean_url, session, temp_dir, expect='image')
                if img is not None:
                    return _finish_image(img)
            except Exception as e:
                errors.append(f"Direct image: {e}")

        if any(url_path.endswith(ext) for ext in VIDEO_EXTS):
            try:
                img, vid = _download_media_candidate(clean_url, session, temp_dir, expect='video')
                if vid is not None:
                    return _finish_video(vid)
            except Exception as e:
                errors.append(f"Direct video: {e}")

        # 2. Instagram extraction (Instaloader + embed fallback)
        if 'instagram.com' in host or 'instagr.am' in host:
            img, vid, ig_errors = _extract_instagram(clean_url, session, temp_dir)
            errors.extend(ig_errors)
            if img is not None:
                return _finish_image(img)
            if vid is not None:
                return _finish_video(vid)

        # 3. Universal yt-dlp extractor (YouTube, Shorts, TikTok, Facebook, X/Twitter, Reddit, etc.)
        img, vid, ydl_errors = _extract_with_ytdlp(clean_url, temp_dir)
        errors.extend(ydl_errors)
        if img is not None:
            return _finish_image(img)
        if vid is not None:
            return _finish_video(vid)

        # 4. Generic HTTP / HTML OpenGraph media extraction fallback
        img, vid, http_errors = _extract_from_http_or_html(clean_url, session, temp_dir)
        errors.extend(http_errors)
        if img is not None:
            return _finish_image(img)
        if vid is not None:
            return _finish_video(vid)

    finally:
        session.close()

    shutil.rmtree(temp_dir, ignore_errors=True)
    return {
        'success': False,
        'media_type': None,
        'image': None,
        'video_path': None,
        'temp_dir': None,
        'error_detail': _summarize_errors(errors),
        'errors': errors,
    }
