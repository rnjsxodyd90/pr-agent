"""Standalone GitLab polling server - a transport alternative to webhooks.

Reuses the webhook server's logic read-only (``_perform_commands_gitlab``,
``is_bot_user``, ``handle_ask_line`` from pr_agent.servers.gitlab_webhook)
and dispatches comments to PRAgent directly, so PR-Agent behaves
identically no matter how events arrive. Polling only *transports* events.

Run directly (see the ``gitlab_polling`` Docker target):

    python pr_agent/servers/gitlab_polling.py

Multiple instances may be started (e.g. several workers or replicas): only
one holds the file lock under ``polling_data_dir`` at a time, the rest
stand by and take over if the holder exits.

Processed-comment deduplication is stored in GitLab itself: a comment that
PR-Agent picked up carries the bot's ``eyes`` reaction (added via the
notify callback), and a successfully processed one additionally carries
``white_check_mark``. A comment that failed carries only ``eyes`` and is
retried a bounded number of times; deleting the ``eyes`` reaction on the MR
re-queues it. Because the marker lives on the comment, a comment delivered
via webhook is never re-delivered by the poller and vice versa.
"""

import asyncio
import copy
import errno
import fcntl
import json
import os
import signal
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from urllib.parse import quote

import gitlab
import uvicorn
from starlette_context import request_cycle_context

from pr_agent.agent.command_registry import command_takes_comment_id, resolve_command
from pr_agent.agent.pr_agent import PRAgent
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.run_details import command_failed, init_run_details
from pr_agent.algo.setting_utils import _as_bool_setting, _as_ssl_verify_setting
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.request_timeout import get_http_request_timeout
from pr_agent.git_providers.utils import apply_repo_settings
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.servers.gitlab_webhook import (
    _perform_commands_gitlab,
    handle_ask_line,
    handle_file_question,
    is_bot_user,
    revoke_auto_approval_on_push,
)
from pr_agent.servers.utils import is_ask_command_comment

setup_logger(fmt=LoggingFormat.JSON, level=get_settings().get("CONFIG.LOG_LEVEL", "DEBUG"))

_EYES_EMOJI = "eyes"  # added by PR-Agent itself when a command starts (notify callback)
_DONE_EMOJI = "white_check_mark"  # added by the poller after successful processing
_NOTES_PAGE_SIZE = 100
_RETRY_WITHOUT_EYES = -1  # Exhausted and never acknowledged; distinct from an exhausted, marked failure.

# The state dir may live on a network mount (the App Service /home share), where a
# rename(2) issued right after a create can transiently fail on the SMB client before
# giving up with a fresh unique tmp name.
_SAVE_RETRY_ERRNOS = frozenset({errno.ENOENT, errno.EACCES, errno.EBUSY, errno.EXDEV})
_SAVE_RETRY_ATTEMPTS = 3
_SAVE_RETRY_BACKOFF_SECS = 0.5


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _parse_ts(value) -> datetime | None:
    """Parse a GitLab API timestamp into an aware datetime; None when missing/unparseable."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (ValueError, TypeError):
        return None


def _project_slug(project_path: str) -> str:
    # Keep slashes distinct from literal underscores so different projects cannot share state.
    return quote(project_path, safe="")


def _state_path(data_dir: str, project_path: str) -> str:
    return os.path.join(data_dir, f"{_project_slug(project_path)}.state.json")


def _polling_projects() -> list[str]:
    """Projects to poll, from gitlab.polling_projects."""
    projects = get_settings().get("gitlab.polling_projects", []) or []
    if isinstance(projects, str):
        projects = [projects]
    return [p.strip() for p in projects if isinstance(p, str) and p.strip()]


def _load_json_state(path: str) -> dict:
    """Load a JSON state file; empty dict when missing/corrupt/not an object."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_json_state(path: str, state: dict) -> None:
    """Persist a JSON state file atomically (tmp file + os.replace).

    On network mounts (e.g. the App Service /home SMB share) a rename issued
    right after a create can transiently fail because the just-closed tmp
    handle is still in the client's deferred-close window; the client reports
    it as ENOENT even though the file exists. Retry a few times with a fresh
    unique tmp name (reusing the same tmp path can itself hit a stale
    delete-pending state on SMB) before giving up and re-raising.
    """
    parent_dir = os.path.dirname(path)
    for attempt in range(1, _SAVE_RETRY_ATTEMPTS + 1):
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
            return
        except OSError as e:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if e.errno not in _SAVE_RETRY_ERRNOS or attempt == _SAVE_RETRY_ATTEMPTS:
                raise
            time.sleep(_SAVE_RETRY_BACKOFF_SECS * attempt)


def _try_acquire_lock(lock_path: str):
    """Take an exclusive non-blocking flock; return the open file holding it, or None.

    The caller must keep the returned file object open for the lock to remain
    held; closing it (or process exit) releases the lock.
    """
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    fd = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fd.close()
        return None
    fd.seek(0)
    fd.truncate()
    fd.write(str(os.getpid()))
    fd.flush()
    return fd


# ---------------------------------------------------------------------------
# Webhook-payload probes (feed the webhook server's own helpers)
# ---------------------------------------------------------------------------

def _is_bot(obj) -> bool:
    """Bot detection via the webhook server's is_bot_user on a minimal probe."""
    author = getattr(obj, "author", None)
    if not isinstance(author, dict):
        author = {}
    return is_bot_user({"user": {"id": author.get("id"), "name": author.get("name", "")}})


def _resolve_draft(mr) -> bool:
    return bool(getattr(mr, "draft", None) or getattr(mr, "work_in_progress", False))


def _build_mr_payload(mr, project_path: str, sha: str | None) -> dict:
    """Webhook-shaped merge_request payload for the shared webhook helpers.

    Contains the fields consumed by should_process_pr_logic (called inside
    _perform_commands_gitlab) and is_bot_user.
    """
    author = getattr(mr, "author", None)
    if not isinstance(author, dict):
        author = {}
    return {
        "object_kind": "merge_request",
        "user": {
            "username": author.get("username", "") or "",
            "name": author.get("name", "") or "",
        },
        "project": {"path_with_namespace": project_path},
        "object_attributes": {
            "iid": mr.iid,
            "title": getattr(mr, "title", "") or "",
            "source_branch": getattr(mr, "source_branch", "") or "",
            "target_branch": getattr(mr, "target_branch", "") or "",
            "draft": _resolve_draft(mr),
            "labels": [{"title": label} for label in (getattr(mr, "labels", None) or [])
                       if isinstance(label, str)],
            "url": getattr(mr, "web_url", "") or "",
            "last_commit": {"id": sha} if sha else {},
        },
    }


def _ask_diff_body(body: str, note, mr_url: str) -> list[str] | str:
    """Rewrite a DiffNote /ask through the webhook's whole-file and line handlers."""
    probe = {"object_attributes": {
        "id": getattr(note, "id", None),
        "url": getattr(note, "url", None),
        "position": getattr(note, "position", None),
        "discussion_id": getattr(note, "discussion_id", None),
    }}
    return handle_file_question(body, probe, mr_url) or handle_ask_line(body, probe)


# ---------------------------------------------------------------------------
# Pure decision helpers (unit-tested without any GitLab objects)
# ---------------------------------------------------------------------------

def _decide_mr_event(prev: dict | None, entry: dict, *, bot: bool, initialized: bool) -> str | None:
    """Map an MR's state transition to an event kind.

    Pure: returns one of "open", "push", "draft_ready" or None. ``entry`` is
    the state the caller persists for the MR regardless of the decision, so a
    skipped MR is never re-evaluated every cycle.

    - First-ever poll cycle (not initialized): record everything, fire nothing.
    - Newly seen MR (including reopened ones): "open", unless bot/no-sha. The shared
      dispatcher applies the configured draft gate, including feedback for new draft MRs.
    - Was draft, now ready: "draft_ready".
    - Head SHA changed: "push".
    - Bot-authored MRs never fire, including later transitions.
    """
    if bot:
        return None
    if prev is None:
        if not initialized or not entry["sha"]:
            return None
        return "open"
    if not entry["draft"] and prev.get("draft"):
        return "draft_ready"
    prev_sha = prev.get("sha")
    if entry["sha"] and prev_sha and entry["sha"] != prev_sha:
        # Draft pushes still reach the shared dispatcher, which applies feedback_on_draft_pr.
        return "push"
    return None


def _should_deliver_note(body: str, created_at: datetime | None, own_emojis: set,
                         cursor: datetime, retries_left: int, tracked: bool = False) -> bool:
    """Decide whether a comment should be (re-)delivered to the agent.

    New ``/``-prefixed comments must meet the cursor; tracked retries and manual
    re-queues can be older. ``white_check_mark`` marks success, while ``eyes``
    permits automatic delivery only with retry budget remaining.
    """
    if not body or not body.strip().startswith("/") or created_at is None:
        return False
    if _DONE_EMOJI in own_emojis:
        return False
    if retries_left == _RETRY_WITHOUT_EYES and _EYES_EMOJI not in own_emojis:
        return False
    if _EYES_EMOJI in own_emojis:
        # A newer comment advances the cursor but must not cancel an older pending retry.
        return retries_left > 0
    # A tracked, exhausted comment can be manually re-queued by removing its eyes reaction.
    return created_at >= cursor or tracked


# ---------------------------------------------------------------------------
# GitLab API helpers (all blocking; called via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _own_emoji_names(note, our_user_id) -> set:
    """Emoji names our bot user awarded on a note."""
    names = set()
    try:
        for award in note.awardemojis.list(get_all=True):
            user = getattr(award, "user", None)
            uid = user.get("id") if isinstance(user, dict) else getattr(user, "id", None)
            if uid == our_user_id:
                names.add(getattr(award, "name", ""))
    except Exception:
        # Unknown markers are not proof that a command was never processed.
        get_logger().exception(f"Failed to fetch award emojis for note {note.id}")
        raise
    return names


def _add_award(note, name: str) -> None:
    try:
        note.awardemojis.create({"name": name})
    except Exception as e:
        get_logger().warning(f"Failed to add '{name}' reaction to note {note.id}: {e}")


def _get_mr_head_sha(mr, project) -> str | None:
    """Head SHA of an MR, fetching the full MR when the list endpoint omitted it."""
    sha = getattr(mr, "sha", None)
    if sha:
        return sha
    full_mr = project.mergerequests.get(mr.iid)
    return getattr(full_mr, "sha", None) or None


def _list_mr_notes(mr) -> list:
    """Return every root, threaded and diff note with its award-emoji manager.

    The Notes API omits DiscussionNote entries, while each Discussions API item includes
    all of its notes. Lazy note objects supply the public emoji manager without another GET.
    """
    discussions = mr.discussions.list(per_page=_NOTES_PAGE_SIZE, get_all=True)
    notes = []
    for discussion in discussions:
        for attributes in discussion.attributes.get("notes", []):
            attributes = {
                **attributes,
                "discussion_id": attributes.get("discussion_id") or discussion.id,
            }
            note = SimpleNamespace(**attributes)
            note.awardemojis = mr.notes.get(note.id, lazy=True).awardemojis
            notes.append(note)
    return notes


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


@contextmanager
def _request_settings_context():
    """Reset starlette-context even when dispatch raises through request_cycle_context."""
    error = None
    with request_cycle_context({"settings": copy.deepcopy(global_settings)}):
        try:
            yield
        except BaseException as exc:
            error = exc
    if error is not None:
        raise error


async def _dispatch_mr_event(kind: str | None, mr, project_path: str, sha: str | None,
                             sha_changed: bool = False, previous_sha: str | None = None,
                             target_changed: bool = False, previous_target_branch: str | None = None) -> None:
    """Revoke stale approval and run auto-review commands for a detected MR transition.

    Uses the webhook server's own _perform_commands_gitlab (which applies
    repo settings, honors disable_auto_feedback, and re-checks the ignore
    filters via should_process_pr_logic). Mirrors the webhook route's
    merge_request branch: open/reopen and a draft-ready MR without draft
    feedback run gitlab.pr_commands; a draft-ready MR whose drafts already
    get feedback only runs the push half of the change; a head-SHA change
    runs gitlab.push_commands only when push triggers are enabled. Each
    event is handled in a fresh settings context so repo-specific overrides
    never leak into the next event (same as the webhook's per-request
    isolation).
    """
    url = getattr(mr, "web_url", "") or ""
    data = _build_mr_payload(mr, project_path, sha)
    if sha_changed or target_changed:
        # Match the webhook: revoke approval before command or draft gates can skip the update.
        data["object_attributes"]["action"] = "update"
        if sha_changed:
            data["object_attributes"]["oldrev"] = previous_sha
        if target_changed:
            data["changes"] = {"target_branch": {
                "previous": previous_target_branch,
                "current": getattr(mr, "target_branch", "") or "",
            }}
    log_context = {"server_type": "gitlab_poller", "project": project_path,
                   "action": kind or "update", "event": "merge_request", "api_url": url}
    with _request_settings_context():
        if sha_changed or target_changed:
            revoke_auto_approval_on_push(data)
        if kind is None:
            # Updates that only need approval revocation, including pushes on bot-authored MRs, run no commands.
            return
        apply_repo_settings(url)
        if kind == "push":
            if not get_settings().get("gitlab.push_commands", {}) or \
                    not _as_bool_setting(get_settings().get("gitlab.handle_push_trigger", False)):
                get_logger().info("Push event, but no push commands found or push trigger is disabled")
                return
            await _perform_commands_gitlab("push_commands", PRAgent(), url, log_context, data)
        elif kind == "draft_ready" and _as_bool_setting(get_settings().get("gitlab.feedback_on_draft_pr", False)):
            # Webhook parity: when drafts already get feedback, a draft-ready update only
            # runs the push half of the change (see gitlab_webhook's is_draft_ready branch).
            if sha_changed and get_settings().get("gitlab.push_commands", {}) and \
                    _as_bool_setting(get_settings().get("gitlab.handle_push_trigger", False)):
                get_logger().debug(f"A push event has been received: {url}")
                await _perform_commands_gitlab("push_commands", PRAgent(), url, log_context, data)
        else:  # "open" and a draft-ready MR without draft feedback behave like an opened MR
            await _perform_commands_gitlab("pr_commands", PRAgent(), url, log_context, data)


@dataclass(frozen=True)
class _CommandResult:
    success: bool | None
    eyes_added: bool = False


async def _dispatch_command_comment(mr, note, project_path: str) -> _CommandResult:
    """Return command success (None when skipped) and whether its start reaction was added.

    Mirrors the webhook server's note branch: the comment-id binding for
    /review and /improve, the DiffNote /ask -> /ask_line rewrite, the
    eyes-reaction notify callback, and the honest success verdict (a tool
    that failed internally must not tick the comment).
    """
    url = getattr(mr, "web_url", "") or ""
    body = getattr(note, "body", "") or ""
    note_type = getattr(note, "type", None)
    discussion_id = getattr(note, "discussion_id", None)
    command = body.split(maxsplit=1)[0].lower() if isinstance(body, str) and body.strip() else ""
    if (discussion_id and command_takes_comment_id(command) and (
            not note_type or (note_type == "DiscussionNote" and command in ("/ask", "/ask_question")))):
        body = f"{body} --comment_id={discussion_id}"
    author = getattr(note, "author", None)
    sender_id = author.get("id") if isinstance(author, dict) else None
    sender = author.get("username", "unknown") if isinstance(author, dict) else "unknown"
    log_context = {"server_type": "gitlab_poller", "project": project_path,
                   "action": body, "event": "comment", "api_url": url, "sender": sender}
    with _request_settings_context():
        if note_type == "DiffNote" and is_ask_command_comment(body):
            body = _ask_diff_body(body, note, url)
        provider = await asyncio.to_thread(get_git_provider_with_context, pr_url=url)
        # Comment commands can pass arbitrary arguments, so sibling-repo context is
        # authorized against the commenter (the command actor), same as the webhook.
        if isinstance(sender_id, int) and sender_id and hasattr(provider, "set_command_actor"):
            provider.set_command_actor(sender_id)
        with get_logger().contextualize(**log_context):
            # A fresh collector, so the verdict below can only come from this command.
            init_run_details()
            dispatched = False
            eyes_added = False

            def notify_start_reaction():
                nonlocal dispatched, eyes_added
                dispatched = True
                eyes_added = provider.add_eyes_reaction(note.id) is not None

            result = await PRAgent().handle_request(url, body, notify=notify_start_reaction)
            if result is RequestOutcome.SKIPPED or (not dispatched and resolve_command(command) is None):
                return _CommandResult(None, eyes_added)
            # `propagate_tool_errors` is off, so a tool that failed internally still
            # returns normally; reading that as success would tick a comment whose
            # command never produced output.
            return _CommandResult(bool(result) and not command_failed(), eyes_added)


# ---------------------------------------------------------------------------
# Polling core
# ---------------------------------------------------------------------------

async def _poll_project(gl, project_path: str, data_dir: str, our_user_id,
                        retry_budget: dict, max_retries: int) -> None:
    """Run one poll cycle for a single project."""
    max_retries = max(0, max_retries)
    state_file = _state_path(data_dir, project_path)
    state = _load_json_state(state_file)
    initialized = bool(state.get("initialized"))
    cycle_cursor = _parse_ts(state.get("notes_cursor")) or _now_utc()
    new_cursor = cycle_cursor
    mrs_state = state.get("mrs")
    if not isinstance(mrs_state, dict):
        mrs_state = {}

    project_prefix = f"{project_path}:"
    for key in [key for key in retry_budget if key.startswith(project_prefix)]:
        retry_budget.pop(key)
    saved_retries = state.get("comment_retries", {})
    if isinstance(saved_retries, dict):
        retry_budget.update({
            key: value for key, value in saved_retries.items()
            if isinstance(key, str) and key.startswith(project_prefix)
            and isinstance(value, int) and not isinstance(value, bool) and value >= _RETRY_WITHOUT_EYES
        })

    project = await asyncio.to_thread(gl.projects.get, project_path)
    open_mrs = await asyncio.to_thread(project.mergerequests.list, state="opened", get_all=True)

    def _persist() -> None:
        # Keep the project cursor behind until every open MR can retain its own scan progress.
        has_recovery_state = all(
            any(_parse_ts(entry.get(key)) for key in ("notes_updated_at", "notes_scanned_at", "notes_retry_cursor"))
            for entry in new_mrs_state.values()
        )
        persisted_cursor = new_cursor if len(new_mrs_state) == len(open_mrs) and has_recovery_state else cycle_cursor
        _save_json_state(state_file, {
            "initialized": True,
            "notes_cursor": persisted_cursor.isoformat(),
            "mrs": new_mrs_state,
            "comment_retries": {
                key: value for key, value in retry_budget.items() if key.startswith(project_prefix)
            },
        })

    def _preserve_note_retry_cursor(iid, prev_updated, scan_cursor):
        if (iid in new_mrs_state and scan_cursor is None and prev_updated is None
                and _parse_ts(new_mrs_state[iid].get("notes_retry_cursor")) is None):
            # Keep the oldest recovery cursor throughout an outage; later failures must not skip unseen notes.
            new_mrs_state[iid]["notes_retry_cursor"] = cycle_cursor.isoformat()
            _persist()

    # --- MR pass: auto-review for opened/pushed/readied MRs ---
    new_mrs_state = {}
    for mr in open_mrs:
        iid = str(mr.iid)
        prev = mrs_state.get(iid)
        if not isinstance(prev, dict):
            prev = None
        try:
            sha = await asyncio.to_thread(_get_mr_head_sha, mr, project)
        except Exception as e:
            get_logger().warning(f"Failed to resolve head SHA for MR {mr.web_url}: {e}")
            sha = None
        entry = {
            "sha": sha or (prev or {}).get("sha"),
            "draft": _resolve_draft(mr),
            "target_branch": getattr(mr, "target_branch", "") or "",
            "updated_at": getattr(mr, "updated_at", None),
            "notes_updated_at": (prev or {}).get("notes_updated_at"),
            "notes_scanned_at": (prev or {}).get("notes_scanned_at"),
            "notes_scanned_ids": (prev or {}).get("notes_scanned_ids", []),
            "notes_retry_cursor": (prev or {}).get("notes_retry_cursor"),
        }
        bot = _is_bot(mr)
        kind = _decide_mr_event(prev, entry, bot=bot, initialized=initialized)
        if prev is None and initialized and not bot and not entry["sha"]:
            # Do not mark a new MR as seen until its pending open event can run.
            continue
        prev_sha = (prev or {}).get("sha")
        previous_target = (prev or {}).get("target_branch")
        target_changed = bool(previous_target and entry["target_branch"] != previous_target)
        sha_changed = bool(entry["sha"] and prev_sha and entry["sha"] != prev_sha)
        if kind or sha_changed or target_changed:
            get_logger().info(f"Polled MR transition '{kind or 'update'}' for {mr.web_url}")
            try:
                await _dispatch_mr_event(
                    kind, mr, project_path, entry["sha"], sha_changed=sha_changed, previous_sha=prev_sha,
                    target_changed=target_changed, previous_target_branch=previous_target,
                )
            except Exception as e:
                get_logger().exception(f"Failed to dispatch {kind or 'update'} event for MR {mr.web_url}: {e}")
                # Keep the previous transition so the next cycle retries the same event kind.
                if prev is not None:
                    new_mrs_state[iid] = prev
                continue
        new_mrs_state[iid] = entry  # closed MRs vanish from open_mrs and are pruned here
    if not initialized:
        get_logger().info(f"First poll cycle for '{project_path}': recorded {len(new_mrs_state)} "
                          f"open MRs without triggering reviews")
    _persist()

    # --- Comment pass: deliver new command comments ---
    for mr in open_mrs:
        iid = str(mr.iid)
        prev = mrs_state.get(iid) or {}
        prev_updated = _parse_ts(prev.get("notes_updated_at"))
        scan_cursor = _parse_ts(prev.get("notes_scanned_at"))
        retry_cursor = _parse_ts(prev.get("notes_retry_cursor"))
        saved_scan_ids = prev.get("notes_scanned_ids", [])
        scan_ids = {str(note_id) for note_id in saved_scan_ids} if isinstance(saved_scan_ids, list) else set()
        # Prefer this MR's last successful scan. The project cursor remains the migration and recovery fallback.
        note_cursor = scan_cursor or retry_cursor or (min(cycle_cursor, prev_updated) if prev_updated else cycle_cursor)
        try:
            notes = await asyncio.to_thread(_list_mr_notes, mr)
        except Exception as e:
            get_logger().exception(f"Failed to fetch notes for MR {mr.web_url}: {e}")
            _preserve_note_retry_cursor(iid, prev_updated, scan_cursor)
            continue

        for note in notes:
            created = _parse_ts(getattr(note, "created_at", None))
            if created and created > new_cursor:
                new_cursor = created

        candidates = []
        for note in notes:
            body = getattr(note, "body", "") or ""
            created = _parse_ts(getattr(note, "created_at", None))
            retry_id = f"{project_path}:{iid}:{note.id}"
            tracked = retry_id in retry_budget
            scanned_at_cursor = created == scan_cursor and str(note.id) in scan_ids
            if (not body.strip().startswith("/") or created is None or _is_bot(note)
                    or (created < note_cursor or scanned_at_cursor) and not tracked):
                # Never fetch award emojis for comments that can never qualify.
                if retry_budget.get(retry_id, 0) > 0:
                    retry_budget.pop(retry_id, None)
                continue
            try:
                own_emojis = await asyncio.to_thread(_own_emoji_names, note, our_user_id)
            except Exception:
                _preserve_note_retry_cursor(iid, prev_updated, scan_cursor)
                raise
            if tracked and retry_budget.get(retry_id) == _RETRY_WITHOUT_EYES and _EYES_EMOJI in own_emojis:
                # A concurrent transport may have added the marker after the failed attempt.
                retry_budget[retry_id] = 0
            if initialized and _should_deliver_note(body, created, own_emojis, note_cursor,
                                                     retry_budget.get(retry_id, 0), tracked=tracked):
                candidates.append((created, note, retry_id, own_emojis))
            elif _DONE_EMOJI in own_emojis:
                retry_budget.pop(retry_id, None)

        for _created, note, retry_id, own_emojis in sorted(candidates, key=lambda c: c[0]):
            retrying = retry_budget.get(retry_id, 0) > 0
            if retrying:
                retry_budget[retry_id] -= 1
                get_logger().info(f"Retrying failed command comment {note.id} on MR {mr.web_url}")
            try:
                result = await _dispatch_command_comment(mr, note, project_path)
            except Exception as e:
                get_logger().exception(f"Failed to dispatch command comment {note.id} on MR {mr.web_url}: {e}")
                result = _CommandResult(False)
            success = result.success
            if success is None:
                retry_budget.pop(retry_id, None)
                continue
            if success:
                retry_budget.pop(retry_id, None)
                await asyncio.to_thread(_add_award, note, _DONE_EMOJI)
            else:
                if not retrying:
                    retry_budget[retry_id] = max_retries
                remaining = retry_budget.get(retry_id, 0)
                if remaining == 0 and not result.eyes_added and _EYES_EMOJI not in own_emojis:
                    retry_budget[retry_id] = _RETRY_WITHOUT_EYES
                get_logger().warning(f"Command comment {note.id} on MR {mr.web_url} failed; "
                                     f"{remaining} retries remaining. Remove the 'eyes' reaction to re-queue it.")
        if iid in new_mrs_state:
            dated_notes = [
                (created, note) for note in notes
                if (created := _parse_ts(getattr(note, "created_at", None))) is not None
            ]
            if dated_notes:
                latest = max(created for created, _note in dated_notes)
                latest_ids = {str(note.id) for created, note in dated_notes if created == latest}
                if scan_cursor is None or latest > scan_cursor:
                    new_mrs_state[iid]["notes_scanned_at"] = latest.isoformat()
                    new_mrs_state[iid]["notes_scanned_ids"] = sorted(latest_ids)
                elif latest == scan_cursor:
                    new_mrs_state[iid]["notes_scanned_ids"] = sorted(scan_ids | latest_ids)
            new_mrs_state[iid]["notes_updated_at"] = getattr(mr, "updated_at", None)
        # Preserve each MR's retry budget and cursor before another MR can abort the cycle.
        _persist()


async def polling_loop() -> None:
    projects = _polling_projects()
    if not projects:
        raise ValueError("Set gitlab.polling_projects to enable polling")
    gitlab_url = get_settings().get("GITLAB.URL")
    token = get_settings().get("GITLAB.PERSONAL_ACCESS_TOKEN")
    if not gitlab_url or not token:
        raise ValueError("GITLAB.URL and GITLAB.PERSONAL_ACCESS_TOKEN are required for polling")
    get_settings().config.git_provider = "gitlab"
    poll_interval = int(get_settings().get("gitlab.polling_interval", 30))
    data_dir = get_settings().get("gitlab.polling_data_dir", "/var/lib/pr-agent-poller")
    max_retries = int(get_settings().get("gitlab.polling_max_comment_retries", 2))

    auth_method = get_settings().get("GITLAB.AUTH_TYPE", "oauth_token")
    if auth_method not in ("oauth_token", "private_token"):
        raise ValueError(
            f"Unsupported GITLAB.AUTH_TYPE: '{auth_method}'. Must be 'oauth_token' or 'private_token'."
        )
    ssl_verify = _as_ssl_verify_setting(get_settings().get("GITLAB.SSL_VERIFY", True))
    credentials = {"oauth_token": token} if auth_method == "oauth_token" else {"private_token": token}
    gl = gitlab.Gitlab(
        url=gitlab_url, ssl_verify=ssl_verify, timeout=get_http_request_timeout(), **credentials
    )
    await asyncio.to_thread(gl.auth)
    our_user_id = gl.user.id

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # pragma: no cover - non-Unix platforms
            pass

    lock_path = os.path.join(data_dir, "gitlab_polling.lock")
    lock_fd = None
    retry_budget: dict[str, int] = {}
    get_logger().info(f"Starting GitLab polling for projects {projects} (interval {poll_interval}s, "
                      f"state dir {data_dir})")
    try:
        while not stop.is_set():
            if lock_fd is None:
                lock_fd = _try_acquire_lock(lock_path)
                if lock_fd is None:
                    get_logger().info("Another process holds the polling lock; standing by")
                else:
                    get_logger().info(f"Acquired the polling lock (pid {os.getpid()}); active poller")
            if lock_fd is not None:
                for project_path in projects:
                    if stop.is_set():
                        break
                    try:
                        await _poll_project(gl, project_path, data_dir, our_user_id,
                                            retry_budget, max_retries)
                    except Exception as e:
                        get_logger().exception(f"Polling cycle failed for project '{project_path}': {e}")
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_interval)
            except TimeoutError:
                pass
    finally:
        if lock_fd is not None:
            lock_fd.close()
    get_logger().info("GitLab polling stopped")


async def _health_app(scope, receive, send):
    """Minimal ASGI health endpoint: GET / -> {"status": "ok"}."""
    if scope["type"] != "http":
        return
    await receive()
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [[b"content-type", b"application/json"]],
    })
    await send({
        "type": "http.response.body",
        "body": b'{"status": "ok"}',
    })


def start_health_server(host: str = "0.0.0.0", port: int | None = None) -> None:
    """Start a lightweight HTTP health endpoint in a daemon thread.

    Provides GET / -> 200 OK {"status": "ok"} for health checks. The poller
    has no HTTP surface of its own.
    """
    port = port if port is not None else int(os.environ.get("PORT") or 3000)
    config = uvicorn.Config(_health_app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()


if __name__ == "__main__":
    start_health_server()
    asyncio.run(polling_loop())
