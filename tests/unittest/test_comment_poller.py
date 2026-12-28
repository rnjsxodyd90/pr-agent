"""Unit tests for the standalone GitLab polling server (transport layer).

The poller reuses the webhook server's helpers read-only
(_perform_commands_gitlab, is_bot_user) and needs no changes in
gitlab_webhook.py. These tests cover:
1. JSON state persistence (atomic write, corrupt-file tolerance)
2. Pure decision logic (MR transitions, note delivery, emoji dedup)
3. Payload probes feeding the webhook helpers (filters, bot detection)
4. Leader-lock behavior
5. Full poll-cycle integration with fake python-gitlab objects
6. Dispatch to PRAgent (auto-commands, command comments, eyes notify)

No real GitLab API access or FastAPI server is required.
"""

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_settings
from pr_agent.servers import gitlab_polling as gp
from pr_agent.servers.gitlab_webhook import handle_ask_line, is_bot_user, should_process_pr_logic
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

BOT_ID = 999
PROJECT = "group/proj"
MR_URL = f"https://gitlab.example.com/{PROJECT}/-/merge_requests/7"
PAST = "2026-07-27T09:00:00.000Z"
# prepare_command() output of the default gitlab pr_commands profile (see
# pr_agent/servers/utils.py): the dispatcher hands PRAgent argv lists, not strings.
# /improve now runs /review, so upstream removed it from the default profile.
PR_COMMAND_BODIES = [
    ["/describe", "--pr_description.final_update_message=false"],
    ["/review"],
]
PUSH_COMMAND_BODIES = [["/describe"], ["/review"]]  # default gitlab.push_commands


# ---------------------------------------------------------------------------
# Fake python-gitlab objects
# ---------------------------------------------------------------------------

class FakeAwardEmojis:
    def __init__(self, names=()):
        self.awards = [
            SimpleNamespace(name=name, user={"id": BOT_ID}, id=i + 1)
            for i, name in enumerate(names)
        ]

    def list(self, get_all=True):
        return list(self.awards)

    def create(self, data):
        award = SimpleNamespace(name=data["name"], user={"id": BOT_ID}, id=len(self.awards) + 1)
        self.awards.append(award)
        return award

    def names(self):
        return {a.name for a in self.awards}


class FakeNote:
    def __init__(self, note_id, body, created_at, author=None, note_type=None, position=None, emojis=()):
        self.id = note_id
        self.body = body
        self.created_at = created_at
        self.type = note_type
        self.position = position
        self.discussion_id = "disc-1"
        self.author = author or {"username": "alice", "name": "Alice", "id": 1}
        self.awardemojis = FakeAwardEmojis(emojis)
        self.deleted = False

    def delete(self):
        self.deleted = True


class FakeNotesManager:
    def __init__(self, notes):
        self._notes = notes

    def get(self, note_id, lazy=False):
        assert lazy is True  # Discussion metadata is already present; no extra GET is needed.
        return next(note for note in self._notes if note.id == note_id)


class FakeDiscussionsManager:
    def __init__(self, notes):
        self._notes = notes

    def list(self, **kwargs):
        assert kwargs == {"per_page": 100, "get_all": True}
        # The real API returns raw note dictionaries inside discussion objects.
        notes = [
            {
                key: value
                for key, value in vars(note).items()
                if key not in {"awardemojis", "deleted", "discussion_id"}
            }
            for note in self._notes
        ]
        return [SimpleNamespace(id="disc-1", attributes={"notes": notes})]


class FakeMR:
    def __init__(self, iid, sha="sha1", draft=False, updated_at=PAST, notes=None, author=None,
                 user_notes_count=None):
        self.iid = iid
        self.sha = sha
        self.draft = draft
        self.work_in_progress = draft
        self.updated_at = updated_at
        self.web_url = f"https://gitlab.example.com/{PROJECT}/-/merge_requests/{iid}"
        self.title = f"MR {iid}"
        self.labels = []
        self.source_branch = "feature"
        self.target_branch = "main"
        self.author = author or {"username": "alice", "name": "Alice", "id": 1}
        self.user_notes_count = user_notes_count
        self.created_at = PAST
        self.notes = FakeNotesManager(notes or [])
        self.discussions = FakeDiscussionsManager(notes or [])


class FakeMRManager:
    def __init__(self, mrs):
        self._mrs = {m.iid: m for m in mrs}

    def list(self, state="opened", get_all=True):
        return list(self._mrs.values())

    def get(self, iid):
        return self._mrs[iid]


class FakeProject:
    def __init__(self, mrs):
        self.mergerequests = FakeMRManager(mrs)


class FakeGitlab:
    def __init__(self, projects):
        self.projects = SimpleNamespace(get=lambda path: projects[path])
        self.user = SimpleNamespace(id=BOT_ID)


def _future_iso(seconds=5):
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()


def _make_agent(side_effect=None):
    agent = SimpleNamespace()
    outcomes = iter(side_effect) if side_effect is not None else None

    async def handle_request(_url, _body, notify=None):
        if notify is not None:
            notify()
        if outcomes is None:
            return True
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    agent.handle_request = AsyncMock(side_effect=handle_request)
    return agent


async def _run_cycle(gl, data_dir, retry_budget=None, agent=None, max_retries=2, eyes_result=1):
    """Run one poll cycle against fakes, returning the PRAgent mock."""
    agent = agent or _make_agent()
    provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: eyes_result)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gp, "PRAgent", lambda: agent)
        mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
        mp.setattr(gp, "apply_repo_settings", lambda api_url: None)
        # _perform_commands_gitlab resolves apply_repo_settings in its own module
        mp.setattr("pr_agent.servers.gitlab_webhook.apply_repo_settings", lambda api_url: None)
        await gp._poll_project(gl, PROJECT, str(data_dir), BOT_ID,
                               retry_budget if retry_budget is not None else {},
                               max_retries)
    return agent


def _dispatched_bodies(agent):
    return [call.args[1] for call in agent.handle_request.await_args_list]


# ---------------------------------------------------------------------------
# 1. JSON state helpers
# ---------------------------------------------------------------------------

class TestJsonState:
    def test_load_missing_file_returns_empty(self, tmp_path):
        assert gp._load_json_state(str(tmp_path / "missing.json")) == {}

    def test_roundtrip(self, tmp_path):
        path = str(tmp_path / "sub" / "state.json")
        gp._save_json_state(path, {"a": 1, "b": {"c": "d"}})
        assert gp._load_json_state(path) == {"a": 1, "b": {"c": "d"}}

    def test_corrupt_file_returns_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{not json")
        assert gp._load_json_state(str(path)) == {}

    def test_non_dict_json_returns_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('["a", "b"]')
        assert gp._load_json_state(str(path)) == {}

    def test_no_tmp_file_left_after_save(self, tmp_path):
        path = str(tmp_path / "state.json")
        gp._save_json_state(path, {"x": 1})
        assert not os.path.exists(f"{path}.tmp")

    def test_save_overwrites(self, tmp_path):
        path = str(tmp_path / "state.json")
        gp._save_json_state(path, {"x": 1})
        gp._save_json_state(path, {"y": 2})
        assert gp._load_json_state(path) == {"y": 2}


# ---------------------------------------------------------------------------
# 2. Pure decision logic
# ---------------------------------------------------------------------------

class TestParseTs:
    def test_z_suffix(self):
        parsed = gp._parse_ts("2026-07-27T10:00:00.000Z")
        assert parsed is not None and parsed.tzinfo is not None

    def test_naive_gets_utc(self):
        assert gp._parse_ts("2026-07-27T10:00:00").tzinfo == UTC

    def test_garbage_returns_none(self):
        assert gp._parse_ts("not-a-date") is None
        assert gp._parse_ts(None) is None
        assert gp._parse_ts("") is None


class TestPollingProjects:
    @pytest.fixture
    def restore(self):
        snapshot = snapshot_settings(["gitlab.polling_projects"])
        yield
        restore_settings(snapshot)

    def test_list_from_settings(self, restore):
        get_settings().set("gitlab.polling_projects", ["a/b", " c/d "])
        assert gp._polling_projects() == ["a/b", "c/d"]

    def test_string_value_coerced_to_list(self, restore):
        get_settings().set("gitlab.polling_projects", "a/b")
        assert gp._polling_projects() == ["a/b"]

    def test_empty_when_unset(self, restore):
        get_settings().set("gitlab.polling_projects", [])
        assert gp._polling_projects() == []


class TestPollingClient:
    @pytest.fixture
    def client_settings(self):
        keys = ["gitlab.polling_projects", "gitlab.url", "gitlab.personal_access_token",
                "gitlab.auth_type", "gitlab.ssl_verify"]
        snapshot = snapshot_settings(keys)
        get_settings().set("gitlab.polling_projects", [PROJECT])
        get_settings().set("gitlab.url", "https://gitlab.example.com")
        get_settings().set("gitlab.personal_access_token", "token")
        yield
        restore_settings(snapshot)

    async def test_string_false_disables_ssl_verification(self, monkeypatch, client_settings):
        get_settings().set("gitlab.ssl_verify", "false")
        captured = {}
        monkeypatch.setattr(gp.gitlab, "Gitlab", lambda **kwargs: captured.update(kwargs) or SimpleNamespace(
            user=SimpleNamespace(id=BOT_ID), auth=lambda: None,
        ))
        monkeypatch.setattr(gp.asyncio, "Event", lambda: SimpleNamespace(is_set=lambda: True, set=lambda: None))

        await gp.polling_loop()

        assert captured["ssl_verify"] is False
        assert captured["timeout"] == 60.0

    async def test_invalid_auth_type_is_rejected(self, monkeypatch, client_settings):
        get_settings().set("gitlab.auth_type", "unsupported")
        monkeypatch.setattr(gp.gitlab, "Gitlab", lambda **kwargs: SimpleNamespace(
            user=SimpleNamespace(id=BOT_ID), auth=lambda: None,
        ))
        monkeypatch.setattr(gp.asyncio, "Event", lambda: SimpleNamespace(is_set=lambda: True, set=lambda: None))

        with pytest.raises(ValueError, match="Unsupported GITLAB.AUTH_TYPE"):
            await gp.polling_loop()


class TestDecideMrEvent:
    def _entry(self, sha="sha1", draft=False):
        return {"sha": sha, "draft": draft, "updated_at": PAST}

    def test_first_cycle_freeze_records_without_event(self):
        assert gp._decide_mr_event(None, self._entry(), bot=False, initialized=False) is None

    def test_new_mr_fires_open(self):
        assert gp._decide_mr_event(None, self._entry(), bot=False, initialized=True) == "open"

    def test_new_draft_mr_reaches_the_shared_draft_gate(self):
        assert gp._decide_mr_event(None, self._entry(draft=True), bot=False, initialized=True) == "open"

    def test_new_bot_mr_fires_nothing(self):
        assert gp._decide_mr_event(None, self._entry(), bot=True, initialized=True) is None

    def test_new_mr_without_sha_fires_nothing(self):
        assert gp._decide_mr_event(None, self._entry(sha=None), bot=False, initialized=True) is None

    def test_same_sha_fires_nothing(self):
        prev = self._entry()
        assert gp._decide_mr_event(prev, self._entry(), bot=False, initialized=True) is None

    def test_sha_change_fires_push(self):
        prev = self._entry(sha="sha1")
        assert gp._decide_mr_event(prev, self._entry(sha="sha2"), bot=False, initialized=True) == "push"

    def test_draft_to_ready_fires_draft_ready(self):
        prev = self._entry(draft=True)
        assert gp._decide_mr_event(prev, self._entry(sha="sha2"), bot=False, initialized=True) == "draft_ready"

    def test_still_draft_fires_nothing(self):
        prev = self._entry(draft=True)
        assert gp._decide_mr_event(prev, self._entry(draft=True), bot=False, initialized=True) is None

    def test_resolved_sha_after_unknown_is_not_a_push(self):
        prev = self._entry(sha=None)
        assert gp._decide_mr_event(prev, self._entry(sha="sha1"), bot=False, initialized=True) is None


class TestShouldDeliverNote:
    cursor = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
    at_cursor = cursor
    after_cursor = datetime(2026, 7, 27, 10, 1, tzinfo=UTC)

    def test_plain_comment_skipped(self):
        assert gp._should_deliver_note("hello", self.after_cursor, set(), self.cursor, 0) is False

    def test_old_command_skipped(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, set(), self.cursor, 0) is False

    def test_fresh_command_delivered(self):
        assert gp._should_deliver_note("/review", self.after_cursor, set(), self.cursor, 0) is True

    def test_command_at_cursor_delivered(self):
        assert gp._should_deliver_note("/review", self.at_cursor, set(), self.cursor, 0) is True

    def test_old_failed_command_with_budget_retried(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, {"eyes"}, self.cursor, 1) is True

    def test_old_tracked_command_requeued_after_eyes_removed(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, set(), self.cursor, 0, tracked=True) is True

    def test_exhausted_unacknowledged_command_is_not_retried(self):
        assert gp._should_deliver_note(
            "/review", self.at_cursor, set(), self.cursor, gp._RETRY_WITHOUT_EYES, tracked=True
        ) is False

    def test_done_emoji_skipped(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"white_check_mark"}, self.cursor, 5) is False

    def test_eyes_with_budget_retried(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"eyes"}, self.cursor, 1) is True

    def test_eyes_without_budget_skipped(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"eyes"}, self.cursor, 0) is False

    def test_done_beats_eyes(self):
        assert gp._should_deliver_note("/review", self.after_cursor,
                                       {"eyes", "white_check_mark"}, self.cursor, 5) is False

    def test_missing_created_at_skipped(self):
        assert gp._should_deliver_note("/review", None, set(), self.cursor, 0) is False


class TestOwnEmojiNames:
    def test_only_our_users_emojis_collected(self):
        note = FakeNote(1, "/review", PAST, emojis=["eyes"])
        note.awardemojis.awards.append(SimpleNamespace(name="rocket", user={"id": 42}, id=99))
        assert gp._own_emoji_names(note, BOT_ID) == {"eyes"}

    def test_failure_is_not_treated_as_unmarked(self):
        note = FakeNote(1, "/review", PAST)
        note.awardemojis = SimpleNamespace(list=lambda **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            gp._own_emoji_names(note, BOT_ID)


class TestSlugAndPaths:
    def test_slug_encodes_slashes(self):
        assert gp._project_slug("group/sub/proj") == "group%2Fsub%2Fproj"

    def test_state_path(self, tmp_path):
        assert gp._state_path(str(tmp_path), "group/sub/proj").endswith("group%2Fsub%2Fproj.state.json")

    def test_distinct_projects_do_not_share_a_state_path(self, tmp_path):
        assert gp._state_path(str(tmp_path), "group/sub_proj") != \
            gp._state_path(str(tmp_path), "group_sub/proj")


# ---------------------------------------------------------------------------
# 3. Payload probes feeding the webhook helpers
# ---------------------------------------------------------------------------

class TestPayloadProbes:
    @pytest.fixture
    def restore(self):
        keys = ["CONFIG.IGNORE_REPOSITORIES", "CONFIG.IGNORE_PR_AUTHORS",
                "CONFIG.IGNORE_PR_LABELS", "CONFIG.IGNORE_PR_TITLE", "gitlab.ignore_user_ids"]
        snapshot = snapshot_settings(keys)
        yield
        restore_settings(snapshot)

    def test_payload_shape(self):
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        attrs = data["object_attributes"]
        assert data["project"]["path_with_namespace"] == PROJECT
        assert attrs["iid"] == 7
        assert attrs["last_commit"] == {"id": "sha1"}
        assert data["user"]["name"] == "Alice"

    def test_bot_detected_through_probe(self, restore):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        assert gp._is_bot(FakeMR(7, author=bot_author)) is True
        assert gp._is_bot(FakeMR(7)) is False

    def test_is_bot_user_accepts_note_probe(self, restore):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        note = FakeNote(1, "/review", PAST, author=bot_author)
        assert gp._is_bot(note) is True
        assert gp._is_bot(FakeNote(1, "/review", PAST)) is False

    def test_ignored_user_id_detected_for_mrs_and_notes(self, restore):
        get_settings().set("gitlab.ignore_user_ids", [2])
        author = {"username": "alice", "name": "Alice", "id": 2}
        assert gp._is_bot(FakeMR(7, author=author)) is True
        assert gp._is_bot(FakeNote(1, "/review", PAST, author=author)) is True

    def test_payload_passes_default_filters(self, restore):
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is True

    def test_payload_drives_ignore_repo(self, restore):
        get_settings().set("CONFIG.IGNORE_REPOSITORIES", ["^group/.*"])
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is False

    def test_payload_drives_ignore_author(self, restore):
        get_settings().set("CONFIG.IGNORE_PR_AUTHORS", ["alice"])
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is False

    def test_payload_drives_ignore_label(self, restore):
        get_settings().set("CONFIG.IGNORE_PR_LABELS", ["wip"])
        mr = FakeMR(7)
        mr.labels = ["wip", "ui"]
        data = gp._build_mr_payload(mr, PROJECT, "sha1")
        assert data["object_attributes"]["labels"] == [{"title": "wip"}, {"title": "ui"}]
        assert should_process_pr_logic(data) is False

    def test_is_bot_user_directly(self, restore):
        assert is_bot_user({"user": {"name": "codiumai-bot"}}) is True
        assert is_bot_user({"user": {"name": "Alice"}}) is False


class TestAskLineBody:
    def _note(self, body="/ask what does this do?"):
        position = {
            "new_path": "src/main.py",
            "line_range": {"start": {"new_line": 3}, "end": {"new_line": 5}},
        }
        return FakeNote(11, body, PAST, note_type="DiffNote", position=position)

    def test_rewrite_through_shared_handler(self):
        note = self._note()
        note.discussion_id = "disc-42"
        body = gp._ask_diff_body(note.body, note, MR_URL)
        assert body == [
            "/ask_line",
            "--line_start=3",
            "--line_end=5",
            "--side=RIGHT",
            "--file_name=src/main.py",
            "--comment_id=disc-42",
            "--origin_comment_id=11",
            "what does this do?",
        ]

    def test_only_first_ask_token_replaced(self):
        note = self._note("/ask what does /ask_line do?")
        assert gp._ask_diff_body(note.body, note, MR_URL)[-1] == "what does /ask_line do?"

    def test_missing_position_returns_original(self):
        note = FakeNote(11, "/ask q", PAST)
        note.position = None
        assert gp._ask_diff_body(note.body, note, MR_URL) == "/ask q"

    def test_webhook_handle_ask_line_replace_once(self):
        """The webhook's own handle_ask_line no longer mangles '/ask' in prose."""
        data = {"object_attributes": {
            "position": {
                "new_path": "a.py",
                "line_range": {"start": {"new_line": 1}, "end": {"new_line": 2}},
            },
            "discussion_id": "d1",
        }}
        body = handle_ask_line("/ask what does /ask_line do?", data)
        assert body[-1] == "what does /ask_line do?"


# ---------------------------------------------------------------------------
# 4. Leader lock
# ---------------------------------------------------------------------------

class TestLeaderLock:
    def test_second_acquire_fails_until_released(self, tmp_path):
        lock_path = str(tmp_path / "poller.lock")
        first = gp._try_acquire_lock(lock_path)
        assert first is not None
        assert gp._try_acquire_lock(lock_path) is None
        first.close()
        third = None
        try:
            third = gp._try_acquire_lock(lock_path)
            assert third is not None
        finally:
            if third is not None:
                third.close()


# ---------------------------------------------------------------------------
# 5. Poll-cycle integration
# ---------------------------------------------------------------------------

class TestPollCycle:
    async def test_first_cycle_records_without_dispatching(self, tmp_path):
        note = FakeNote(1, "/review", PAST)  # predates the boot cursor
        gl = FakeGitlab({PROJECT: FakeProject([FakeMR(7, notes=[note])])})
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["initialized"] is True
        assert state["mrs"]["7"]["sha"] == "sha1"

    async def test_first_cycle_ignores_existing_comment_with_server_clock_ahead(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso(60))
        gl = FakeGitlab({PROJECT: FakeProject([FakeMR(7, notes=[note])])})

        agent = await _run_cycle(gl, tmp_path)
        await _run_cycle(gl, tmp_path, agent=agent)

        assert agent.handle_request.await_count == 0

    async def test_new_command_dispatched_and_checkmarked(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # first cycle: freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert agent.handle_request.await_args_list[0].args[0] == mr.web_url
        assert "white_check_mark" in note.awardemojis.names()
        assert note.deleted is False  # webhook parity: comments stay by default

    async def test_threaded_comment_dispatched_and_checkmarked(self, tmp_path):
        note = FakeNote(1, "/describe", PAST, note_type="DiscussionNote")
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/describe"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_processed_comment_not_redispatched(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent1 = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent1) == ["/review --comment_id=disc-1"]

        mr.updated_at = _future_iso(10)
        agent2 = await _run_cycle(gl, tmp_path)
        assert agent2.handle_request.await_count == 0  # checkmark dedupes

    async def test_failed_command_retried_then_checkmarked(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        assert retry_budget == {f"{PROJECT}:7:1": 2}
        assert "white_check_mark" not in note.awardemojis.names()

        mr.updated_at = _future_iso(10)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        assert agent.handle_request.await_count == 2
        assert retry_budget == {}
        assert "white_check_mark" in note.awardemojis.names()

    async def test_newer_comment_does_not_cancel_pending_retry(self, tmp_path):
        failed = FakeNote(1, "/review", PAST)
        succeeded = FakeNote(2, "/describe", PAST)
        mr = FakeMR(7, notes=[failed, succeeded])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        failed.created_at = _future_iso(5)
        succeeded.created_at = _future_iso(10)
        mr.updated_at = _future_iso(10)
        retry_id = f"{PROJECT}:7:1"
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        failed.awardemojis.create({"name": "eyes"})
        assert retry_budget == {retry_id: 2}

        mr.updated_at = _future_iso(15)
        retry_agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent())
        assert _dispatched_bodies(retry_agent) == ["/review --comment_id=disc-1"]
        assert retry_budget == {}

    async def test_failed_command_retries_are_bounded(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        agent = _make_agent(side_effect=[False, False, False])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        note.awardemojis.create({"name": "eyes"})  # PRAgent's notify callback ran before the command failed.

        for seconds in (10, 15, 20):
            mr.updated_at = _future_iso(seconds)
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 3  # initial attempt plus two retries
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        assert "white_check_mark" not in note.awardemojis.names()

    async def test_failed_unacknowledged_command_retries_are_bounded(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        agent = _make_agent(side_effect=[False] * 4)
        for seconds in (5, 10, 15, 20):
            mr.updated_at = _future_iso(seconds)
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, eyes_result=None)

        assert agent.handle_request.await_count == 3  # initial attempt plus two retries
        assert retry_budget == {f"{PROJECT}:7:1": gp._RETRY_WITHOUT_EYES}
        assert note.awardemojis.names() == set()

    async def test_negative_retries_do_not_repeat_unacknowledged_failure(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        agent = _make_agent(side_effect=[False, False])
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=-2, eyes_result=None
        )
        assert retry_budget == {f"{PROJECT}:7:1": gp._RETRY_WITHOUT_EYES}

        mr.updated_at = _future_iso(10)
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=-2, eyes_result=None
        )
        assert agent.handle_request.await_count == 1

    async def test_exhausted_comment_can_be_manually_requeued(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_id = f"{PROJECT}:7:1"
        retry_budget = {}
        agent = _make_agent(side_effect=[False])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)
        note.awardemojis.create({"name": "eyes"})
        assert retry_budget == {retry_id: 0}

        note.awardemojis.awards.clear()  # deleting eyes does not bump MR.updated_at
        agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget)
        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert retry_budget == {}
        assert "white_check_mark" in note.awardemojis.names()

    async def test_comment_burst_beyond_one_page_is_fully_dispatched(self, tmp_path):
        notes = [FakeNote(index, "/describe", PAST) for index in range(101)]
        mr = FakeMR(7, notes=notes)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        for index, note in enumerate(notes):
            note.created_at = _future_iso(index + 1)
        mr.updated_at = _future_iso(102)
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 101
        assert _dispatched_bodies(agent)[0] == "/describe"

    async def test_policy_skipped_comment_is_not_retried(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note], user_notes_count=1)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        mr.user_notes_count = 2
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=RequestOutcome.SKIPPED))
        retry_budget = {}
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 1
        assert retry_budget == {}
        assert note.awardemojis.names() == set()

    async def test_bot_comment_ignored(self, tmp_path):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        note = FakeNote(1, "/review", PAST, author=bot_author)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

    async def test_new_mr_runs_pr_commands(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze with no MRs

        gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(8, sha="shaX")]))
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        for call in agent.handle_request.await_args_list:
            assert call.args[0].endswith("/merge_requests/8")

    async def test_new_draft_mr_runs_pr_commands_when_draft_feedback_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)  # freeze

            project = FakeProject([FakeMR(8, sha="shaX", draft=True)])
            gl.projects = SimpleNamespace(get=lambda path: project)
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_new_draft_mr_waits_for_sha_before_running_draft_feedback(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)  # freeze

            mr = FakeMR(8, sha=None, draft=True)
            project = FakeProject([mr])
            gl.projects = SimpleNamespace(get=lambda path: project)
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
            assert "8" not in gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))["mrs"]

            mr.sha = "shaX"
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_new_mr_with_temporarily_unknown_sha_opens_after_recovery(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze with no MRs

        mr = FakeMR(8, sha=None)
        project = FakeProject([mr])
        gl.projects = SimpleNamespace(get=lambda path: project)
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert "8" not in state["mrs"]

        mr.sha = "shaX"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_failed_mr_event_setup_is_retried(self, tmp_path, monkeypatch):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze

        project = FakeProject([FakeMR(8, sha="shaX")])
        gl.projects = SimpleNamespace(get=lambda path: project)
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        await _run_cycle(gl, tmp_path)
        assert "8" not in gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))["mrs"]

        await _run_cycle(gl, tmp_path)

        assert dispatch.await_count == 2

    async def test_failed_push_retains_its_previous_transition(self, tmp_path, monkeypatch):
        mr = FakeMR(7, sha="sha1")
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        await _run_cycle(gl, tmp_path)
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["mrs"]["7"]["sha"] == "sha1"

        await _run_cycle(gl, tmp_path)

        assert [call.args[0] for call in dispatch.await_args_list] == ["push", "push"]
        assert dispatch.await_args_list[1].args[3] == "sha2"

    async def test_push_revokes_auto_approval_even_when_push_commands_are_disabled(
        self, tmp_path, monkeypatch
    ):
        mr = FakeMR(7, sha="sha1")
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze
        events = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)  # handle_push_trigger defaults to false

        assert agent.handle_request.await_count == 0
        assert len(events) == 1
        attributes = events[0]["object_attributes"]
        assert attributes["action"] == "update"
        assert attributes["oldrev"] == "sha1"
        assert attributes["last_commit"] == {"id": "sha2"}

    async def test_retarget_revokes_approval_without_running_commands(self, tmp_path, monkeypatch):
        mr = FakeMR(7, sha="sha1")
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze
        events = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

        mr.target_branch = "release"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0
        assert len(events) == 1
        assert events[0]["object_attributes"]["action"] == "update"
        assert events[0]["object_attributes"]["target_branch"] == "release"
        assert events[0]["changes"]["target_branch"] == {"previous": "main", "current": "release"}

    async def test_push_runs_push_commands_when_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, sha="sha1")
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)  # freeze

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PUSH_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_push_on_draft_runs_commands_when_draft_feedback_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr", "gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, sha="sha1", draft=True)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)  # freeze

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PUSH_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_push_skipped_when_trigger_disabled(self, tmp_path):
        mr = FakeMR(7, sha="sha1")  # handle_push_trigger defaults to false
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

    @pytest.mark.parametrize("disabled", ["false", "FALSE"])
    async def test_push_skipped_when_string_trigger_is_false(self, tmp_path, disabled):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", disabled)
            mr = FakeMR(7, sha="sha1")
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_draft_ready_string_feedback_false_runs_pr_commands(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr", "gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", "false")
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, draft=True)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)

            mr.draft = False
            mr.work_in_progress = False
            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_draft_to_ready_runs_pr_commands(self, tmp_path):
        mr = FakeMR(7, draft=True)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze: draft recorded

        mr.draft = False
        mr.work_in_progress = False
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_closed_mr_pruned_and_reopen_refires(self, tmp_path):
        mr = FakeMR(7)
        project = FakeProject([mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)

        project.mergerequests = FakeMRManager([])  # MR closed
        await _run_cycle(gl, tmp_path)
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["mrs"] == {}

        project.mergerequests = FakeMRManager([FakeMR(7, sha="sha9")])  # reopened
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_bot_mr_recorded_without_commands(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)

        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(9, author=bot_author)]))
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert "9" in state["mrs"]

    async def test_bot_mr_push_revokes_approval_without_running_commands(self, tmp_path, monkeypatch):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", True)
            bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
            mr = FakeMR(9, author=bot_author)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)
            events = []
            monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
            assert len(events) == 1
            assert events[0]["object_attributes"]["oldrev"] == "sha1"
        finally:
            restore_settings(snapshot)

    async def test_ignored_repo_runs_no_commands(self, tmp_path):
        snapshot = snapshot_settings(["CONFIG.IGNORE_REPOSITORIES"])
        try:
            get_settings().set("CONFIG.IGNORE_REPOSITORIES", ["^group/.*"])
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)

            gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(8, sha="shaX")]))
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_replaced_comment_is_scanned_with_the_same_notes_count(self, tmp_path):
        old_note = FakeNote(1, "please review", PAST)
        mr = FakeMR(7, notes=[old_note], user_notes_count=1)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        new_note = FakeNote(2, "/review", PAST)
        # Deleting and replacing a note leaves the count, timestamp and throttled MR timestamp unchanged.
        mr.notes._notes[:] = [new_note]
        mr.discussions._notes[:] = [new_note]
        assert mr.updated_at == PAST
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in new_note.awardemojis.names()

    async def test_new_comment_scanned_when_updated_at_is_throttled(self, tmp_path):
        mr = FakeMR(7, user_notes_count=0)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(1, "/review", _future_iso())
        mr.notes._notes.append(note)
        mr.discussions._notes.append(note)
        mr.user_notes_count = 1
        # GitLab can suppress the MR touch within its one-minute throttle window.
        assert mr.updated_at == PAST
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_notes_fetch_failure_is_retried_without_an_mr_update(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note], user_notes_count=0)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        mr.user_notes_count = 1
        working_notes = mr.discussions

        class FailOnceNotes:
            def __init__(self):
                self.calls = 0

            def list(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary GitLab failure")
                return working_notes.list(**kwargs)

        mr.discussions = FailOnceNotes()
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert mr.discussions.calls == 2

    async def test_pending_comment_retry_survives_restart(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False]))
        note.awardemojis.create({"name": "eyes"})
        mr.updated_at = _future_iso(10)

        agent = await _run_cycle(gl, tmp_path, retry_budget={})  # a fresh process/leader has no memory

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_manual_requeue_survives_restart(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False]), max_retries=0
        )
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        note.awardemojis.create({"name": "eyes"})
        note.awardemojis.awards.clear()  # deleting eyes does not bump MR.updated_at

        agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_award_failure_does_not_cancel_another_mrs_pending_retry(self, tmp_path):
        first_note = FakeNote(1, "/review", PAST)
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note], user_notes_count=0)
        second_mr = FakeMR(8, notes=[second_note], user_notes_count=0)
        gl = FakeGitlab({PROJECT: FakeProject([first_mr, second_mr])})
        await _run_cycle(gl, tmp_path)

        first_note.created_at = _future_iso(5)
        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        first_mr.user_notes_count = second_mr.user_notes_count = 1
        retry_budget = {}
        working_awards = second_note.awardemojis
        second_note.awardemojis = SimpleNamespace(list=lambda **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            await _run_cycle(
                gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False])
            )
        first_note.awardemojis.create({"name": "eyes"})
        assert retry_budget == {f"{PROJECT}:7:1": 2}

        second_note.awardemojis = working_awards
        agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent())

        assert "/review --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_note_fetch_failure_recovers_older_commands_after_another_mr_advances_cursor(self, tmp_path):
        first_note = FakeNote(1, "/review", PAST)
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note])
        second_mr = FakeMR(8, notes=[second_note])
        gl = FakeGitlab({PROJECT: FakeProject([first_mr, second_mr])})
        await _run_cycle(gl, tmp_path)

        first_note.created_at = _future_iso(5)
        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        working_discussions = first_mr.discussions

        class FailOnceDiscussions:
            def __init__(self):
                self.calls = 0

            def list(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary GitLab failure")
                return working_discussions.list(**kwargs)

        first_mr.discussions = FailOnceDiscussions()
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        second_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(second_agent) == ["/review --comment_id=disc-1"]
        assert first_mr.discussions.calls == 2

    async def test_repeated_note_fetch_failures_keep_oldest_recovery_cursor(self, tmp_path, monkeypatch):
        first_note = FakeNote(1, "/review", _future_iso(5))
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note])
        second_mr = FakeMR(8, notes=[second_note])
        project = FakeProject([second_mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())
        project.mergerequests = FakeMRManager([first_mr, second_mr])

        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        working_discussions = first_mr.discussions

        class FailingDiscussions:
            fail = True

            def list(self, **kwargs):
                if self.fail:
                    raise RuntimeError("GitLab is still unavailable")
                return working_discussions.list(**kwargs)

        first_mr.discussions = failing_discussions = FailingDiscussions()
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]
        second_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(second_agent) == []

        failing_discussions.fail = False
        recovered_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1"]

    @pytest.mark.parametrize("failure_stage", ["discussions", "emojis"])
    async def test_new_mr_note_fetch_failure_recovers_after_another_mr_advances_cursor(
            self, tmp_path, monkeypatch, failure_stage):
        second_note = FakeNote(2, "not a command", PAST)
        second_mr = FakeMR(8, notes=[])
        project = FakeProject([second_mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        second_note.created_at = _future_iso(10)
        second_mr.notes._notes.append(second_note)
        second_mr.discussions._notes.append(second_note)
        scanned_mrs = [second_mr, first_mr] if failure_stage == "emojis" else [first_mr, second_mr]
        project.mergerequests = FakeMRManager(scanned_mrs)
        working_discussions = first_mr.discussions

        class FailOnceDiscussions:
            def __init__(self):
                self.calls = 0

            def list(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary GitLab failure")
                return working_discussions.list(**kwargs)

        if failure_stage == "discussions":
            first_mr.discussions = FailOnceDiscussions()
        else:
            working_awards = first_note.awardemojis

            class FailOnceAwards:
                def __init__(self):
                    self.calls = 0

                def list(self, **kwargs):
                    self.calls += 1
                    if self.calls == 1:
                        raise RuntimeError("temporary GitLab failure")
                    return working_awards.list(**kwargs)

                def create(self, data):
                    return working_awards.create(data)

            first_note.awardemojis = FailOnceAwards()
        if failure_stage == "emojis":
            with pytest.raises(RuntimeError, match="temporary GitLab failure"):
                await _run_cycle(gl, tmp_path)
        else:
            await _run_cycle(gl, tmp_path)

        agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        if failure_stage == "discussions":
            assert first_mr.discussions.calls == 2
        else:
            assert first_note.awardemojis.calls == 2

    async def test_note_scan_abort_preserves_comments_on_later_new_mrs(self, tmp_path, monkeypatch):
        second_note = FakeNote(2, "not a command", PAST)
        second_mr = FakeMR(8, notes=[second_note])
        project = FakeProject([second_mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        later_note = FakeNote(3, "/describe", _future_iso(6))
        later_mr = FakeMR(9, notes=[later_note])
        second_note.created_at = _future_iso(10)
        project.mergerequests = FakeMRManager([second_mr, first_mr, later_mr])
        working_awards = first_note.awardemojis

        class FailOnceAwards:
            def list(self, **kwargs):
                working_awards.list(**kwargs)
                raise RuntimeError("temporary award API failure")

            def create(self, data):
                return working_awards.create(data)

        first_note.awardemojis = FailOnceAwards()
        with pytest.raises(RuntimeError, match="temporary award API failure"):
            await _run_cycle(gl, tmp_path)

        first_note.awardemojis = working_awards
        agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1", "/describe"]

    async def test_failed_new_mr_event_keeps_note_recovery_cursor(self, tmp_path, monkeypatch):
        second_note = FakeNote(2, "/describe", PAST)
        second_mr = FakeMR(8)
        project = FakeProject([second_mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        second_note.created_at = _future_iso(10)
        second_mr.notes._notes.append(second_note)
        second_mr.discussions._notes.append(second_note)
        project.mergerequests = FakeMRManager([second_mr, first_mr])
        working_discussions = first_mr.discussions

        class FailOnceDiscussions:
            def __init__(self):
                self.calls = 0

            def list(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary GitLab failure")
                return working_discussions.list(**kwargs)

        first_mr.discussions = FailOnceDiscussions()
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        recovered_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1"]
        assert dispatch.await_count == 2

    async def test_cursor_survives_restart(self, tmp_path):
        """Comments created while the poller was down are delivered on the next cycle."""
        gl = FakeGitlab({PROJECT: FakeProject([FakeMR(7)])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(5, "/describe", _future_iso())
        mr = FakeMR(7, notes=[note], updated_at=_future_iso())
        gl.projects = SimpleNamespace(get=lambda path: FakeProject([mr]))
        agent = await _run_cycle(gl, tmp_path, retry_budget={})
        assert _dispatched_bodies(agent) == ["/describe"]


# ---------------------------------------------------------------------------
# 6. Dispatch to PRAgent
# ---------------------------------------------------------------------------

class TestDispatch:
    async def test_mr_dispatch_restores_global_settings_after_failure(self, monkeypatch):
        def fail_repo_settings(_url):
            raise RuntimeError("repository settings unavailable")

        monkeypatch.setattr(gp, "apply_repo_settings", fail_repo_settings)
        with pytest.raises(RuntimeError, match="repository settings unavailable"):
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

        assert get_settings() is get_settings(use_context=False)

    async def test_comment_dispatched_with_eyes_notify(self):
        eyes_added = []
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: eyes_added.append(comment_id))
        agent = _make_agent()
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert success.success is True
        assert success.eyes_added is False
        call = agent.handle_request.await_args_list[0]
        assert call.args[0] == MR_URL
        # Webhook parity: a /review comment on a discussion is bound to it.
        assert call.args[1] == "/review --comment_id=disc-1"
        assert eyes_added == [11]

    async def test_command_actor_set_from_note_author(self):
        actors = []
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None,
                                   set_command_actor=lambda actor: actors.append(actor))
        agent = _make_agent()
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert actors == [1]

    async def test_diffnote_ask_rewritten_to_ask_line(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = _make_agent()
        position = {
            "new_path": "a.py",
            "line_range": {"start": {"new_line": 1}, "end": {"new_line": 2}},
        }
        note = FakeNote(11, "/ask why?", PAST, note_type="DiffNote", position=position)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == [
            "/ask_line",
            "--line_start=1",
            "--line_end=2",
            "--side=RIGHT",
            "--file_name=a.py",
            "--comment_id=disc-1",
            "--origin_comment_id=11",
            "why?",
        ]

    @pytest.mark.parametrize("command", ["/ask", "/ask_question"])
    async def test_threaded_ask_keeps_reply_in_discussion(self, command):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = _make_agent()
        note = FakeNote(11, f"{command} why?", PAST, note_type="DiscussionNote")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == f"{command} why? --comment_id=disc-1"

    async def test_whole_file_ask_uses_file_question_context(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = _make_agent()
        note = FakeNote(
            11, "/ask why this file?", PAST, note_type="DiffNote",
            position={"position_type": "file", "new_path": "a.py"},
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == ["/ask", "--origin_comment_id=11", encode_user_text_arg("why this file?")]

    async def test_unknown_command_is_not_a_failed_dispatch(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=False))  # notify is never called
        note = FakeNote(11, "/not_a_command", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            result = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert result.success is None

    async def test_known_command_failure_before_notify_is_retriable(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=False))  # setup fails before notify
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            result = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert result.success is False

    async def test_failed_command_returns_false(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
        agent = _make_agent(side_effect=[False])
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert success.success is False
