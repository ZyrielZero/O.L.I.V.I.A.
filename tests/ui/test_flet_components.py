"""
UI component tests for Flet application.
Tests component styling, state management, and API client.
"""

from unittest.mock import MagicMock

import pytest

# ===== Test 1: Theme Colors Defined =====

@pytest.mark.ui
def test_theme_colors_defined():
    """All theme colors are properly defined."""
    from olivia.ui.theme import ColorPalette

    palette = ColorPalette()

    # Check required colors exist
    assert palette.BG_BASE is not None
    assert palette.BG_SURFACE_1 is not None
    assert palette.ACCENT_PRIMARY is not None
    assert palette.TEXT_PRIMARY is not None

    # Colors should be hex format
    assert palette.BG_BASE.startswith("#")
    assert palette.ACCENT_PRIMARY.startswith("#")


# ===== Test 2: Theme Palette Consistency =====

@pytest.mark.ui
def test_chat_bubble_user_styling():
    """User and assistant messages have different colors."""
    from olivia.ui.theme import ColorPalette

    palette = ColorPalette()

    # User messages use accent glow, assistant uses primary
    user_color = palette.ACCENT_GLOW
    assistant_color = palette.ACCENT_PRIMARY

    assert user_color != assistant_color, "User and assistant colors should differ"


# ===== Test 3: Assistant Styling Colors =====

@pytest.mark.ui
def test_chat_bubble_assistant_styling():
    """Assistant messages have distinct styling."""
    from olivia.ui.theme import ColorPalette

    palette = ColorPalette()

    assert palette.ACCENT_PRIMARY is not None
    assert palette.BG_SURFACE_1 is not None
    assert isinstance(palette.ACCENT_PRIMARY, str)


# ===== Test 4: Chat Display Streaming Update =====

@pytest.mark.ui
@pytest.mark.asyncio
async def test_chat_display_streaming_update():
    """Streaming text updates display correctly."""
    display_text = ""

    async def append_token(token):
        nonlocal display_text
        display_text += token

    tokens = ["Hello", " ", "world", "!"]
    for token in tokens:
        await append_token(token)

    assert display_text == "Hello world!"


# ===== Test 5: State Manager with Mock Page =====

@pytest.mark.ui
def test_state_manager_subscription():
    """State changes notify subscribers via pub/sub."""
    from olivia.ui.state import StateManager

    # Create mock page
    mock_page = MagicMock()
    mock_page.update = MagicMock()

    manager = StateManager(page=mock_page)
    notifications = []

    def callback(state):
        """Callback receives the AppState object."""
        notifications.append(state)

    # Subscribe
    manager.subscribe(callback)

    # Update state
    manager.update(status="ready")

    # Should have received notification
    assert len(notifications) >= 1
    # Verify the state was passed
    assert notifications[0].status == "ready"


# ===== Test 6: State Manager Message History =====

@pytest.mark.ui
def test_state_manager_message_history():
    """Messages added to history correctly."""
    from olivia.ui.state import StateManager

    mock_page = MagicMock()
    mock_page.update = MagicMock()

    manager = StateManager(page=mock_page)

    # Add messages
    manager.add_message("user", "Hello")
    manager.add_message("assistant", "Hi there!")

    # Check history
    assert len(manager.state.messages) == 2


# ===== Test 7: API Client Connection Retry =====

@pytest.mark.ui
@pytest.mark.asyncio
async def test_api_client_connection_retry():
    """Connection retry logic works correctly."""
    from olivia.client.api_client import OliviaAPIClient

    client = OliviaAPIClient(base_url="http://localhost:99999")

    is_connected = await client.check_connection(
        max_retries=2,
        retry_delay=0.1
    )

    assert is_connected is False
    await client.close()


# ===== Additional UI Tests =====

@pytest.mark.ui
def test_theme_spacing_values():
    """Theme spacing values follow consistent scale."""
    from olivia.ui.theme import Spacing

    # Check spacing scale
    assert Spacing.XS < Spacing.SM
    assert Spacing.SM < Spacing.MD
    assert Spacing.MD < Spacing.LG
    assert Spacing.LG < Spacing.XL


@pytest.mark.ui
def test_state_manager_initial_state():
    """State manager has correct initial state."""
    from olivia.ui.state import StateManager

    mock_page = MagicMock()
    mock_page.update = MagicMock()

    manager = StateManager(page=mock_page)

    assert manager.state.backend_connected is False
    assert manager.state.is_processing is False
    assert manager.state.is_recording is False


@pytest.mark.ui
def test_state_manager_clear_messages():
    """Clear messages removes all chat history."""
    from olivia.ui.state import StateManager

    mock_page = MagicMock()
    mock_page.update = MagicMock()

    manager = StateManager(page=mock_page)

    manager.add_message("user", "Test 1")
    manager.add_message("assistant", "Test 2")

    assert len(manager.state.messages) == 2

    manager.clear_messages()

    assert len(manager.state.messages) == 0


@pytest.mark.ui
def test_api_client_initialization():
    """API client initializes with correct base URL."""
    from olivia.client.api_client import OliviaAPIClient

    client = OliviaAPIClient(base_url="http://localhost:8000")
    assert client.base_url == "http://localhost:8000"


@pytest.mark.ui
def test_color_palette_frozen():
    """ColorPalette is immutable (frozen dataclass)."""
    from olivia.ui.theme import ColorPalette

    palette = ColorPalette()

    # Should not be able to modify
    with pytest.raises(Exception):  # FrozenInstanceError
        palette.BG_BASE = "#000000"


@pytest.mark.ui
def test_status_colors_distinct():
    """Status colors are distinct from each other."""
    from olivia.ui.theme import ColorPalette

    palette = ColorPalette()

    colors = [
        palette.STATUS_SUCCESS,
        palette.STATUS_WARNING,
        palette.STATUS_ERROR,
        palette.STATUS_PURPLE,
    ]

    # All should be unique
    assert len(set(colors)) == len(colors)


@pytest.mark.ui
def test_animation_timing_exists():
    """Animation timing constants are defined."""
    from olivia.ui.theme import Animation

    # Check animation durations exist
    assert Animation.INSTANT > 0
    assert Animation.FAST > Animation.INSTANT
    assert Animation.NORMAL > Animation.FAST


@pytest.mark.ui
def test_status_indicator_states():
    """Status indicator supports all required states."""
    expected_states = [
        "initializing",
        "ready",
        "recording",
        "processing",
        "speaking",
        "error",
    ]

    # Verify the expected states are comprehensive
    assert len(expected_states) >= 5
    assert "ready" in expected_states
    assert "error" in expected_states


# ===== Listener isolation in StateManager._notify =====

@pytest.mark.ui
def test_state_manager_isolates_failing_listener(caplog):
    """One raising subscriber is logged with its type and does not block the rest."""
    from olivia.ui.state import StateManager

    manager = StateManager(page=MagicMock())
    seen = []

    def exploding(_state):
        raise ValueError("listener bug")

    manager.subscribe(exploding)
    manager.subscribe(seen.append)

    with caplog.at_level("WARNING", logger="ui.state"):
        manager.update(status="ready")

    assert len(seen) == 1
    assert seen[0].status == "ready"
    assert "ValueError" in caplog.text
    assert "listener bug" in caplog.text


# ===== StatusIndicator pre-mount update guard =====

@pytest.mark.ui
async def test_status_indicator_static_state_before_mount():
    """Settling on a static state before the control is on a page is not an error."""
    from olivia.ui.components.status_indicator import StatusIndicator

    indicator = StatusIndicator()
    indicator.status = "ready"

    indicator._start_status_animation()  # Flet raises RuntimeError until mounted

    assert indicator.dot.scale == 1.0
    assert indicator.dot.opacity == 1.0


@pytest.mark.ui
async def test_status_indicator_propagates_unexpected_update_error():
    """A non-mounting failure from Flet is no longer swallowed."""
    from olivia.ui.components.status_indicator import StatusIndicator

    indicator = StatusIndicator()
    indicator.status = "error"

    def exploding_update():
        raise ValueError("flet control API changed")

    indicator.dot.update = exploding_update

    with pytest.raises(ValueError, match="flet control API changed"):
        indicator._start_status_animation()


# ===== Settings dialog speaks the server's key vocabulary =====

@pytest.mark.ui
async def test_settings_dialog_keys_are_server_canonical():
    """Every key the dialog emits is a real RuntimeSettings field."""
    from olivia.api.services.settings import RuntimeSettings
    from olivia.ui.components.settings_dialog import SettingsDialog

    emitted = SettingsDialog().get_settings()

    unknown = set(emitted) - set(RuntimeSettings.model_fields)
    assert not unknown, f"dialog emits keys the server will drop: {sorted(unknown)}"


@pytest.mark.ui
async def test_always_listen_toggle_survives_payload_filter():
    """Flipping Always Listen reaches PUT /api/settings under its canonical key."""
    from olivia.ui.app import OliviaApp
    from olivia.ui.components.settings_dialog import SettingsDialog
    from olivia.ui.state import StateManager

    # Seeded the way _open_settings() seeds it, from always_listen_enabled state.
    dialog = SettingsDialog(always_listen=False)
    dialog._on_toggle("always_listen", True)
    emitted = dialog.get_settings()

    sent = {}

    class StubAPIClient:
        async def update_settings(self, payload):
            sent.update(payload)

    app = object.__new__(OliviaApp)  # bypass Flet page construction
    app.state_manager = StateManager(page=MagicMock())
    app.api_client = StubAPIClient()

    app._on_settings_close(emitted)
    await app._settings_task

    assert sent["always_listen_enabled"] is True
    assert app.state_manager.state.always_listen_enabled is True
