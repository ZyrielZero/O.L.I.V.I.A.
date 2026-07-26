"""O.L.I.V.I.A. — Offline Local Intelligent Voice Interactive Assistant.

Layer map (dependencies point downward only):

    ui, client   -> HTTP/WebSocket clients and the Flet desktop app
    api          -> FastAPI server: routes, DI container, service adapters
    core         -> engines: llm, memory, speech
    audio, text  -> shared leaf utilities, no project dependencies
    settings     -> configuration: env settings and character definition
    observability-> logging and metrics
"""

__version__ = "1.0.0"
