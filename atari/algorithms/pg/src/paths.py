import os

# atari/models/pg, from whatever directory the scripts run
MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "pg")
)


def get_models_dir(game_name: str) -> str:
    """Directory where the networks of one game (e.g. "ALE_Pong_v5") are saved."""
    return os.path.join(MODELS_DIR, game_name)
