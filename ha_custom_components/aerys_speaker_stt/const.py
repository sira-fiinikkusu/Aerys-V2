"""Constants for Aerys Speaker STT."""
DOMAIN = "aerys_speaker_stt"
CONF_SOURCE_STT = "source_stt_entity"
CONF_RECOGNIZER_URL = "recognizer_url"
CONF_TIMEOUT = "recognizer_timeout"
DEFAULT_SOURCE_STT = "stt.home_assistant_cloud"
DEFAULT_RECOGNIZER_URL = "http://192.168.1.107:8099"
DEFAULT_TIMEOUT = 2.0
# hass.data[DOMAIN][BY_TURN_KEY][token] = {"user_id", "confidence", "all_scores", "at", "entity_id"}: the verdict of
# ONE voice pipeline run, keyed by a token made fresh for that run (#298, 12/05). The token rides
# hass.data[DOMAIN][TURN_VAR_KEY], a ContextVar set inside the run, and aerys_conversation takes the entry for the
# token it sees, once. Never a transcript prefix, never a shared slot. Entries older than BY_TURN_TTL_S are dropped.
BY_TURN_KEY = "by_turn"
TURN_VAR_KEY = "turn_var"
BY_TURN_TTL_S = 60.0
