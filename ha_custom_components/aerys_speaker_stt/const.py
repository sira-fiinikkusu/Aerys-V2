"""Constants for Aerys Speaker STT."""
DOMAIN = "aerys_speaker_stt"
CONF_SOURCE_STT = "source_stt_entity"
CONF_RECOGNIZER_URL = "recognizer_url"
CONF_TIMEOUT = "recognizer_timeout"
DEFAULT_SOURCE_STT = "stt.home_assistant_cloud"
DEFAULT_RECOGNIZER_URL = "http://192.168.1.107:8099"
DEFAULT_TIMEOUT = 2.0
# hass.data[DOMAIN][BY_TURN_KEY][conversation_id] = {"user_id", "confidence", "all_scores", "at"}: the verdict of
# ONE voice turn, keyed by the chat session that runs it (#298, 12/05). aerys_conversation takes the entry for its
# own user_input.conversation_id, once. Never a transcript prefix. Entries older than BY_TURN_TTL_S are dropped.
BY_TURN_KEY = "by_turn"
BY_TURN_TTL_S = 60.0
