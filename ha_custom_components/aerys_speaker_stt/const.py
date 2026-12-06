"""Constants for Aerys Speaker STT."""
DOMAIN = "aerys_speaker_stt"
CONF_SOURCE_STT = "source_stt_entity"
CONF_RECOGNIZER_URL = "recognizer_url"
CONF_TIMEOUT = "recognizer_timeout"
DEFAULT_SOURCE_STT = "stt.home_assistant_cloud"
DEFAULT_RECOGNIZER_URL = "http://192.168.1.107:8099"
DEFAULT_TIMEOUT = 2.0
# hass.data[DOMAIN][TURN_VAR_KEY] is a ContextVar holding the record of the voice run in progress (#298, 12/05):
# {"id", "text", "done_at", "verdict", "used", "entity_id"}. The wrapper sets a fresh one at the start of every run;
# aerys_conversation takes it once, for the same words, within its window. Never a shared slot, never a prefix match.
TURN_VAR_KEY = "turn_var"
