# Someone else at home plays from their own Spotify (MUSIC_ACCOUNTS)

This ships off. With `MUSIC_ACCOUNTS` empty, everyone at home plays from the owner's library. Each entry is
`<person_id>=<Music Assistant username>/<Spotify source id>`, separated by commas; keep the values in `.env` only.
Written against Music Assistant 2.11 and Home Assistant 2026.12.

**The brain can't keep two libraries apart; Music Assistant does.** A library item in Home Assistant's answers doesn't
say whose it is. What keeps them apart is who each Spotify source is shared with. A source added by an administrator
starts out shared with everyone, and so may the owner's existing one be. Do the steps in this order.

## Before the new person opens Music Assistant

Opening it creates their user, and an open source would then be theirs too.

1. Note how many playlists the owner has: Home Assistant, Developer tools, Actions, `music_assistant.get_library`
   with `media_type: playlist` and `limit: 500`, no `username`. Count the items, and check there is one
   "Liked Songs".
2. Check the new person's Home Assistant login is **not** an administrator. Music Assistant copies that role, and what an
   administrator adds is everyone's.
3. Music Assistant, Settings, Music, the owner's Spotify, ⋮, **Access**: "Selected users", and pick every user there is
   now, **the Home Assistant one included** (the brain's requests run as it). Leaving the source without an owner lets
   the new person's setup reuse its Soloist key, if it plays through Soloist.
4. Repeat step 1. The count must be the same. If it dropped, Home Assistant's user lost the source: add it back before
   going on.

## The new person, as their own user

They open Music Assistant from the Home Assistant app on their phone, choose **Connect your own accounts**, Spotify, sign
in, keep **Spotify Soloist**, then pick "Music Assistant Pairing" as the speaker in their Spotify app. It needs Spotify
Premium. Nobody adds it for them: added as their own user, it starts as **Only me**.

## Before switching it on

1. Their source's Access says **Only me**, with them as the owner.
2. `get_library` as in step 1 without a `username`: still the owner's count, still one "Liked Songs".
3. `get_library` with `username: <theirs>`: their playlists, one "Liked Songs", none of the owner's.
4. Settings, Users: neither the Home Assistant user nor theirs is limited to some players, or the speakers they need are
   on both lists.
5. Set `MUSIC_ACCOUNTS`, recreate the containers (a restart keeps the old environment), and have them ask for one of
   their playlists.

## If it isn't right

- `MUSIC ACCOUNTS NOT KEPT APART` in the log: both sides see the same "Liked Songs". The new person's requests are refused
  and the owner's are left alone. If BOTH sources are open to everyone, the owner's "my liked songs" can't tell the two
  apart either. Set Access as above; it is looked at again on the next request.
- "Isn't connected yet": their list holds nothing of its own. The first sync takes a minute or two.
- "Isn't answering": their Spotify needs signing in again (Music Assistant, Settings, Music, Reconfigure).
- To undo: empty `MUSIC_ACCOUNTS` and recreate the containers.
