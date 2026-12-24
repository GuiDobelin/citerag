# Offline mode and sync

The desktop and mobile apps keep a copy of your recent notes on the device, so you can keep
reading and writing without an internet connection. By default the apps store the notes you
opened in the last 90 days; you can mark a whole space as Available offline to keep all of it.

## How changes are merged

When the device reconnects, edits are synced automatically. Tidewell merges changes to the same
note at the level of individual characters, so two people editing different sentences never
lose each other's work. If both changed the very same words, the later edit wins and the
earlier version is kept in the page history, where it can be restored.

## Limits

Files larger than 50 MB are not downloaded for offline use unless you open them once while
online. Search on mobile only covers notes that are stored on the device. Offline copies are
encrypted with the device's own storage encryption, and signing out removes them.

## Troubleshooting sync

If a note shows a yellow cloud icon, it has local changes that have not been uploaded yet.
Pull down on the note list to force a sync. Persistent sync errors are usually caused by a
proxy that blocks WebSocket connections on port 443.
