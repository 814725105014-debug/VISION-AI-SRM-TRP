# VISION AI 0.12: its own program window, and Firebase sign-in

What changed in 0.12 and how it was checked. Recognition, the models and the accuracy figures are
unchanged from 0.11 ([0.11 report](VISION_AI_v0.11_Update.md)).

## 1. What was asked

- VISION AI should be **its own program**, like billing software: its own window, not a browser
  tab or an Edge window.
- Sign-in for staff should be controlled by the administrator, with **Firebase Authentication**
  (e-mail and password accounts added in the Firebase console).

## 2. Its own program window

| Before (0.10 – 0.11) | Now (0.12) |
| --- | --- |
| Edge or Chrome started in "app" mode | VISION AI's own window, made with [pywebview](https://github.com/r0x0r/pywebview) (BSD licence) on the WebView2 part of Windows |
| Title and icon came from the browser | Window title "VISION AI", VISION AI icon, own taskbar entry |
| Closing the window left the gate running without a way back except the tray | Closing the window **hides** it (a note says recording goes on); the tray icon or starting VISION AI again shows the same window |
| A second start opened a second window | A second start brings the running window to the front |

- Nothing goes online: the window shows the dashboard at `http://127.0.0.1:8000` on this PC.
- Sign-in, cookies and downloads work as before; the window keeps its data in `data/window/`.
- *Stop VISION AI* in the tray stops recording and closes the window.
- If the window cannot start (WebView2 missing or broken), VISION AI falls back to the Edge or
  Chrome app window, then to the default browser, as before.
- `vision-ai --browser` still opens a browser instead; `--no-browser` opens nothing.
- The update installer now also carries pywebview and its Windows helpers (pythonnet), so a PC
  updated from 0.10 or 0.11 gets the window too.

## 3. Firebase sign-in

How it works:

1. The administrator adds people in the Firebase console (Authentication → Users) with an e-mail
   and a password. Self sign-up is switched off in the console, so nobody can add themselves.
2. A person signs in to VISION AI with that e-mail and password. VISION AI asks Firebase only
   whether the password is right (HTTPS, public web apiKey, no secret key on the gate PC).
3. **Firebase decides who can sign in; VISION AI decides what they can do.** The first time, the
   account appears in **Settings → Users** as *waiting for approval*. The administrator gives it a
   role (security or operator) and switches it on. Until then it cannot sign in.
   - With `--firebase-default-role security` (or operator), new accounts start with that role at
     once instead of waiting.
   - The administrator can also add an e-mail in Settings → Users before the person first signs in.
   - A Firebase account never becomes administrator by itself; that stays a local account.
4. Switching an account off in Settings → Users, or deleting it in Firebase, stops sign-in.
5. If the internet or Firebase is down, Firebase accounts cannot sign in; **local accounts always
   work**, so keep the local administrator.

Firebase or Supabase sign-in can be used, not both at once. Photo upload to Cloudflare R2 is
separate and unchanged ([CLOUD_SETUP.md](../CLOUD_SETUP.md)). Firebase Analytics is not used.

Setup steps and commands: [CLOUD_SETUP.md, section 0](../CLOUD_SETUP.md#0-firebase-sign-in-the-easy-way-skip-if-you-use-supabase-sign-in).

## 4. Checks

Run on the development container (Linux):

- Format and lint (ruff, yamllint, pylint, mypy): pass.
- Python tests: see [HANDOVER](../HANDOVER.md) for the current count; new tests cover the
  Firebase flow (password refused, account waiting, approval, switching off, default role,
  e-mail added in advance, settings checks) with Firebase's answers simulated, and the window
  (hide on close, show again through the running copy, stop when there is no tray, fall back when
  the window is not possible).

**Not yet checked:** the window on a real Windows PC, and sign-in against the live Firebase
project (this container cannot reach Google's sign-in service). Both should be tried at the gate
PC after installing: see the checklist in [CLOUD_SETUP.md](../CLOUD_SETUP.md#0-firebase-sign-in-the-easy-way-skip-if-you-use-supabase-sign-in).
