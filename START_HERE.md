# VISION AI: install and test in 10 minutes

## 1. Install (once)

**Windows 10/11:** the latest published installer is **VISION-AI-Setup-0.12.1.exe**.
**Version 0.14.0** (two/three-wheelers, first vehicle, wrong-plate safety, fast vehicles) is released as source + wheel and as a [GitHub release](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/releases/tag/v0.14.0); its Windows setup is built by the *Windows installer* workflow and is attached to that release when the run finishes. The 0.12.1 setup contains Python, libraries and AI models; no internet or administrator rights are needed to install. To run 0.14.0 from source, see `docs/installation.md`.

**Already installed?** Run the same setup file. It finds the installed copy and **updates it in
place**: same folder, same shortcuts, and your database, photos, cameras, users and settings in
`%LOCALAPPDATA%\VISION AI\data` stay as they are (it shows *Update VISION AI* instead of the install
pages). The small **`VISION-AI-Update-<version>.exe`** does the same faster when only the program
changed; it refuses to run if VISION AI is not installed.

To build the setup file yourself (on Linux): `installer/build_windows.sh` → `dist/`; the update file:
`installer/build_update.sh` → `dist/`.

*Without the setup file* (developers): `install.bat` then `start.bat` on Windows, or `./install.sh`
then `./start.sh` on Linux.

## 2. Start

Open **VISION AI** from the desktop or the Start menu. It opens as **its own program window**
titled VISION AI (no browser, no address bar or tabs, its own taskbar icon; it uses the WebView2
part of Windows, nothing goes online) and a VISION AI icon appears next to the clock (right-click:
*Open dashboard*, *Stop VISION AI*). Closing the window only hides it: recording and gate checks go
on. Opening VISION AI again, or *Open dashboard*, brings the same window back. If the window cannot
start, it falls back to an Edge or Chrome app window, then to the browser at
<http://127.0.0.1:8000>, which also works from any browser on this PC.

The first time, the dashboard asks you to **create the administrator account**. After that, sign in
with it.

## 3. Test it, in any order

| To test with | Do this |
|---|---|
| **A photo** | **Test** tab → **Choose a photo**. It shows the plates read, with boxes. Nothing is saved. |
| **A video** | **Test** tab → **Upload a video** → **Use as camera** → **Save camera**. It plays in a loop like a live camera. Its vehicles are **trial results** with a **TEST** mark: during the testing phase they show on the dashboard and in the log like the phone's; after go-live only under **Test → Test results**. They are saved to an Excel report and cleared when you remove that camera (you are also asked whether to delete the video file), with **Save to Excel and clear**, or after 24 hours. |
| **USB or laptop webcam** | **Settings → Cameras → Add camera** → Camera type **USB or built-in webcam** → **Test connection** → **Save camera**. |
| **Phone as a camera** | Install **IP Webcam** (Android) or **DroidCam** on the phone, join the same Wi-Fi as the PC, start the server in the app. Then **Add camera** → **Phone camera over Wi-Fi**, type the IP address the app shows → **Test connection** → **Save camera**. |
| **CCTV camera** | **Add camera** → **CCTV / IP camera (RTSP)**, paste the RTSP address from the camera's manual. |
| **Nothing yet** | **Add camera** → **Demo picture**. |

Give every camera its **Gate** (for example *Main gate*, *Hostel gate*) and a name (*Entry 1*,
*Exit 1*). The Dashboard counts each gate separately and the **Cameras** page groups them by gate.

For a gate camera, choose its **Role at the gate**: *Entry camera* (every vehicle it sees is IN),
*Exit camera* (every vehicle is OUT), or *Both ways* for one camera that sees both directions (open
the camera again after saving and click two points on its picture to draw the line).

## 4. Daily use

- **Live**: the last vehicle, big, with plate, IN/OUT and time. A yellow striped bar means plates
  are *not* being read (camera offline or AI not ready) and says why.
- **Review**: readings the system was not sure about. Confirm, correct or reject them.
- **History**: search by plate, date, direction; export CSV.
- **Vehicles**: the campus list of staff, student and college-bus plates, and **blocked** plates.
  Add them one by one or **Import CSV** (a spreadsheet saved as CSV with the columns
  `plate, owner, category, note`). A blocked plate at the gate turns the top of the screen red and beeps.
- **Settings → Users**: add guards (*security*: view only) and operators (can review).
- **Several cameras on the dashboard**: on the *Live camera* panel pick a layout (**1, 2×2, 2×3, 3×3,
  3×4, 4×4**) and choose the cameras with **Cameras**. Each tile shows its gate, name and
  **ENTRY / EXIT**; select a tile to see that camera alone.

## 5. Testing phase (now) and going live (later)

Until the gate goes live, **Settings → Testing phase** is on: every vehicle, from the phone or any
camera, is a *trial result* with a **TEST** mark, shown on the dashboard, log and reports.

- To build training data from the phone camera, open **Review** and **confirm** or **correct** the
  phone's readings. Only plates a person checked become training plates.
- **Save to Excel and clear** (same page) writes an Excel report (summary, every vehicle, training
  list) plus the plate photos to `%LOCALAPPDATA%\VISION AI\data\test-archive`, downloads the report, and
  then clears the trial results. Trial results older than 24 hours are saved and cleared the same way
  automatically (change the hours there; 0 keeps them).
- **Going live:** untick *Testing phase* and **Save**. From then on every result is real and is kept.

## If something goes wrong

| Problem | Fix |
|---|---|
| Phone camera test fails | Open `http://PHONE-IP:8080` in the PC's browser. If that fails too, the phone and PC are not on the same Wi-Fi (guest Wi-Fi often blocks this). |
| Phone plates are blurry or not read | In **IP Webcam** → *Video preferences*: resolution **1280×720** or **1920×1080**, quality **80–90**, focus mode **continuous video** (or tap to focus where vehicles stop). Fix the phone on a stand 2–5 m from the stopping point, plate area in the middle of the picture. At night add light. The **Cameras** page says when the picture is too small, blurred, or the plates are too far away. |
| A plate in a photo is tilted (bike on its side stand) | The **Test → Read a photo** check turns the picture and reads it again by itself. For a live camera that sees tilted plates, tick **Settings → Recognition → Live cameras: also look for tilted plates** (uses about twice the CPU). |
| Plates washed out by headlights at night | **Settings → Recognition → Boost plate contrast (headlight and sun glare)** is on by default. On the camera itself, switch on **HLC** or **BLC** and **WDR**, and use a shutter of 1/500 s or faster at night. Details: `docs/reports/VISION_AI_v0.11_Update.md`, section 7. |
| Sign in with a campus e-mail, or upload photos to the campus cloud | Optional, off by default. Follow `docs/CLOUD_SETUP.md`: section 0 for Firebase sign-in (you add people in Firebase and give them a role in **Settings → Users**), sections 1–5 for photo upload. |
| I closed the window: is it still recording? | Yes. Closing the VISION AI window only hides it. Open it again with the desktop shortcut or the VISION AI icon next to the clock; **Stop VISION AI** there really stops it. |
| Webcam test fails | Close other apps using the camera (Zoom, Teams, Camera app), or try Camera 1. |
| Forgot the admin password | Open a Command Prompt and run: `"%LOCALAPPDATA%\Programs\VISION AI\python\python.exe" -m vision_ai --data-dir "%LOCALAPPDATA%\VISION AI\data" user passwd admin` |
| VISION AI does not start | The reason is in `%LOCALAPPDATA%\VISION AI\data\vision_ai.log`. |
| Where is my data? | `%LOCALAPPDATA%\VISION AI\data` (database and photos). Uninstalling asks before deleting it. |
| Slow | **Settings → System health** shows the speed of each step. See `docs/vision-ai-setup.md`, section 7. |

Everything runs on this PC. No data leaves it. Full documentation: `docs/vision-ai-setup.md`,
`docs/vision-ai-cameras.md`.
